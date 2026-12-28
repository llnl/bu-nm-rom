#include <stdio.h>
#define OUTER1 524.f
#define OUTER2 70.f
#define DEGREE 4
#define AX 16
/* Transverse POD with sampled HLLC. All high-rank test maps, HLLC evaluations
   and stage updates use the frozen bulk solver. No changes to its kernels. */
#include "../../rmi_dg_eqp3/solver_bulk.c"
#define N 96
#define M 16

typedef struct {
    int m, stride, pad, mode, check;
    float cutoff, tracer;
    const float *decode,*test,*D,*sensor;
    float weak; int buffer;float strong,front,gradient; int hold;int delay;float enrich;int onset;
} Rule;
typedef struct {
    int x,w,h,rich,condensed;
    float *q,*mid,*rate;
    RmiGasF *gas;
    float left[5*N],right[5*N];
} Domain;
typedef struct {
    FastReceipt stat;
    double low, visits, cfl_full, cfl_maxerr, reassign, n_seams;
    double t_space,t_transfer,t_cfl,t_save,constant,middle,active_stage_maps,enriched,seam_pair,enriched_after_4;
} Report;
#define AMPLITUDE 0.55f
#define SIZE_MEAN 32
/* One x-coefficient per rank-one group and per field. R is the fine
   group mean. D lifts two endpoint traces through an opposed Haar detail
   from nearest coefficient slopes, with R D(c)=c identically. */
static inline float detail(float l,float m,float r,float amplitude){
    float a=m-l,b=r-m;
    return amplitude*(fmaxf(0,fminf(a,b))+fminf(0,fmaxf(a,b)));
}
static inline int count_x(int width){return (width+SIZE_MEAN-1)/SIZE_MEAN;}
static inline int width_x(int w,int i){return w-i*SIZE_MEAN<SIZE_MEAN?w-i*SIZE_MEAN:SIZE_MEAN;}
static void encode_load(float *q,int w){
    const int n=count_x(w);
    for(int i=0;i<n;++i){
        int u=width_x(w,i);
        const float *p=q+5*i*SIZE_MEAN;
        for(int k=0;k<5;++k){
            float z[4]={0};
            for(int j=0;j<u;++j)z[j%4]+=p[5*j+k];
            q[5*i+k]=((z[0]+z[1])+(z[2]+z[3]))/u;
        }
    }
}
static void encode_x(float *q,int w){
    const int n=count_x(w);
    for(int i=0;i<n;++i){
        int u=width_x(w,i);
        const float *p=q+5*i*SIZE_MEAN;
        for(int k=0;k<5;++k){
            float z=0;
            for(int j=1;j<u;++j)z+=p[5*j+k]-p[k];
            q[5*i+k]=p[k]+z/u;
        }
    }
}
static void edges_x(float *q,int w){
    const int n=count_x(w);
    float *lo=q+5*n,*hi=q+10*n;
    for(int i=0;i<n;++i){
        const int j=i*5;
        if(i==0 || i+1==n){
            memcpy(lo+j,q+j,5*sizeof(float));
            memcpy(hi+j,q+j,5*sizeof(float));
            continue;
        }
        const float *p=q+j;
        float d[5];
        for(int k=1;k<5;++k)d[k]=detail(p[k-5],p[k],p[k+5],AMPLITUDE);
        d[0]=d[4]+detail(p[-5]-p[-1],p[0]-p[4],p[5]-p[9],AMPLITUDE);
        for(int k=0;k<5;++k){
            lo[j+k]=p[k]-d[k];
            hi[j+k]=p[k]+d[k];
        }
    }
}
static void decode_x(float *dest,const float *q,int w){
    int n=count_x(w);
    for(int j=0;j<n;++j){
        const int h=width_x(w,j)/2;
        for(int s=0;s<2;++s){
            const float *p=q+5*((1+s)*n+j);
            for(int i=0;i<h;++i)memcpy(dest+5*(j*SIZE_MEAN+s*h+i),p,5*sizeof(float));
        }
    }
}
/* Exact contraction with R. Interior fine face fluxes appear twice
   with opposite orientation and are absent from this projected load. */
static void axial_rate(const float *state,const RmiGasF *gas,int w,float dx,
        const float *left,const float *right,float *rate,float *flux) {
    const int n=count_x(w);
    const float *l=state+10*n,*r=state+5*n+5;
    int i=0;
    size_t dummy=0;
    memcpy(flux,left,5*sizeof(float));
#if defined(__aarch64__)
    for(;i+4<n;i+=4){
        RmiFlux4 f=rmi_face_f4(l+i*5,gas+n+i,r+i*5,gas+i+1,0,0,0,&dummy);
        rmi_store_f4(flux+5*(i+1),f,0);
    }
#endif
    for(;i+1<n;++i)rmi_face_f(l+i*5,gas[n+i],r+i*5,gas[i+1],0,flux+5*(i+1));
    memcpy(flux+5*n,right,5*sizeof(float));
    const float g=1.f/(SIZE_MEAN*dx);
    for(int k=0;k<5*(n-1);++k)rate[k]=(flux[k]-flux[k+5])*g;
    for(int k=5*(n-1);k<5*n;++k)rate[k]=(flux[k]-flux[k+5])/(width_x(w,n-1)*dx);
}

#define J 24
#define R (2*K)
#define L (J/2)
#define VOL(h) ((h)==K || (h)==R)
/* The y test is a native group mean. Its dual trial has opposed
   half-group traces. The interior face fluxes cancel identically. */
#define K (N/J)
static inline void bounds(float *a,float *b,float t){
    float mass=t+t;
    float left=fminf(fminf(a[0],mass),fmaxf(fmaxf(0.f,mass-b[0]),a[4]));
    a[4]=fmaxf(0.f,left);b[4]=fminf(b[0],fmaxf(0.f,mass-left));
}
static void y_traces(float *restrict minus,float *restrict plus,
               const float *restrict q,int w,int nx,int no) {
    const int l=5*no,k=5*nx;
    const float c1=4.327124388862e-01f, c2=0.000000000000e+00f;
    for(int i=0;i<K;++i){
        const float *a=q+((i+K-2)%K)*k,*b=q+((i+K-1)%K)*k,*m=q+i*k;
        const float *u=q+((i+1)%K)*k,*v=q+((i+2)%K)*k;
        for(int r=0;r<5*w;++r) {
            float z=c1*(u[r]-b[r])+c2*(v[r]-a[r]);
            minus[i*l+r]=m[r]-z;
            plus[i*l+r]=m[r]+z;
        }
    }
}
static void stencil_lift(float *restrict out,const float *restrict q,int w,int nx,int no) {
    y_traces(out,out+5*no*(J/2),q,w,nx,J*no);
    for(int i=0;i<K;++i){
        float *t=out+5*no*J*i;
        for(int u=0;u<5*w;u+=5)
            bounds(t+u,t+5*no*(J/2)+u,q[5*nx*i+u+4]);
        memcpy(t+5*no*(J-1),t+5*no*(J/2),5*w*sizeof(float));
        for(int k=1;k<J-1;++k)for(int r=0;r<5*w;++r)
            t[k*5*no+r]=t[r]+(k*(1.f/(J-1)))*(t[5*no*(J-1)+r]-t[r]);
    }
}
static void stencil_test(float *restrict out,const float *restrict q,int w,int nx,int no) {
    for(int i=0;i<K;++i) {
        const float *p=q+5*i*J*nx;
        for(int r=0;r<5*w;++r){
            float z=0.f;
            for(int j=1;j<J;++j)z+=p[5*nx*j+r]-p[r];
            out[5*no*i+r]=p[r]+z*(1.f/J);
        }
    }
}
static void y_traces_fine(float *restrict minus,float *restrict plus,
               const float *restrict q,int w,int nx,int no) {
    const int l=5*no,k=5*nx;
    const float c1=3.659131607816e-01f, c2=-7.803733928997e-02f;
    for(int i=0;i<R;++i){
        const float *a=q+((i+R-2)%R)*k,*b=q+((i+R-1)%R)*k,*m=q+i*k;
        const float *u=q+((i+1)%R)*k,*v=q+((i+2)%R)*k;
        for(int r=0;r<5*w;++r) {
            float z=c1*(u[r]-b[r])+c2*(v[r]-a[r]);
            minus[i*l+r]=m[r]-z;
            plus[i*l+r]=m[r]+z;
        }
    }
}
static void stencil_lift_fine(float *restrict out,const float *restrict q,int w,int nx,int no) {
    y_traces_fine(out,out+5*no*(L/2),q,w,nx,L*no);
    for(int i=0;i<R;++i){
        float *t=out+5*no*L*i;
        for(int u=0;u<5*w;u+=5)
            bounds(t+u,t+5*no*(L/2)+u,q[5*nx*i+u+4]);
        memcpy(t+5*no*(L-1),t+5*no*(L/2),5*w*sizeof(float));
        for(int k=1;k<L-1;++k)for(int r=0;r<5*w;++r)
            t[k*5*no+r]=t[r]+(k*(1.f/(L-1)))*(t[5*no*(L-1)+r]-t[r]);
    }
}
static void stencil_test_fine(float *restrict out,const float *restrict q,int w,int nx,int no) {
    for(int i=0;i<R;++i) {
        const float *p=q+5*i*L*nx;
        for(int r=0;r<5*w;++r){
            float z=0.f;
            for(int j=1;j<L;++j)z+=p[5*nx*j+r]-p[r];
            out[5*no*i+r]=p[r]+z*(1.f/L);
        }
    }
}
/* Bound reconstructed tracer by nearest admissible values and return
   the mass defect to the available slack at each column. */
/* An individual lifted fine column can be tracer-inadmissible
   even at fixed admissible modal mass. Clip each column and put
   leftover mass onto the capacity in the same reduced block. */
static void tracer_balance(float *p,int w,int n,int nx) {
    float debt=0.f;
    for(int x=0;x<w;++x) {
        float d=0,t=0,r=0;
        for(int i=0;i<n;++i) {
            float *q=p+5*(i*nx+x);
            float z=fmaxf(0.f,fminf(q[0],q[4]));
            d+=q[4]-z;t+=z;r+=q[0]-z;
            q[4]=z;
        }
        debt+=d-fminf(r,fmaxf(-t,d));
        if(d>0&&r>0){
            float a=fminf(1.f,d/r);
            for(int j=0;j<n;++j) {
                float *q=p+5*(j*nx+x);
                q[4]+=a*(q[0]-q[4]);
            }
        } else if(d<0&&t>0){
            float a=fmaxf(0.f,1.f+d/t);
            for(int j=0;j<n;++j)p[5*(j*nx+x)+4]*=a;
        }
    }
    if(debt!=0.f){
        float cap=0.f;
        for(int i=0;i<n;++i)for(int x=0;x<w;++x){
            float *q=p+5*(i*nx+x);
            cap+=debt>0?q[0]-q[4]:q[4];
        }
        if(cap>0.f){
            float a=fminf(1.f,fabsf(debt)/cap);
            for(int i=0;i<n;++i)for(int x=0;x<w;++x){
                float *q=p+5*(i*nx+x);
                q[4]+=a*(debt>0?q[0]-q[4]:-q[4]);
            }
        }
    }
}
/* A single axial mean per AX fine cells. The retained gradient
   reconstructs the two outer axial traces and repeats each over its
   half-span. This linear trial satisfies R_x D_x=I. */
static void split_axial(float *restrict q,int m,int h) {
    int w=m*5,n=w*h;
    float *l=q+n,*r=l+n;
    const float d=(AX-1.f)/(2.f*AX);
    const float c2=d*(d*d-(AX*AX-1.f)/(4.f*AX*AX)-1.f)/12.f;
    const float c1=.5f*d-2.f*c2;
    for(int y=0;y<h;++y) {
        for(int j=0;j<m;++j) {
            float *t=q+5*j,*a=l+5*j,*b=r+5*j;
            for(int k=0;k<5;++k) {
                float z=(j==0)?(m==1?0.f:d*(t[k+5]-t[k])):
                    j==m-1?d*(t[k]-t[k-5]):
                    (j<2||j>=m-2)?(.5f*d)*(t[k+5]-t[k-5]):
                    c1*(t[k+5]-t[k-5])+c2*(t[k+10]-t[k-10]);
                a[k]=t[k]-z; b[k]=t[k]+z;
            }
            /* Shared rank-five species coordinate uses the same
               fraction on both axial traces. The two tracer masses
               average to the retained cardinal mass. */
            if(h==5||j==0||j==m-1){
                float ratio=t[4]/t[0];
                a[4]=a[0]*ratio;
                b[4]=b[0]*ratio;
            }
        }
        l+=w;r+=w;q+=w;
    }
}
static void expand_pairs(float *o,const float *q,int w,int h) {
    int m=w/AX,n=5*m*h;
    float all[n*3];
    memcpy(all,q,n*sizeof(float));
    split_axial(all,m,h);
    for(int j=0;j<m*h;++j) {
       const float *t=all+5*j+n;
       for(int u=0;u<AX;++u)for(int c=0;c<5;++c)
           o[5*(AX*j+u)+c]=u==AX-1?t[n+c]:t[c]+u*(1.f/(AX-1))*(t[n+c]-t[c]);
    }
}
static void test_pairs(float *o,const float *q,int w,int h) {
    for(int j=0;j<w*h/AX;++j)for(int k=0;k<5;++k) {
        float a=q[j*5*AX+k],sum=0.f;
        for(int i=1;i<AX;++i)sum+=q[(j*AX+i)*5+k]-a;
        o[5*j+k]=a+(1.f/AX)*sum;
    }
}
/* At each y-group junction, sample the HLLC law between the two
   neighboring reconstructed fine values at the axial mean coordinate.
   The periodic incidence is shared with opposite sign. */
static int stencil_sample(Domain *b,int stage,float gamma,float sy,
                     float *s,RmiGasF *gas,float *unused) {
    const int w=b->w/AX,n=5*w,z=K*n,t=K*w;
    const float *q=stage?b->mid:b->q;
    float *minus=s,*plus=s+z,*flux=s+z+z;
    y_traces(minus,plus,q,w,w,w);
    if(rmi_prepare_gas_f(gamma,s,gas,2*t,NULL,NULL))return 1;
    size_t dummy=0;
    /* The second segment wraps the last row back to the first. */
    for(int j=0;j<2;++j){
        int start=j?t-w:0,offset=j?0:w,last=j?w:t-w;
        const float *a=plus+5*start,*b=minus+5*offset;
        RmiGasF *u=gas+t+start,*v=gas+offset;
        float *f=flux+5*start;
        int i=0;
#if defined(__aarch64__)
        for(;i+3<last;i+=4){
            RmiFlux4 value=rmi_face_f4(a+5*i,u+i,b+5*i,v+i,1,0,0,&dummy);
            rmi_store_f4(f+5*i,value,0);
        }
#endif
        for(;i<last;++i)rmi_face_f(a+5*i,u[i],b+5*i,v[i],1,f+5*i);
    }
    float factor=sy*(1.f/J);
    for(int i=0;i<n;++i)b->rate[i]+=factor*(flux[z-n+i]-flux[i]);
    for(int i=n;i<z;++i)b->rate[i]+=factor*(flux[i-n]-flux[i]);
    return 0;
}
static int stencil_sample_fine(Domain *b,int stage,float gamma,float sy,
                     float *s,RmiGasF *gas,float *unused) {
    const int w=b->w/AX,n=5*w,z=R*n,t=R*w;
    const float *q=stage?b->mid:b->q;
    float *minus=s,*plus=s+z,*flux=s+z+z;
    y_traces_fine(minus,plus,q,w,w,w);
    if(rmi_prepare_gas_f(gamma,s,gas,2*t,NULL,NULL))return 1;
    size_t dummy=0;
    /* The second segment wraps the last row back to the first. */
    for(int j=0;j<2;++j){
        int start=j?t-w:0,offset=j?0:w,last=j?w:t-w;
        const float *a=plus+5*start,*b=minus+5*offset;
        RmiGasF *u=gas+t+start,*v=gas+offset;
        float *f=flux+5*start;
        int i=0;
#if defined(__aarch64__)
        for(;i+3<last;i+=4){
            RmiFlux4 value=rmi_face_f4(a+5*i,u+i,b+5*i,v+i,1,0,0,&dummy);
            rmi_store_f4(f+5*i,value,0);
        }
#endif
        for(;i<last;++i)rmi_face_f(a+5*i,u[i],b+5*i,v[i],1,f+5*i);
    }
    float factor=sy*(1.f/L);
    for(int i=0;i<n;++i)b->rate[i]+=factor*(flux[z-n+i]-flux[i]);
    for(int i=n;i<z;++i)b->rate[i]+=factor*(flux[i-n]-flux[i]);
    return 0;
}
static inline void reconstruct_col(float *out,const float *restrict q,int w,const Rule *op) {
    const int m=5;
    for(int y=0;y<N;++y){
        float val[5]={0};
        for(int i=1;i<m;++i) {
            float a=op->decode[y*m+i];
            for(int v=0;v<5;++v) val[v]+=a*(q[i*w*5+v]-q[v]);
        }
        for(int v=0;v<5;++v) out[y*5+v]=q[v]+val[v];
    }
}
static inline void project_col(float *out,const float *q,int w,const Rule *op) {
    const int m=5;
    for(int i=0;i<m;++i){
        float val[5]={0};
        for(int y=1;y<N;++y) {
            float a=op->test[i*N+y];
            for(int v=0;v<5;++v) val[v]+=a*(q[y*w*5+v]-q[v]);
        }
        for(int v=0;v<5;++v) out[i*5+v]=q[v]+val[v];
    }
}
/* Low-rank coordinates are the values of the trigonometric POD interpolant
   at five near-equispaced DG rows. A is square and invertible. */
static void to_dense(float *out,int nx,Domain *b,const Rule *op) {
    const int w=b->w;
    if(b->h==K){
        /* The CFL witness, native parent and output use identical
           y-then-x interpolation on each tensor-product volume. */
        int m=w/AX,n=m*K;
        float all[15*n],edges[10*N*m];
        memcpy(all,b->q,5*n*sizeof(float));
        split_axial(all,m,K);
        /* The passive tracer is projected in the terminal lift.
           Preserve the tensor mean at each of the two tests. */
        for(int u=0;u<5*n;u+=5)bounds(all+5*n+u,all+10*n+u,all[u+4]);
        stencil_lift(edges,all+5*n,m,m,m);
        stencil_lift(edges+5*N*m,all+10*n,m,m,m);
        for(int y=0;y<N;++y)for(int i=0;i<m;++i){
            const float *e=edges+5*(y*m+i);
            float *p=out+5*(y*nx+b->x+i*AX);
            for(int u=0;u<AX;++u)for(int c=0;c<5;++c){
                p[5*u+c]=u==AX-1?e[5*N*m+c]:e[c]+(u*(1.f/(AX-1)))*(e[5*N*m+c]-e[c]);
            }
        }

    } else if(b->h==R){
        /* The CFL witness, native parent and output use identical
           y-then-x interpolation on each tensor-product volume. */
        int m=w/AX,n=m*R;
        float all[15*n],edges[10*N*m];
        memcpy(all,b->q,5*n*sizeof(float));
        split_axial(all,m,R);
        /* The passive tracer is projected in the terminal lift.
           Preserve the tensor mean at each of the two tests. */
        for(int u=0;u<5*n;u+=5)bounds(all+5*n+u,all+10*n+u,all[u+4]);
        stencil_lift_fine(edges,all+5*n,m,m,m);
        stencil_lift_fine(edges+5*N*m,all+10*n,m,m,m);
        for(int y=0;y<N;++y)for(int i=0;i<m;++i){
            const float *e=edges+5*(y*m+i);
            float *p=out+5*(y*nx+b->x+i*AX);
            for(int u=0;u<AX;++u)for(int c=0;c<5;++c){
                p[5*u+c]=u==AX-1?e[5*N*m+c]:e[c]+(u*(1.f/(AX-1)))*(e[5*N*m+c]-e[c]);
            }
        }

    } else if (b->condensed) {
        float *q=out+5*b->x;
        decode_x(q,b->q,w);
        for(int y=1;y<N;++y)memcpy(q+5*nx*y,q,5*w*sizeof(float));
    } else if (b->h==1) {
        for(int y=0;y<N;++y)
            memcpy(out+5*(nx*y+b->x),b->q,5*w*sizeof(float));
    } else if (b->h==N) {
        for(int y=0;y<N;++y)
            memcpy(out+5*(nx*y+b->x),b->q+5*w*y,5*w*sizeof(float));
    } else {
        float rows[5*w*5];
        expand_pairs(rows,b->q,w,5);
        for(int y=0;y<N;++y) {
            float *p=out+5*(nx*y+b->x);
            const float *a=op->decode+y*b->h;
            for(int k=0;k<w*5;++k) {
                float z=0.f;
                for(int i=1;i<5;++i) z+=a[i]*(rows[5*i*w+k]-rows[k]);
                p[k]=rows[k]+z;
            }
        }
        tracer_balance(out+b->x*5,w,N,nx);
    }
}
/* Preserve the zero Fourier coefficient of the tracer. Restrict each
   rank-five tracer to the current density span using the exact nonuniform
   mean weights computed with V A^-1, not the equal-weight average. */
static void restrict_tracer(float *q,int w,const Rule *op){
    const float *weight=op->sensor+2*N+10;
    for(int x=0;x<w;++x) {
        float rho=0.f, tracer=0.f, other=0.f;
        for(int k=0;k<5;++k) {
            const float *p=q+(k*w+x)*5;
            rho+=weight[k]*p[0];
            tracer+=weight[k]*p[4];
            other+=weight[k]*(p[0]-p[4]);
        }
        float f=tracer<other ? tracer/rho : 1.f-other/rho;
        for(int k=0;k<5;++k) {
            float *p=q+(k*w+x)*5;
            p[4]=p[0]*f;
        }
    }
}
static void compress(float *restrict out,const float *restrict q,int w,int nx,const Rule *op,int dense) {
    const int m=5;
    for(int i=0;i<m;++i) {
        float *p=out+i*w*5;
        for(int k=0;k<w*5;++k) {
            float z=0.f;
            for(int y=1;y<N;++y) z+=op->test[i*N+y]*(q[5*y*nx+k]-q[k]);
            p[k]=q[k]+z;
        }
    }
    if (dense) {
        float col[5*N];
        for(int x=0;x<w;++x) {
            reconstruct_col(col,out+5*x,w,op);
            for(int y=0;y<N;++y) memcpy(out+5*(y*w+x),col+5*y,5*sizeof(float));
        }
    }
}
static void mean_col(float *out,const float *q,int w,int nx) {
    for(int i=0;i<5*w;++i) {
        float sum=0;
        for(int y=1;y<N;++y) sum+=q[y*nx*5+i]-q[i];
        out[i]=q[i]+sum/N;
    }
}
/* Trigger using the last retained POD pair. The tracer mean keeps mixed
   contacts on the frozen high-rank map. All columns evolve at every stage. */
static int partition(Domain *list,int nb,int nx,float *store,RmiGasF *gas,
                     float *scratch,const Rule *op,const TileMap *map,Report *log) {
    Rule temporary=*op;
    /* During early pair excitation delay the axial collapse where
       the transverse POD modes or modal mixing indicator are active. */
    if(log->stat.steps>=0 && log->stat.steps+1<op->delay) {
        temporary.tracer=.002f; temporary.cutoff=.04f;
        temporary.pad=1; temporary.weak=.003f;
        op=&temporary;
    }
    int mixed[nx/4];memset(mixed,0,sizeof mixed);
    int mark[nx/4],high[nx/4],old[nx/4];
    double begin=wall_clock();
    const int dim=nx*5*N;
    int repack=0;
    for(int j=0;j<nb;++j)if(list[j].condensed) {
        Domain *b=list+j;
        edges_x(b->q,b->w);
        decode_x(scratch,b->q,b->w);
        memcpy(b->q,scratch,5*b->w*sizeof(float));
        repack=1;
    }
    for(int j=0;j<nb;++j)if(VOL(list[j].h) || list[j].h==5) {
        Domain *b=list+j;
        expand_pairs(scratch,b->q,b->w,b->h);
        /* Balance before repartitioning, so a child domain cannot
           inherit a spurious negative column mass. */
        tracer_balance(scratch,b->w,b->h,b->w);
        memcpy(b->q,scratch,5*b->w*b->h*sizeof(float));
        repack=1;
    }
    memset(mark,0,sizeof mark);
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        int h=b->h,w=b->w;
        for(int x=0;x<w;x+=4) {
            const int k=(b->x+x)/4;
            old[k]=h;
            if (h==1) {
                for(int r=0;r<4;++r) {
                    const float *p=b->q+5*(x+r);
                    if(p[4]>op->tracer && p[0]-p[4]>op->tracer)mark[k]=2;
                }
                continue;
            }
            for(int r=0;r<4;++r) {
                const float *p=b->q+5*(x+r);
                float a[4]={0}, d[4]={0};
                float qsum=0.f, ls=0.f;
                for(int i=0;i<h;++i) {
                    const float *q=p+5*w*i;
                    int y=VOL(h)?(N/h)*i:i;
                    const float v=h>=K?op->sensor[y]:op->sensor[2*N+i], t=h>=K?op->sensor[N+y]:op->sensor[2*N+5+i];
                    for(int c=0;c<4;++c) {
                        a[c]+=v*(q[c]-p[c]);
                        d[c]+=t*(q[c]-p[c]);
                    }
                    float weight=h>=K?1.f:op->sensor[2*N+10+i]; qsum+=weight*q[4]; ls+=weight*(q[0]-q[4]);
                }
                const float eps=op->cutoff*h/N;
                int use=(qsum>op->tracer*h && ls>op->tracer*h);
                for(int c=0;c<4;++c) use|=a[c]*a[c]+d[c]*d[c]>eps*eps;
                if(qsum>op->enrich*h && ls>op->enrich*h)mixed[k]=1;
                int must=qsum>op->strong*h && ls>op->strong*h;
                float front=op->front*h/N;
                for(int c=0;c<4;++c) must|=a[c]*a[c]+d[c]*d[c]>front*front;
                if(op->gradient<1e4f && h>=K && use) {
                    for(int i=0;i<h;++i) {
                        const float *v=p+5*w*i,*u=p+5*w*((i+1)%h);
                        must|=fabsf(v[4]-u[4])>op->gradient*(N/h);
                    }
                }
                if(must){mark[k]=3;break;}
                if(use) {mark[k]=2;continue;}
                /* The cardinal-coordinate deviation vanishes exactly in
                   the nested constant mode. Trigger a five-row trial
                   (not the full patch) on weak nonconstant signal. */
                for(int i=1;i<h;++i)
                    for(int c=0;c<4;++c)
                        if(fabsf(p[c+5*w*i]-p[c])>op->weak && mark[k]==0) mark[k]=1;
            }
        }
    }
    int change=repack;
    for(int k=0;k<nx/4;++k) {
        high[k]=1;
        for(int i=k-op->buffer;i<=k+op->buffer;++i)
            if(i>=0 && i<nx/4 && mark[i]) high[k]=K;
        for(int i=k-op->pad;i<=k+op->pad;++i)
            if(i>=0 && i<nx/4 && mark[i]>=2) high[k]=K;
        for(int i=k-op->hold;i<=k+op->hold;++i)
            if(i>=0 && i<nx/4 && mark[i]==3) high[k]=N;
        if(log->stat.steps>=0 && log->stat.steps+1<op->delay && high[k]==K)high[k]=N;
        change|=high[k]!=old[k];
    }
    /* One complete support is needed for each x test. */
    for(int k=0;k<nx/4;k+=AX/4){
        int high_rank=0,active=0,rich=0;
        for(int i=0;i<AX/4;++i){
            high_rank|=high[k+i]==N;
            active|=high[k+i]==K;
            rich|=mixed[k+i];
        }
        if(active)for(int i=0;i<AX/4;++i){
            high[k+i]=high_rank?N:((log->stat.steps<op->onset || rich)?R:K);
            change|=high[k+i]!=old[k+i];
        }
    }
    if(!change) {log->t_transfer+=wall_clock()-begin;return nb;}
    /* Use the partition scratch buffer while building the next partition.
       Move any unchanged POD ranks in coefficient space, including rank one.
       Evaluate T, B, and the exact mean only on a change in local rank. */
    int owner[nx/4];
    for(int j=0;j<nb;++j)
        for(int k=list[j].x/4;k<(list[j].x+list[j].w)/4;++k)owner[k]=j;
    ++log->reassign;
    for(int x=0,end;x<nx;x=end) {
        const int h=high[x/4];
        for(end=x+4;end<nx && high[end/4]==h;end+=4){}
        int w=end-x;
        float *dest=scratch+x*N*5;
        for(int i=x,stop;i<end;i=stop) {
            Domain *src=list+owner[i/4];
            stop=(src->x+src->w<end)?src->x+src->w:end;
            const int u=stop-i,m=src->h;
            const float *p=src->q+5*(i-src->x);
            float *o=dest+5*(i-x);
            if(m==h || m==1) {
                for(int y=0;y<h;++y)
                    memcpy(o+5*w*y,p+(m==1?0:5*y*src->w),5*u*sizeof(float));
            } else if(VOL(h) || VOL(m)) {
                /* Exact volume transfer from the current decoded trial. */
                float temp[5*N*u];
                if(VOL(m)) {
                    if(m==K)stencil_lift(temp,p,u,src->w,u);
                    else stencil_lift_fine(temp,p,u,src->w,u);
                    tracer_balance(temp,u,N,u);
                    if(h==1)mean_col(o,temp,u,u);
                    else if(h==K)stencil_test(o,temp,u,u,w);
                    else if(h==R)stencil_test_fine(o,temp,u,u,w);
                    else for(int y=0;y<N;++y)memcpy(o+5*w*y,temp+5*u*y,5*u*sizeof(float));
                } else if(h==K)stencil_test(o,p,u,src->w,w);
                else stencil_test_fine(o,p,u,src->w,w);
            } else if(h==1) {
                if(m==N) mean_col(o,p,u,src->w);
                else for(int k=0;k<u*5;++k) {
                    float a=0;
                    for(int j=1;j<5;++j)a+=op->sensor[2*N+10+j]*(p[j*5*src->w+k]-p[k]);
                    o[k]=p[k]+a*.2f;
                }
            } else if(m==N) {
                for(int y=0;y<h;++y) {
                    for(int k=0;k<5*u;++k){
                        float v=0.f;
                        for(int j=1;j<N;++j)
                            v+=op->test[y*N+j]*(p[j*5*src->w+k]-p[k]);
                        o[5*y*w+k]=p[k]+v;
                    }
                }
            } else {
                for(int y=0;y<h;++y) {
                    for(int k=0;k<5*u;++k){
                        float v=0.f;
                        for(int j=1;j<5;++j)
                            v+=op->decode[y*5+j]*(p[j*5*src->w+k]-p[k]);
                        o[5*y*w+k]=p[k]+v;
                    }
                }
            }
        }
    }
    nb=0;
    for(int x=0,end;x<nx;x=end) {
        const int h=high[x/4], rich=(h==N);
        for(end=x+4;end<nx && high[end/4]==h;end+=4){}
        Domain *b=list+nb++;
        int w=end-x, offset=x*N*5;
        *b=(Domain){.x=x,.w=w,.h=h,.rich=rich,
                    .q=store+offset,.mid=store+dim+offset,.rate=store+2*dim+offset,
                    .gas=gas+x*N};
        memcpy(b->q,scratch+offset,h*w*5*sizeof(float));
        /* Condense material-rich constant subdomains immediately.
           Retain the existing incoming-shock axial basis through step 256. */
        if(h==1 && (log->stat.steps>=255 || b->q[4]>.5f*b->q[0])) {
            b->condensed=1;
            encode_x(b->q,w);
        }
        if(rich) {
            for(int i=x;i<end;i+=4) if(old[i/4]!=N) {
                float tile[80];
                for(int y=0;y<N;y+=4) {
                    float *p=b->q+((y*w)+(i-x))*5;
                    for(int r=0;r<4;++r) memcpy(tile+20*r,p+5*w*r,20*sizeof(float));
                    if(decode(tile,tile,NULL,NULL,NULL,NULL,NULL,4,4,0.f,1.4f,map,0,&log->stat)) return -1;
                    for(int r=0;r<4;++r) memcpy(p+5*w*r,tile+20*r,20*sizeof(float));
                }
            }
        } else if(h==5) {
            test_pairs(b->q,b->q,w,5);restrict_tracer(b->q,w/AX,op);
        }
        else if(VOL(h)) {
            tracer_balance(b->q,w,h,w);
            test_pairs(b->q,b->q,w,h);
        }
    }
    log->t_transfer+=wall_clock()-begin;
    return nb;
}
/* Bound the decoded extrema with the actual decoder matrix 1-norm.
   If inconclusive, compute the exact native 96-row gas speeds. */
static inline int wave_column(const float *q,int w,float gamma,const Rule *op,
                               float grow,float *vx,float *vy,Report *rep) {
    float lo[4],hi[4];
    for(int v=0;v<4;++v) lo[v]=hi[v]=q[v];
    for(int y=1;y<op->m;++y) {
        const float *p=q+5*y*w;
        for(int v=0;v<4;++v) {
            lo[v]=fminf(lo[v],p[v]);
            hi[v]=fmaxf(hi[v],p[v]);
        }
    }
    int check=0,constant=1;
    for(int v=0;v<4;++v) {
        const float diff=hi[v]-lo[v];
        constant&=diff==0.f;
        lo[v]-=grow*diff;
        hi[v]+=grow*diff;
    }
    if(!constant) {
        float m=fmaxf(0.f,fmaxf(lo[1],-hi[1])),n=fmaxf(0.f,fmaxf(lo[2],-hi[2]));
        float a=sqrtf(gamma*(gamma-1.f)*(hi[3]-.5f*(m*m+n*n)/hi[0])/lo[0]);
        float x=fmaxf(hi[1],-lo[1])/lo[0]+a, y=fmaxf(hi[2],-lo[2])/lo[0]+a;
        check=!(lo[0]>0 && x+1e-5f<*vx && y+1e-5f<*vy);
    }
    if(check || op->check) {
        float col[5*N],x,y;
        RmiGasF gas[N];
        reconstruct_col(col,q,w,op);
        if(rmi_prepare_gas_f(gamma,col,gas,N,&x,&y)) return 1;
        if(check) {
            ++rep->cfl_full;
            *vx=fmaxf(*vx,x); *vy=fmaxf(*vy,y);
        }
        if(op->check) rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmax(x-*vx,y-*vy));
    }
    return 0;
}
/* Test four tensor supports in parallel from their four physical
   corners. This is a certificate for the bilinear decoder only.
   Return undecided support indices for the exact native wave check. */
/* A directional wave at an arbitrary convex mixture of corners
   is bounded by the mass-weighted affine tangent at any one corner.
   Use the maximizing corner as the anchor. Revert to dense checks
   for endpoint ties or unresolved floating-point margins. */
static inline int tangent_bound(const RmiGasF *v, int n,float gamma,float cap,int direction) {
    int k=0;
    float speed=-1.f;
    for(int j=0;j<4;++j){
        const RmiGasF g=v[j*n];
        float f=fabsf(direction?g.v:g.u)+g.a;
        if(f>speed){speed=f;k=j;}
    }
    const RmiGasF anchor=v[k*n];
    if(speed>cap)return 0;
    for(int j=0;j<4;++j)if(j!=k){
        const RmiGasF g=v[j*n];
        float dx=g.u-anchor.u,dy=g.v-anchor.v,da=g.a-anchor.a;
        float u=fabsf(direction?g.v:g.u)+g.a;
        float inc=(da*da+.5f*gamma*(gamma-1.f)*(dx*dx+dy*dy))*(.5f/anchor.a);
        if(!(u+inc+1.25e-4f<cap))return 0;
    }
    return 1;
}
static inline int unresolved(const RmiGasF *restrict temp,int n,float gamma,float vx,float vy,int *restrict need){
    int count=0;
#if defined(__aarch64__)
    const RmiF4 cx=vdupq_n_f32(vx),cy=vdupq_n_f32(vy);
    for(int i=0;i<n;i+=4){
        float32x4x4_t g=vld4q_f32(&temp[i].u);
        RmiF4 l=g.val[0],r=l,lo=g.val[1],hi=lo,ac=g.val[3],amin=ac;
        RmiF4 wx=vaddq_f32(vabsq_f32(l),ac),wy=vaddq_f32(vabsq_f32(lo),ac);
        for(int c=1;c<4;++c) {
            g=vld4q_f32(&temp[i+c*n].u);
            RmiF4 u=g.val[0],v=g.val[1],a=g.val[3];
            l=vminq_f32(l,u);r=vmaxq_f32(r,u);
            lo=vminq_f32(lo,v);hi=vmaxq_f32(hi,v);
            ac=vmaxq_f32(ac,a);amin=vminq_f32(amin,a);
            wx=vmaxq_f32(wx,vaddq_f32(vabsq_f32(u),a));
            wy=vmaxq_f32(wy,vaddq_f32(vabsq_f32(v),a));
        }
        RmiF4 du=vsubq_f32(r,l),dv=vsubq_f32(hi,lo),dc=vsubq_f32(ac,amin);
        RmiF4 var=vfmaq_f32(vmulq_f32(dv,dv),du,du);
        RmiF4 upper=vfmaq_f32(vmulq_n_f32(var,.0625f*gamma*(gamma-1.f)),vmulq_n_f32(dc,.125f),dc);
        upper=vaddq_f32(vdivq_f32(upper,amin),vdupq_n_f32(3.e-6f));
        RmiI4 good=vandq_u32(vcltq_f32(vaddq_f32(upper,wx),cx),vcltq_f32(vaddq_f32(upper,wy),cy));
        if(!rmi_all_f4(good)){
            for(int t=0;t<4;++t)if(!good[t]){
                if(!tangent_bound(temp+i+t,n,gamma,vx,0) ||
                   !tangent_bound(temp+i+t,n,gamma,vy,1)) need[count++]=i+t;
            }
        }
    }
#else
    for(int t=0;t<n;++t)need[count++]=t;
#endif
    return count;
}
static double gas_all(Domain *list,int nb,const Rule *op,Report *rep,float gamma,
                      double dx,double dy,RmiGasF inlet,int stage,float grow,float *scratch,RmiGasF *temp) {
    float vx=fabsf(inlet.u)+inlet.a,vy=fabsf(inlet.v)+inlet.a;
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        float x=0,y=0;
        if(b->condensed) {
            float *state=stage?b->mid:b->q;
            int count=count_x(b->w);
            edges_x(state,b->w);
            if(rmi_prepare_gas_f(gamma,state+5*count,b->gas,2*count,stage?NULL:&x,stage?NULL:&y))return NAN;
            vx=fmaxf(vx,x);vy=fmaxf(vy,y);
            continue;
        }
        if(VOL(b->h) || b->h==5) {
            float *q=stage?b->mid:b->q;
            int m=b->w/AX,n=m*b->h;
            split_axial(q,m,b->h);
            if(b->h==5 && rmi_prepare_gas_f(gamma,q,b->gas,n,NULL,NULL))return NAN;
            int inspect=b->h==5&&!stage;
            if(rmi_prepare_gas_f(gamma,q+5*n,b->gas+n,2*n,inspect?&x:NULL,inspect?&y:NULL))return NAN;
            if(inspect){vx=fmaxf(vx,x);vy=fmaxf(vy,y);}
            continue;
        }
        if(rmi_prepare_gas_f(gamma,stage?b->mid:b->q,b->gas,b->h*b->w,
                          stage?NULL:&x,stage?NULL:&y)) return NAN;
        vx=fmaxf(vx,x); vy=fmaxf(vy,y);
    }
    if(!stage) {
        double when=wall_clock();
        for(int j=0;j<nb;++j) {
            Domain *b=list+j;
            if(b->h==K) {
                /* The four reconstructed corners enclose all bilinear
                   conserved states. Mass-weighted sound speed squared
                   equals the mean of corner a^2 plus gamma(gamma-1)/2
                   times velocity variance. Bound each component's
                   variance by one quarter of its squared range. */
                int m=b->w/AX,n=m*K;
                float vx0=0.f,vy0=0.f;
                y_traces(scratch,scratch+5*n,b->q+5*n,m,m,m);
                y_traces(scratch+10*n,scratch+15*n,b->q+10*n,m,m,m);
                if(rmi_prepare_gas_f(gamma,scratch,temp,4*n,&vx0,&vy0))return NAN;
                vx=fmaxf(vx,vx0);vy=fmaxf(vy,vy0);
                int need[n],nw=unresolved(temp,n,gamma,vx,vy,need);
                for(int l=0;l<nw;++l) {
                    int i=need[l];
                    const float *u=scratch+5*i;
                    float x=0.f,y=0.f;
#if defined(__aarch64__)
                    /* Evaluate the precomputed bilinear basis in four
                       adjacent axial slots. Preserve native gas arithmetic. */
                    RmiF4 mx=vdupq_n_f32(0),my=mx;
                    const RmiF4 zero=mx,inf=vdupq_n_f32(INFINITY);
                    RmiI4 good=vceqq_f32(zero,zero);
                    static const float phi[AX]={0*(1.f/(AX-1)),1*(1.f/(AX-1)),2*(1.f/(AX-1)),3*(1.f/(AX-1)),4*(1.f/(AX-1)),5*(1.f/(AX-1)),6*(1.f/(AX-1)),7*(1.f/(AX-1)),8*(1.f/(AX-1)),9*(1.f/(AX-1)),10*(1.f/(AX-1)),11*(1.f/(AX-1)),12*(1.f/(AX-1)),13*(1.f/(AX-1)),14*(1.f/(AX-1)),15*(1.f/(AX-1))};
                    for(int j=0;j<J;++j){
                        float z=j*(1.f/(J-1));
                        float left[4],right[4];
                        for(int k=0;k<4;++k){
                            left[k]=j==J-1?u[5*n+k]:u[k]+z*(u[5*n+k]-u[k]);
                            right[k]=j==J-1?u[15*n+k]:u[10*n+k]+z*(u[15*n+k]-u[10*n+k]);
                        }
                        for(int t=0;t<AX;t+=4){
                            RmiF4 a[4];
                            for(int k=0;k<4;++k){
                                a[k]=vfmaq_n_f32(vdupq_n_f32(left[k]),vld1q_f32(phi+t),right[k]-left[k]);
                                if(t==AX-4)a[k]=vsetq_lane_f32(right[k],a[k],3);
                            }
                            RmiF4 rho=a[0],inv=rmi_reciprocal_f4(rho);
                            RmiF4 uu=vmulq_f32(a[1],inv),vv=vmulq_f32(a[2],inv);
                            RmiF4 kin=vfmaq_f32(vmulq_f32(a[2],vv),a[1],uu);
                            RmiF4 pp=vmulq_n_f32(vfmsq_f32(a[3],kin,vdupq_n_f32(.5f)),gamma-1.f);
                            RmiF4 speed=vsqrtq_f32(vmulq_f32(vmulq_n_f32(pp,gamma),inv));
                            good=vandq_u32(good,vandq_u32(vcgtq_f32(rho,zero),vcgtq_f32(pp,zero)));
                            good=vandq_u32(good,vandq_u32(vcltq_f32(rho,inf),vcltq_f32(speed,inf)));
                            mx=vmaxq_f32(mx,vaddq_f32(vabsq_f32(uu),speed));
                            my=vmaxq_f32(my,vaddq_f32(vabsq_f32(vv),speed));
                        }
                    }
                    if(!rmi_all_f4(good))return NAN;
                    x=vmaxvq_f32(mx);y=vmaxvq_f32(my);
#else
                    float vals[5*J*AX];
                    RmiGasF gases[J*AX];
                    for(int k=0;k<5;++k)for(int j=0;j<J;++j){
                        float z=j*(1.f/(J-1));
                        float left=j==J-1?u[5*n+k]:u[k]+z*(u[5*n+k]-u[k]);
                        float right=j==J-1?u[15*n+k]:u[10*n+k]+z*(u[15*n+k]-u[10*n+k]);
                        for(int t=0;t<AX;++t) vals[5*(j*AX+t)+k]=t==AX-1?right:left+(t*(1.f/(AX-1)))*(right-left);
                    }
                    if(rmi_prepare_gas_f(gamma,vals,gases,J*AX,&x,&y))return NAN;
#endif
                    vx=fmaxf(vx,x);vy=fmaxf(vy,y);++rep->cfl_full;
                }
                if(op->check) {
                    float a,c;
                    Domain low=*b;low.x=0;
                    to_dense(scratch,b->w,&low,op);
                    if(rmi_prepare_gas_f(gamma,scratch,temp,N*b->w,&a,&c))return NAN;
                    rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmax(a-vx,c-vy));
                }
            }
            if(b->h==R) {
                /* The four reconstructed corners enclose all bilinear
                   conserved states. Mass-weighted sound speed squared
                   equals the mean of corner a^2 plus gamma(gamma-1)/2
                   times velocity variance. Bound each component's
                   variance by one quarter of its squared range. */
                int m=b->w/AX,n=m*R;
                float vx0=0.f,vy0=0.f;
                y_traces_fine(scratch,scratch+5*n,b->q+5*n,m,m,m);
                y_traces_fine(scratch+10*n,scratch+15*n,b->q+10*n,m,m,m);
                if(rmi_prepare_gas_f(gamma,scratch,temp,4*n,&vx0,&vy0))return NAN;
                vx=fmaxf(vx,vx0);vy=fmaxf(vy,vy0);
                int need[n],nw=unresolved(temp,n,gamma,vx,vy,need);
                for(int l=0;l<nw;++l) {
                    int i=need[l];
                    const float *u=scratch+5*i;
                    float x=0.f,y=0.f;
#if defined(__aarch64__)
                    /* Evaluate the precomputed bilinear basis in four
                       adjacent axial slots. Preserve native gas arithmetic. */
                    RmiF4 mx=vdupq_n_f32(0),my=mx;
                    const RmiF4 zero=mx,inf=vdupq_n_f32(INFINITY);
                    RmiI4 good=vceqq_f32(zero,zero);
                    static const float phi[AX]={0*(1.f/(AX-1)),1*(1.f/(AX-1)),2*(1.f/(AX-1)),3*(1.f/(AX-1)),4*(1.f/(AX-1)),5*(1.f/(AX-1)),6*(1.f/(AX-1)),7*(1.f/(AX-1)),8*(1.f/(AX-1)),9*(1.f/(AX-1)),10*(1.f/(AX-1)),11*(1.f/(AX-1)),12*(1.f/(AX-1)),13*(1.f/(AX-1)),14*(1.f/(AX-1)),15*(1.f/(AX-1))};
                    for(int j=0;j<L;++j){
                        float z=j*(1.f/(L-1));
                        float left[4],right[4];
                        for(int k=0;k<4;++k){
                            left[k]=j==L-1?u[5*n+k]:u[k]+z*(u[5*n+k]-u[k]);
                            right[k]=j==L-1?u[15*n+k]:u[10*n+k]+z*(u[15*n+k]-u[10*n+k]);
                        }
                        for(int t=0;t<AX;t+=4){
                            RmiF4 a[4];
                            for(int k=0;k<4;++k){
                                a[k]=vfmaq_n_f32(vdupq_n_f32(left[k]),vld1q_f32(phi+t),right[k]-left[k]);
                                if(t==AX-4)a[k]=vsetq_lane_f32(right[k],a[k],3);
                            }
                            RmiF4 rho=a[0],inv=rmi_reciprocal_f4(rho);
                            RmiF4 uu=vmulq_f32(a[1],inv),vv=vmulq_f32(a[2],inv);
                            RmiF4 kin=vfmaq_f32(vmulq_f32(a[2],vv),a[1],uu);
                            RmiF4 pp=vmulq_n_f32(vfmsq_f32(a[3],kin,vdupq_n_f32(.5f)),gamma-1.f);
                            RmiF4 speed=vsqrtq_f32(vmulq_f32(vmulq_n_f32(pp,gamma),inv));
                            good=vandq_u32(good,vandq_u32(vcgtq_f32(rho,zero),vcgtq_f32(pp,zero)));
                            good=vandq_u32(good,vandq_u32(vcltq_f32(rho,inf),vcltq_f32(speed,inf)));
                            mx=vmaxq_f32(mx,vaddq_f32(vabsq_f32(uu),speed));
                            my=vmaxq_f32(my,vaddq_f32(vabsq_f32(vv),speed));
                        }
                    }
                    if(!rmi_all_f4(good))return NAN;
                    x=vmaxvq_f32(mx);y=vmaxvq_f32(my);
#else
                    float vals[5*L*AX];
                    RmiGasF gases[L*AX];
                    for(int k=0;k<5;++k)for(int j=0;j<L;++j){
                        float z=j*(1.f/(L-1));
                        float left=j==L-1?u[5*n+k]:u[k]+z*(u[5*n+k]-u[k]);
                        float right=j==L-1?u[15*n+k]:u[10*n+k]+z*(u[15*n+k]-u[10*n+k]);
                        for(int t=0;t<AX;++t) vals[5*(j*AX+t)+k]=t==AX-1?right:left+(t*(1.f/(AX-1)))*(right-left);
                    }
                    if(rmi_prepare_gas_f(gamma,vals,gases,L*AX,&x,&y))return NAN;
#endif
                    vx=fmaxf(vx,x);vy=fmaxf(vy,y);++rep->cfl_full;
                }
                if(op->check) {
                    float a,c;
                    Domain low=*b;low.x=0;
                    to_dense(scratch,b->w,&low,op);
                    if(rmi_prepare_gas_f(gamma,scratch,temp,N*b->w,&a,&c))return NAN;
                    rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmax(a-vx,c-vy));
                }
            }
            if(b->h==5) {
                int m=b->w/AX;
                for(int side=1;side<=2;++side)for(int x=0;x<m;++x)
                    if(wave_column(b->q+5*(x+5*m*side),m,gamma,op,grow,&vx,&vy,rep))return NAN;
            }
        }
        rep->t_cfl+=wall_clock()-when;
    }
    return vx/dx+vy/dy;
}
static void edge_state(float *out,Domain *b,int side,int stage,const Rule *op) {
    float *q=(stage?b->mid:b->q)+5*(side?b->w-1:0);
    if(b->condensed){
        int m=count_x(b->w);
        q=(stage?b->mid:b->q)+5*(side?3*m-1:m);
        for(int i=0;i<N;++i)memcpy(out+i*5,q,5*sizeof(float));
    } else if(b->h==1) for(int i=0;i<N;++i) memcpy(out+i*5,q,5*sizeof(float));
    else if(b->h==K) {
        int m=b->w/AX;
        float *endpoint=(stage?b->mid:b->q)+5*((1+side)*m*K+(side?m-1:0));
        stencil_lift(out,endpoint,1,m,1);
    }
    else if(b->h==R) {
        int m=b->w/AX;
        float *endpoint=(stage?b->mid:b->q)+5*((1+side)*m*R+(side?m-1:0));
        stencil_lift_fine(out,endpoint,1,m,1);
    }
    else if(b->h==5) {
        int m=b->w/AX;
        reconstruct_col(out,(stage?b->mid:b->q)+5*((1+side)*m*5+(side?m-1:0)),m,op);
        tracer_balance(out,1,N,1);
    }
    else for(int i=0;i<N;++i) memcpy(out+5*i,q+i*5*b->w,5*sizeof(float));
}
static int couplings(Domain *list,int nb,float gamma,float dy,const float *inflow,
                     RmiGasF inlet,double *net,int stage,const Rule *op) {
    /* Mixed POD/high-rank seams use all native shared faces and only then
       project the flux with the matching orientation. */
    float p[N*5],q[N*5],flux[N*5];
    RmiGasF a[N],b[N];
    memset(net,0,5*sizeof(double));
    for(int j=0;j<=nb;++j) {
        Domain *left=j?list+j-1:NULL,*right=j<nb?list+j:NULL;
        /* Constant/volume interfaces share one axial HLLC flux
           per transverse volume. Both sides use that flux integral. */
        if(op->mode==0 && left && right &&
           ((left->h==K && right->h==1)||(left->h==1 && right->h==K))){
            Domain *vol=left->h==K?left:right,*one=left->h==1?left:right;
            const int m=vol->w/AX, side=vol==left;
            const int pos=(side?2:1)*m*K+(side?m-1:0);
            const int n=one->condensed?count_x(one->w):one->w;
            const int cg=one->condensed?(side?0:2*n-1):(side?0:n-1);
            const float *low=(stage?one->mid:one->q)+5*(cg+(one->condensed?n:0));
            const RmiGasF lg=one->gas[cg];
            const float *v=(stage?vol->mid:vol->q)+5*pos;
            const RmiGasF *vg=vol->gas+pos;
            float *f=side?vol->right:vol->left;
            float *mean=side?one->left:one->right;
            for(int i=0;i<K;++i){
                if(side) rmi_face_f(v+5*i*m,vg[i*m],low,lg,0,f+5*i);
                else rmi_face_f(low,lg,v+5*i*m,vg[i*m],0,f+5*i);
            }
            for(int r=0;r<5;++r){
                float z=0;
                for(int i=1;i<K;++i)z+=f[5*i+r]-f[r];
                mean[r]=f[r]+z*(1.f/K);
            }
            continue;
        }
        /* Constant/volume interfaces share one axial HLLC flux
           per transverse volume. Both sides use that flux integral. */
        if(op->mode==0 && left && right &&
           ((left->h==R && right->h==1)||(left->h==1 && right->h==R))){
            Domain *vol=left->h==R?left:right,*one=left->h==1?left:right;
            const int m=vol->w/AX, side=vol==left;
            const int pos=(side?2:1)*m*R+(side?m-1:0);
            const int n=one->condensed?count_x(one->w):one->w;
            const int cg=one->condensed?(side?0:2*n-1):(side?0:n-1);
            const float *low=(stage?one->mid:one->q)+5*(cg+(one->condensed?n:0));
            const RmiGasF lg=one->gas[cg];
            const float *v=(stage?vol->mid:vol->q)+5*pos;
            const RmiGasF *vg=vol->gas+pos;
            float *f=side?vol->right:vol->left;
            float *mean=side?one->left:one->right;
            for(int i=0;i<R;++i){
                if(side) rmi_face_f(v+5*i*m,vg[i*m],low,lg,0,f+5*i);
                else rmi_face_f(low,lg,v+5*i*m,vg[i*m],0,f+5*i);
            }
            for(int r=0;r<5;++r){
                float z=0;
                for(int i=1;i<R;++i)z+=f[5*i+r]-f[r];
                mean[r]=f[r]+z*(1.f/R);
            }
            continue;
        }
        /* A volume-to-children interface has one flux on each child
           support. Lift the coarser endpoint to its two exact fine
           half-group means. Use the identical flux pair on both sides. */
        if(op->mode==0 && left && right &&
           ((left->h==K && right->h==R)||(left->h==R && right->h==K))){
            const int side=left->h==K;
            Domain *coarse=side?left:right, *fine=side?right:left;
            int m=coarse->w/AX, n=fine->w/AX;
            int ci=(1+side)*m*K+(side?m-1:0),fi=(2-side)*n*R+(side?0:n-1);
            const float *low=(stage?coarse->mid:coarse->q)+5*ci;
            const float *high=(stage?fine->mid:fine->q)+5*fi;
            const RmiGasF *hg=fine->gas+fi;
            float *ff=side?fine->left:fine->right;
            float *cf=side?coarse->right:coarse->left;
            y_traces(q,q+5*K,low,1,m,1);
            for(int i=0;i<K;++i)for(int v=0;v<5;++v){
                float t=low[5*m*i+v];
                float z=(q[5*K+5*i+v]-q[5*i+v])*(J/(4.f*(J-1)));
                p[10*i+v]=t-z;p[10*i+v+5]=t+z;
            }
            tracer_balance(p,1,R,1);
            if(rmi_prepare_gas_f(gamma,p,a,R,NULL,NULL))return 1;
            for(int i=0;i<R;++i){
                if(side)rmi_face_f(p+5*i,a[i],high+5*i*n,hg[i*n],0,ff+5*i);
                else rmi_face_f(high+5*i*n,hg[i*n],p+5*i,a[i],0,ff+5*i);
            }
            for(int i=0;i<K;++i)for(int v=0;v<5;++v)
                cf[5*i+v]=.5f*(ff[10*i+v]+ff[10*i+5+v]);
            continue;
        }
        /* Low-rank seams use five-row collocation on the richer side.
           Integrate with its exact POD mean weights on the rank-one side.
           Physical rank-one boundaries have exactly constant traces. */
        if(op->mode==0 && (!left || left->h<K) && (!right || right->h<K)
           && ((left && right) || (left?left:right)->h==1)) {
            const int n=(left && right)?5:1;
            for(int i=0;i<n;++i) {
                int l=left?(left->h==1?left->w-1:(11+i)*(left->w/AX)-1):0;
                int r=right?(right->h==1?0:(5+i)*(right->w/AX)):0;
                const float *p=left?(stage?left->mid:left->q)+5*l:inflow;
                if(left&&left->condensed) {
                    int m=count_x(left->w);l=2*m-1;
                    p=(stage?left->mid:left->q)+5*(3*m-1);
                }
                const RmiGasF a=left?left->gas[l]:inlet;
                if(right&&right->condensed)r=count_x(right->w);
                if(right) rmi_face_f(p,a,(stage?right->mid:right->q)+5*r,right->gas[right->condensed?0:r],0,flux+5*i);
                else rmi_physical_f(p,a,0,flux+5*i);
            }
            if(n==1) {
                if(left) memcpy(left->right,flux,5*sizeof(float));
                if(right) memcpy(right->left,flux,5*sizeof(float));
                for(int k=0;k<5;++k)net[k]+=(left?-1.:1.)*N*dy*flux[k];
            } else {
                float *full=left->h==5 ? left->right:right->left;
                float *mean=left->h==1 ? left->right:right->left;
                memcpy(full,flux,25*sizeof(float));
                for(int k=0;k<5;++k){
                    float a=0;
                    for(int i=1;i<5;++i) a+=op->sensor[2*N+10+i]*(flux[i*5+k]-flux[k]);
                    mean[k]=flux[k]+.2f*a;
                }
            }
            continue;
        }
        if(left) {
            edge_state(p,left,1,stage,op);
            if(rmi_prepare_gas_f(gamma,p,a,N,NULL,NULL))return 1;
        }
        if(right) {
            edge_state(q,right,0,stage,op);
            if(rmi_prepare_gas_f(gamma,q,b,N,NULL,NULL))return 1;
        }
        for(int i=0;i<N;++i) {
            float *f=flux+5*i;
            if(!left) rmi_face_f(inflow,inlet,q+5*i,b[i],0,f);
            else if(!right) rmi_physical_f(p+5*i,a[i],0,f);
            else rmi_face_f(p+5*i,a[i],q+5*i,b[i],0,f);
            if(!left || !right) for(int k=0;k<5;++k) net[k]+=(left?-1.:1.)*dy*f[k];
        }
        if(left) {
            if(op->mode==1 || left->h==N) memcpy(left->right,flux,sizeof flux);
            else if(left->h==K) stencil_test(left->right,flux,1,1,1);
            else if(left->h==R) stencil_test_fine(left->right,flux,1,1,1);
            else if(left->h==1) mean_col(left->right,flux,1,1);
            else project_col(left->right,flux,1,op);
        }
        if(right) {
            if(op->mode==1 || right->h==N) memcpy(right->left,flux,sizeof flux);
            else if(right->h==K) stencil_test(right->left,flux,1,1,1);
            else if(right->h==R) stencil_test_fine(right->left,flux,1,1,1);
            else if(right->h==1) mean_col(right->left,flux,1,1);
            else project_col(right->left,flux,1,op);
        }
    }
    return 0;
}

/* Native rmi_rhs_f from flux_v1.h except boundary fluxes provided by the
   reduced coupling above, and transverse contraction below for sampled POD. */
/* Project axial residual on each group. Internal fine faces cancel.
   The HLLC traces are still separated by dx on every surviving face. */
static void pair_axial(const float *q, const RmiGasF *g,int nx,int ny,
        float dx,float dy,const float *left,const float *right,float *rate) {
    const int n=nx*ny;
    const float *qleft=q+n*5,*qright=q+n*10;
    const RmiGasF *gleft=g+n,*gright=g+2*n;
    const int mode=0;
    const float tolerance=0;
    const float sx = (1.f/AX)/dx;
    size_t n_acoustic = 0;

    for (int j = 0; j < ny; ++j) {
        const size_t first = (size_t)j*nx, last = first+nx-1;
        float prior[5], f[5];
        memcpy(prior,left+j*5,sizeof prior);
        int i = 1;
#if defined(__aarch64__)
        RmiFlux4 previous;
        for (int k = 0; k < 5; ++k) previous.value[k] = vdupq_n_f32(prior[k]);
        for (; i+3 < nx; i+=4) {
            const size_t r = first+i, l = r-1;
            const RmiFlux4 next = rmi_face_f4(qright+5*l, gright+l, qleft+5*r, gleft+r, 0, mode, tolerance, &n_acoustic);
            RmiFlux4 difference;
            for (int k = 0; k < 5; ++k)
                difference.value[k] = vmulq_n_f32(vsubq_f32(vextq_f32(previous.value[k], next.value[k], 3),
                                                           next.value[k]), sx);
            rmi_store_f4(rate+5*l, difference, 0);
            previous = next;
        }
        for (int k = 0; k < 5; ++k) prior[k] = vgetq_lane_f32(previous.value[k], 3);
#endif
        for (; i < nx; ++i) {
            const size_t r = first+i, l = r-1;
            rmi_face_f(qright+5*l, gright[l], qleft+5*r, gleft[r], 0, f);
            for (int k = 0; k < 5; ++k) { rate[5*l+k] = sx * (prior[k]-f[k]); prior[k] = f[k]; }
        }
        memcpy(f,right+j*5,sizeof f);
        for (int k = 0; k < 5; ++k) {
            rate[5*last+k] = sx * (prior[k]-f[k]);

        }
    }
}
static void native_interior(const float *q, const RmiGasF *g,int nx,int ny,
        float dx,float dy,const float *left,const float *right,float *rate) {
    const int mode=0;
    const float tolerance=0;
    const float sx = 1.f/dx, sy = 1.f/dy;
    size_t n_acoustic = 0;

    for (int j = 0; j < ny; ++j) {
        const size_t first = (size_t)j*nx, last = first+nx-1;
        float prior[5], f[5];
        memcpy(prior,left+j*5,sizeof prior);
        int i = 1;
#if defined(__aarch64__)
        RmiFlux4 previous;
        for (int k = 0; k < 5; ++k) previous.value[k] = vdupq_n_f32(prior[k]);
        for (; i+3 < nx; i+=4) {
            const size_t r = first+i, l = r-1;
            const RmiFlux4 next = rmi_face_f4(q+5*l, g+l, q+5*r, g+r, 0, mode, tolerance, &n_acoustic);
            RmiFlux4 difference;
            for (int k = 0; k < 5; ++k)
                difference.value[k] = vmulq_n_f32(vsubq_f32(vextq_f32(previous.value[k], next.value[k], 3),
                                                           next.value[k]), sx);
            rmi_store_f4(rate+5*l, difference, 0);
            previous = next;
        }
        for (int k = 0; k < 5; ++k) prior[k] = vgetq_lane_f32(previous.value[k], 3);
#endif
        for (; i < nx; ++i) {
            const size_t r = first+i, l = r-1;
            rmi_face_f(q+5*l, g[l], q+5*r, g[r], 0, f);
            for (int k = 0; k < 5; ++k) { rate[5*l+k] = sx * (prior[k]-f[k]); prior[k] = f[k]; }
        }
        memcpy(f,right+j*5,sizeof f);
        for (int k = 0; k < 5; ++k) {
            rate[5*last+k] = sx * (prior[k]-f[k]);

        }
    }
    if (ny < N) return;
    for (int j = 0; j < ny; ++j) {
        const size_t upper = (size_t)j*nx, lower = (size_t)(j ? j-1 : ny-1)*nx;
        int i = 0;
#if defined(__aarch64__)
        for (; i+3 < nx; i+=4) {
            const size_t l = lower+i, r = upper+i;
            const RmiFlux4 f = rmi_face_f4(q+5*l, g+l, q+5*r, g+r, 1, mode, tolerance, &n_acoustic);
            RmiFlux4 down, up;
            for (int k = 0; k < 5; ++k) {
                up.value[k] = vmulq_n_f32(f.value[k], sy);
                down.value[k] = vnegq_f32(up.value[k]);
            }
            rmi_store_f4(rate+5*l, down, 1);
            rmi_store_f4(rate+5*r, up, 1);
        }
#endif
        for (; i < nx; ++i) {
            const size_t l = lower+i, r = upper+i;
            float f[5];
            rmi_face_f(q+5*l, g[l], q+5*r, g[r], 1, f);
            for (int k = 0; k < 5; ++k) {
                const float scaled = sy*f[k];
                rate[5*l+k] -= scaled;
                rate[5*r+k] += scaled;
            }
        }
    }
}
/* Sample y and y+1 separated by exactly one fine cell. Interpolate the sampled flux
   into the trial space and contract with the fine-grid backward difference. */
static int sampled_y(Domain *b,int stage,const Rule *op,float gamma,float sy,
                     float *plus,RmiGasF *pgas,float *flux) {
    const int m=5,w=b->w/AX,n=5*w;
    const float *restrict D=op->D;
    const float *restrict q=stage?b->mid:b->q;
    for(int i=0;i<m;++i) {
        float *restrict p=plus+i*n;
        for(int k=0;k<n;++k) {
            float z=0;
            for(int j=1;j<m;++j) z+=D[i*m+j]*(q[j*n+k]-q[k]);
            p[k]=q[i*n+k]+z;
        }
    }
    if(rmi_prepare_gas_f(gamma,plus,pgas,w*m,NULL,NULL))return 1;
    size_t dummy=0;
    int k=0;
#if defined(__aarch64__)
    for(;k+3<w*m;k+=4) {
        RmiFlux4 f=rmi_face_f4(q+5*k,b->gas+k,plus+5*k,pgas+k,1,0,0,&dummy);
        rmi_store_f4(flux+5*k,f,0);
    }
#endif
    for(;k<w*m;++k) rmi_face_f(q+5*k,b->gas[k],plus+5*k,pgas[k],1,flux+5*k);
    for(int i=0;i<m;++i) {
        float *restrict f=b->rate+i*n;
        for(int r=0;r<n;++r) {
            float z=0;
            for(int j=1;j<m;++j) z+=D[m*m+i*m+j]*(flux[j*n+r]-flux[r]);
            f[r]+=sy*z;
        }
    }
    return 0;
}
static int stage(Domain *list,int nb,int branch,float dt,const TileMap *map,
                 const Rule *op,const float *inflow,RmiGasF inlet,float gamma,
                 float dx,float dy,float *scratch,RmiGasF *gp,double *net,Report *rep) {
    FastReceipt *stat=&rep->stat;
    double t=wall_clock();
    if(couplings(list,nb,gamma,dy,inflow,inlet,net,branch,op)) return 1;
    rep->n_seams+=nb-1;
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        const int w=b->w,h=b->h,n=5*w;
        const float *p=branch?b->mid:b->q;
        int support=op->mode==1?N:h;
        if(h<N && op->mode==1) {
            /* Unsampled reduced parent. Decode the same cardinal state
               onto all rows and apply the exact test to the native rate. */
            Domain low=*b;
            low.x=0; low.q=(float *)p;
            to_dense(scratch,w,&low,op);
            if(rmi_prepare_gas_f(gamma,scratch,gp,w*N,NULL,NULL))return 1;
            native_interior(scratch,gp,w,N,dx,dy,b->left,b->right,scratch+w*5*N);
            if(h==1){mean_col(b->rate,scratch+w*5*N,w,w);if(b->condensed)encode_load(b->rate,w);}
            else if(h==K) {
                stencil_test(scratch,scratch+w*5*N,w,w,w);
                test_pairs(b->rate,scratch,w,K);
            }
            else if(h==R) {
                stencil_test_fine(scratch,scratch+w*5*N,w,w,w);
                test_pairs(b->rate,scratch,w,R);
            }
            else {compress(scratch,scratch+w*5*N,w,w,op,0);test_pairs(b->rate,scratch,w,5);}
        } else {
            if(b->condensed)axial_rate(p,b->gas,w,dx,b->left,b->right,b->rate,scratch);
            else if(VOL(h)||h==5)pair_axial(p,b->gas,w/AX,h,dx,dy,b->left,b->right,b->rate);
            else native_interior(p,b->gas,w,h,dx,dy,b->left,b->right,b->rate);
            if(h==K && stencil_sample(b,branch,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
            if(h==R && stencil_sample_fine(b,branch,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
            if(h==5 && sampled_y(b,branch,op,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
        }
        rep->middle+=VOL(h)*w; rep->enriched+=(h==R)*w;
        rep->low+=(!b->rich)*w;
        rep->constant+=(h==1)*w;
        rep->visits+=w;
        const int shared=j?((!op->mode && h<K && list[j-1].h<K)?5:N):0;
        int occupied=shared;
        if(j&&op->mode==0 && ((h==K && list[j-1].h==1) || (h==1 && list[j-1].h==K)))occupied=K;
        if(j&&op->mode==0 && ((h==R && list[j-1].h==1) || (h==1 && list[j-1].h==R)))occupied=R;
        if(j&&VOL(h)&&VOL(list[j-1].h)){
            rep->seam_pair++;
            if(op->mode==0)occupied=R;
        }
        stat->hllc+=occupied+(support==1?(b->condensed?count_x(w):w)-1:support*(((VOL(support)||support==5)?2*w/AX:2*w)-1));
        stat->total+=N*(2*w-1)+(j?N:0);
    }
    stat->rhs_seconds+=wall_clock()-t;
    t=wall_clock();
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        const int w=b->w,n=5*(b->condensed?count_x(w):((VOL(b->h) || b->h==5)?w/AX:w));
        float *out=branch?b->q:b->mid;
        if(b->rich) {
            double prev=stat->visited_tiles-stat->skipped_tiles;
            if(decode(out,b->q,b->mid,b->rate,NULL,NULL,NULL,w,N,dt,gamma,map,branch+1,stat)) return 1;
            rep->active_stage_maps+=stat->visited_tiles-stat->skipped_tiles-prev;
        } else {
            /* Full rank cardinal coordinates need no null-space projection. */
            if(branch) {
                for(int l=0;l<b->h*n;++l) out[l]=b->q[l]+.5f*(b->mid[l]-b->q[l]+dt*b->rate[l]);
            } else {
                for(int l=0;l<b->h*n;++l) out[l]=b->q[l]+dt*b->rate[l];
            }
            if(b->h==5) restrict_tracer(out,w/AX,op);
            if(VOL(b->h))tracer_balance(out,w/AX,b->h,w/AX);
        }
    }
    stat->decode_seconds+=wall_clock()-t;
    return 0;
}

int solve_sampled(int nx,double dx,double dy,double gamma,double cfl,const float *initial,
                  const float *inflow,int frames,const double *times,const TileMap *map,
                  const Rule *op,float *output,double *budget,double *steps,int maxsteps,
                  Report *rep,double *history,int *segments,float *tile_output) {
    const int dim=nx*N*5;
    const int compact=op->mode==0 && !op->check;
    memset(rep,0,sizeof *rep);
    FastReceipt *s=&rep->stat;
    s->min_dt=INFINITY;
    if(op->m!=5 || nx%AX || nx<AX || op->m>M || op->m<4 ||
       map->compensate || op->stride<=0) return 9;
    float *store=malloc((op->mode==1?5:4)*dim*sizeof(float));
    RmiGasF *gas=malloc(2*nx*N*sizeof(*gas));
    Domain *list=calloc(nx/4,sizeof(Domain));
    int ret=0;
    if(!list || !gas || !store){ret=1;goto done;}
    float *scratch=store+3*dim;
    RmiGasF inlet;
    int nb=1,it=0;double budget_error=0.;
    double time=0.,start[5]={0},net[5]={0};
    list[0]=(Domain){.x=0,.w=nx,.h=N,.rich=1,.q=store,.mid=store+dim,.rate=store+2*dim,.gas=gas};
    if(rmi_gas_f(gamma,inflow,&inlet) ||
       decode(store,initial,NULL,NULL,NULL,NULL,NULL,nx,N,0,gamma,map,0,s)) {ret=2;goto done;}
    for(int i=0;i<dim;++i) start[i%5]+=initial[i];
    float grow=0.f;
    for(int y=0;y<N;++y) {
        float sum=0.f;
        for(int i=0;i<op->m;++i)sum+=fabsf(op->decode[y*op->m+i]);
        grow=fmaxf(grow,.5f*(sum-1.f)+1e-4f);
    }
    if(op->mode!=2) nb=partition(list,nb,nx,store,gas,scratch,op,map,rep);
    if(nb<=0){ret=3;goto done;}
    double wave=gas_all(list,nb,op,rep,gamma,dx,dy,inlet,0,grow,scratch,gas+nx*N);
    for(int f=0;f<frames;++f) {
        while(times[f]-time>1e-14) {
            if(it>=maxsteps || !(wave>0.) || !isfinite(wave)){ret=4;goto done;}
            double dt=fmin(cfl/wave,times[f]-time);
            double boundary[2][5];
            for(int b=0;b<2;++b) {
                if(stage(list,nb,b,dt,map,op,inflow,inlet,gamma,dx,dy,scratch,gas+nx*N,boundary[b],rep)) {
                    ret=5+b;goto done;
                }
                if(b && op->mode!=2 && ((it+1)%op->stride==0 || it==255 || it==op->delay-1)) {
                    nb=partition(list,nb,nx,store,gas,scratch,op,map,rep);
                    if(nb<=0){ret=7;goto done;}
                }
                double t=wall_clock();
                wave=gas_all(list,nb,op,rep,gamma,dx,dy,inlet,!b,grow,scratch,gas+nx*N);
                s->gas_seconds+=wall_clock()-t;
                if(!isfinite(wave)){ret=8;goto done;}
            }
            for(int v=0;v<5;++v) net[v]+=.5*dt*(boundary[0][v]+boundary[1][v]);
            time+=dt;steps[it++]=dt;s->steps=it;
            s->min_dt=fmin(s->min_dt,dt);s->max_dt=fmax(s->max_dt,dt);
        }
        time=times[f];
        if(time<=4.)rep->enriched_after_4=rep->enriched;
        if(f==frames-1)rep->enriched_after_4=rep->enriched-rep->enriched_after_4;
        double t=wall_clock();
        float *p=compact?output+(size_t)nx*5*f:output+(size_t)dim*f;
        double sum[5]={0};
        int *record=segments+(size_t)(1+nx/2)*f;
        int count=0;
        for(int j=0;j<nb;++j) {
            Domain *b=list+j;
            int rows=b->h==1?1:N;
            int pitch=nx;
            float *values=p+5*b->x;
            if (!compact) {
                to_dense(p,nx,b,op);
            } else if (b->h==1) {
                if (b->condensed) decode_x(values,b->q,b->w);
                else memcpy(values,b->q,5*b->w*sizeof(float));
            } else {
                Domain local=*b;
                local.x=0;
                to_dense(tile_output,b->w,&local,op);
                memcpy(values,tile_output,5*b->w*sizeof(float));
                record[1+2*count]=b->x;
                record[2+2*count]=b->w;
                ++count;
                values=tile_output;
                pitch=b->w;
                tile_output+=(size_t)N*b->w*5;
            }
            if(VOL(b->h)){
                for(int k=0;k<5*b->w*b->h/AX;++k)sum[k%5]+=(double)(AX*(N/b->h))*b->q[k];
            }else if(b->condensed){
                int n=count_x(b->w);
                for(int i=0;i<n;++i)for(int k=0;k<5;++k)
                    sum[k]+=(double)(N*width_x(b->w,i))*b->q[5*i+k];
            }else if(b->h==1){
                for(int k=0;k<5*b->w;++k)sum[k%5]+=(double)N*b->q[k];
            }else{
                for(int y=0;y<N;++y)for(int k=0;k<5*b->w;++k)
                    sum[k%5]+=values[5*y*pitch+k];
            }
        }
        record[0]=count;
        if(op->check) {
            double dense[5]={0};
            for(int k=0;k<5*N*nx;++k)dense[k%5]+=p[k];
            for(int v=0;v<5;++v)budget_error=fmax(budget_error,2*dx*dy*fabs(dense[v]-sum[v]));
            if(f==frames-1)fprintf(stderr,"maximum output integral discrepancy %.17g\n",budget_error);
            if(!(budget_error<1e-5)){ret=10;goto done;}
        }
        for(int v=0;v<5;++v) {
            double err=dx*dy*(sum[v]-start[v])-net[v];
            budget[5*f+v]=err;
            s->peak_conservation=fmax(s->peak_conservation,fabs(err));
        }
        history[4*f]=s->steps;history[4*f+1]=rep->low;history[4*f+2]=rep->visits;history[4*f+3]=nb;
        rep->t_save+=wall_clock()-t;
    }
done:
    free(list);free(gas);free(store);
    return ret;
}
