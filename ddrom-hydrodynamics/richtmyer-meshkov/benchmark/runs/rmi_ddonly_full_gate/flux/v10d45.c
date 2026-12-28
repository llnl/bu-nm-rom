#define AX 10
#define AMPLITUDE 0.45f
/* Transverse POD with sampled HLLC. All high-rank test maps, HLLC evaluations
   and stage updates use the frozen bulk solver. No changes to its kernels. */
#include "../../rmi_dg_eqp3/solver_bulk.c"
#define N 96
#define M 16

typedef struct {
    int m, stride, pad, mode, check;
    float cutoff, tracer, floor;
    const float *decode,*test,*D,*sensor;
} Rule;
typedef struct {
    int x,w,h,rich;
    float *q,*mid,*rate;
    RmiGasF *gas;
    float left[5*N],right[5*N];
} Domain;
typedef struct {
    FastReceipt stat;
    double low, visits, cfl_full, cfl_maxerr, reassign, n_seams;
    double t_space,t_transfer,t_cfl,t_save,mean,rich,limited,active,sampled_seam;
    double audit_states,rho_min,p_min,y_min,y_max;
} Report;
#ifndef AX
#define AX 10
#define AMPLITUDE .32f
#endif
/* One x-coefficient per rank-one group and per field. R is the fine
   group mean. D lifts two endpoint traces through an opposed Haar detail
   from nearest coefficient slopes, with R D(c)=c identically. */
static inline float detail(float l,float m,float r,float amplitude){
    float a=m-l,b=r-m;
    return amplitude*(fmaxf(0,fminf(a,b))+fminf(0,fmaxf(a,b)));
}
static inline int count_x(int width){return (width+AX-1)/AX;}
static inline int width_x(int w,int i){return w-i*AX<AX?w-i*AX:AX;}
static void encode_x(float *q,int w){
    const int n=count_x(w);
    for(int i=0;i<n;++i){
        int u=width_x(w,i);
        const float *p=q+5*i*AX;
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
            for(int i=0;i<h;++i)memcpy(dest+5*(j*AX+s*h+i),p,5*sizeof(float));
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
    const float g=1.f/(AX*dx);
    for(int k=0;k<5*(n-1);++k)rate[k]=(flux[k]-flux[k+5])*g;
    for(int k=5*(n-1);k<5*n;++k)rate[k]=(flux[k]-flux[k+5])/(width_x(w,n-1)*dx);
}


static inline void reconstruct_col(float *out,const float *restrict q,int w,const Rule *op) {
    const int m=3;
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
    const int m=3;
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
   at three equispaced DG rows. A is square and invertible. */
static void to_dense(float *out,int nx,Domain *b,const Rule *op) {
    const int w=b->w;
    if (b->h==1) {
        decode_x(out+5*b->x,b->q,w);
        for(int y=1;y<N;++y)memcpy(out+5*(nx*y+b->x),out+5*b->x,5*w*sizeof(float));
    } else if (b->h==N) {
        for(int y=0;y<N;++y)
            memcpy(out+5*(nx*y+b->x),b->q+5*w*y,5*w*sizeof(float));
    } else {
        for(int y=0;y<N;++y) {
            float *p=out+5*(nx*y+b->x);
            const float *a=op->decode+y*b->h;
            for(int k=0;k<w*5;++k) {
                float z=0.f;
                for(int i=1;i<3;++i) z+=a[i]*(b->q[5*i*w+k]-b->q[k]);
                p[k]=b->q[k]+z;
            }
        }
    }
}


/* The first real POD pair has a closed lower bound at every fine row.
   Contract only the tracer deviation from a fixed-mass density multiple.
   For each of tracer and complement use a convex blend of lower bounds. */
static inline float harmonic_min(float a,float b,float c) {
    float v=a+b+c, x=2.f*a-b-c, y=b-c;
    return (v-sqrtf(x*x+3.f*y*y))*(1.f/3.f);
}
static int tracer_trial(float *q,int w,Report *log) {
    int limits=0;
    for(int x=0;x<w;++x) {
        float *a=q+5*x, *b=a+5*w, *c=b+5*w;
        if ((a[4]==0.f && b[4]==0.f && c[4]==0.f) ||
            (a[4]==a[0] && b[4]==b[0] && c[4]==c[0])) continue;
        float f=harmonic_min(a[4],b[4],c[4]);
        float g=harmonic_min(a[0]-a[4],b[0]-b[4],c[0]-c[4]);
        if(f>=-2.e-7f && g>=-2.e-7f)continue;
        float mass=a[0]+b[0]+c[0], tracer=a[4]+b[4]+c[4];
        float complement=(a[0]-a[4])+(b[0]-b[4])+(c[0]-c[4]);
        float factor=tracer<.5f*mass?tracer/mass:1.f-complement/mass;
        if(!(factor>=-1.e-6f && factor<=1.000001f))return 1;
        float rho_min=harmonic_min(a[0],b[0],c[0]);
        if(!(rho_min>0.f))return 1;
        float theta=1.f;
        if(f<0.f) {float m=rho_min*factor; theta=fminf(theta,m/(m-f));}
        if(g<0.f) {float m=rho_min*(1.f-factor); theta=fminf(theta,m/(m-g));}
        theta=fmaxf(theta,0.f)*(1.f-2.e-6f);
        for(int j=0;j<3;++j) {
            float *t=a+5*w*j;
            t[4]=factor*t[0]+theta*(t[4]-factor*t[0]);
        }
        ++limits;
    }
    log->limited+=limits;
    return 0;
}
static void compress(float *restrict out,const float *restrict q,int w,int nx,const Rule *op,int dense) {
    const int m=3;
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

/* Select nested donor transverse spaces by the magnitude of the first
   retained pair. The low-to-mean interface is tested on the exact mean
   and shares a sampled face rule with the nonconstant trial. */
static int partition(Domain *list,int nb,int nx,float *store,RmiGasF *gas,
                     float *scratch,const Rule *op,const TileMap *map,Report *log) {
    Rule early=*op;
    if(log->stat.steps<1) {
        early.cutoff=.58f;
        early.floor=.01f;
        op=&early;
    }
    int mark[nx/4],high[nx/4],old[nx/4];
    double begin=wall_clock();
    const int dim=nx*5*N;
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        int h=b->h,w=b->w;
        for(int x=0;x<w;x+=4) {
            const int k=(b->x+x)/4;
            old[k]=h;
            mark[k]=op->floor<0.f?3:1;
            if(h==1) continue;
            for(int r=0;r<4;++r) {
                const float *p=b->q+5*(x+r);
                float a[4]={0}, d[4]={0};
                float qsum=0.f, ls=0.f;
                for(int i=0;i<h;++i) {
                    const float *q=p+5*w*i;
                    const float v=h==N?op->sensor[i]:op->sensor[2*N+i], t=h==N?op->sensor[N+i]:op->sensor[2*N+3+i];
                    for(int c=0;c<4;++c) {
                        a[c]+=v*(q[c]-p[c]);
                        d[c]+=t*(q[c]-p[c]);
                    }
                    qsum+=q[4]; ls+=q[0]-q[4];
                }
                float m=0.f;
                for(int c=0;c<4;++c) m=fmaxf(m,a[c]*a[c]+d[c]*d[c]);
                const float eps=op->cutoff*h/N, small=op->floor*h/N;
                if(m>small*small)mark[k]=3;
                if(m>eps*eps || (qsum>op->tracer*h && ls>op->tracer*h)) {mark[k]=N;break;}
            }
        }
    }
    int change=0;
    for(int k=0;k<nx/4;++k) {
        high[k]=mark[k];
        for(int i=k-op->pad;i<=k+op->pad;++i)
            if(i>=0 && i<nx/4 && mark[i]>=3 && high[k]<3) high[k]=3;
        change|=high[k]!=old[k];
    }
    if(!change) {log->t_transfer+=wall_clock()-begin;return nb;}
    /* Retain the old coordinates in compact form, transferring means and
       selected rows directly without reprojecting unchanged coordinates. */
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        if(b->h==1){
            edges_x(b->q,b->w);
            decode_x(scratch+5*b->x,b->q,b->w);
        } else for(int y=0;y<b->h;++y)
            memcpy(scratch+5*(nx*y+b->x),b->q+5*b->w*y,5*b->w*sizeof(float));
    }
    ++log->reassign;
    nb=0;
    for(int x=0,end;x<nx;x=end) {
        int h=high[x/4];
        for(end=x+4;end<nx && high[end/4]==h;end+=4){}
        Domain *b=list+nb++;
        int w=end-x, offset=x*N*5;
        *b=(Domain){.x=x,.w=w,.h=h,.rich=h==N,
                    .q=store+offset,.mid=store+dim+offset,.rate=store+2*dim+offset,
                    .gas=gas+x*N};
        for(int i=x,e;i<end;i=e){
            int before=old[i/4];
            for(e=i+4;e<end && old[e/4]==before;e+=4){}
            float *dst=b->q+5*(i-x);
            float *src=scratch+5*i;
            if(before==h || before==1){
                for(int y=0;y<h;++y)
                    memcpy(dst+5*y*w,src+(before==1?0:5*y*nx),(e-i)*5*sizeof(float));
            }else if(h==1){
                for(int k=0;k<(e-i)*5;++k){
                    float z=0.f;
                    for(int y=1;y<before;++y)z+=src[k+5*y*nx]-src[k];
                    dst[k]=src[k]+z/before;
                }
            }else if(h==3){
                for(int y=0;y<3;++y)
                    for(int k=0;k<(e-i)*5;++k){
                        float z=0.f;
                        for(int r=1;r<N;++r)z+=op->test[y*N+r]*(src[k+5*r*nx]-src[k]);
                        dst[k+y*w*5]=src[k]+z;
                    }
            }else{
                for(int y=0;y<N;++y)
                    for(int k=0;k<(e-i)*5;++k)
                        dst[k+y*w*5]=src[k]+(op->decode[3*y+1]*(src[k+5*nx]-src[k])+op->decode[3*y+2]*(src[k+10*nx]-src[k]));
            }
            if(h==N && before!=N)for(int u=i;u<e;u+=4) {
                float tile[80];
                for(int y=0;y<N;y+=4) {
                    float *p=b->q+((y*w)+(u-x))*5;
                    for(int r=0;r<4;++r) memcpy(tile+20*r,p+5*w*r,20*sizeof(float));
                    if(decode(tile,tile,NULL,NULL,NULL,NULL,NULL,4,4,0.f,1.4f,map,0,&log->stat)) return -1;
                    for(int r=0;r<4;++r) memcpy(p+5*w*r,tile+20*r,20*sizeof(float));
                }
            }
        }
        if(h==1)encode_x(b->q,w);
        if(h==3 && tracer_trial(b->q,w,log))return -1;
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
static double gas_all(Domain *list,int nb,const Rule *op,Report *rep,float gamma,
                      double dx,double dy,RmiGasF inlet,int stage,float grow) {
    float vx=fabsf(inlet.u)+inlet.a,vy=fabsf(inlet.v)+inlet.a;
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        float x=0,y=0;
        float *p=stage?b->mid:b->q;
        int cells=b->h*b->w;
        if(b->h==1){
            int nx=count_x(b->w);
            edges_x(p,b->w);
            p+=5*nx;
            cells=2*nx;
        }
        if(rmi_prepare_gas_f(gamma,p,b->gas,cells,stage?NULL:&x,stage?NULL:&y)) return NAN;
        vx=fmaxf(vx,x); vy=fmaxf(vy,y);
    }
    if(!stage) {
        double when=wall_clock();
        for(int j=0;j<nb;++j) {
            Domain *b=list+j;
            if(b->h==3) for(int x=0;x<b->w;++x)
                if(wave_column(b->q+5*x,b->w,gamma,op,grow,&vx,&vy,rep)) return NAN;
        }
        rep->t_cfl+=wall_clock()-when;
    }
    if(op->check) {
        /* Check every reconstructed fine cell (including intermediate stages).
           A rank-1 state is identical at all 96 rows. */
        for(int j=0;j<nb;++j){
            Domain *b=list+j;
            const float *state=stage?b->mid:b->q;
            for(int i=0;i<b->w;++i) {
                float tmp[5*N];
                const float *p=state+5*i;
                int stride=b->w;
                if(b->h==1) {
                    const int group=i/AX,side=(i-group*AX>=width_x(b->w,group)/2);
                    p=state+5*(group+(side+1)*count_x(b->w));
                }
                if(b->h==3) {
                    reconstruct_col(tmp,p,b->w,op);
                    p=tmp; stride=1;
                }
                for(int y=0;y<(b->h==1?1:N);++y) {
                    const float *q=p+y*stride*5;
                    float pressure=pressure32(q,gamma),fraction=q[4]/q[0];
                    if(!(q[0]>0.f) || !(pressure>0.f) || !isfinite(fraction))return NAN;
                    rep->rho_min=fmin(rep->rho_min,q[0]);
                    rep->p_min=fmin(rep->p_min,pressure);
                    rep->y_min=fmin(rep->y_min,fraction);
                    rep->y_max=fmax(rep->y_max,fraction);
                }
                rep->audit_states+=N;
            }
        }
    }
    return vx/dx+vy/dy;
}
static void edge_state(float *out,Domain *b,int side,int stage,const Rule *op) {
    float *q=(stage?b->mid:b->q)+5*(side?b->w-1:0);
    if(b->h==1) {
        int n=count_x(b->w);
        q=(stage?b->mid:b->q)+5*(side?3*n-1:n);
        for(int y=0;y<N;++y)memcpy(out+5*y,q,5*sizeof(float));
    }
    else if(b->h<N) reconstruct_col(out,q,b->w,op);
    else for(int i=0;i<N;++i) memcpy(out+5*i,q+i*5*b->w,5*sizeof(float));
}
static int couplings(Domain *list,int nb,float gamma,float dy,const float *inflow,
                     RmiGasF inlet,double *net,int stage,const Rule *op,Report *rep) {
    /* Mixed POD/high-rank seams use all native shared faces and only then
       project the flux with the matching orientation. */
    float p[N*5],q[N*5],flux[N*5];
    RmiGasF a[N],b[N];
    memset(net,0,5*sizeof(double));
    for(int j=0;j<=nb;++j) {
        Domain *left=j?list+j-1:NULL,*right=j<nb?list+j:NULL;
        int h=left?left->h:0;
        if(right && right->h>h)h=right->h;
        if(h<N && op->mode==0) {
            for(int i=0;i<h;++i) {
                int l=left?(left->h==1?0:i)*left->w+left->w-1:0;
                int r=right?(right->h==1?0:i)*right->w:0;
                float *f=flux+5*i;
                float *pl=left?(stage?left->mid:left->q)+5*l:NULL;
                float *pr=right?(stage?right->mid:right->q)+5*r:NULL;
                if(left && left->h==1){
                    int m=count_x(left->w);l=2*m-1;
                    pl=(stage?left->mid:left->q)+5*(3*m-1);
                }
                if(right && right->h==1)pr=(stage?right->mid:right->q)+5*count_x(right->w);
                if(!left)rmi_face_f(inflow,inlet,pr,right->gas[r],0,f);
                else if(!right)rmi_physical_f(pl,left->gas[l],0,f);
                else rmi_face_f(pl,left->gas[l],pr,right->gas[r],0,f);
                if(!left || !right)for(int k=0;k<5;++k)net[k]+=(left?-1.:1.)*(N/h)*dy*f[k];
            }
            for(int side=0;side<2;++side) {
                Domain *b=side?right:left;
                if(!b)continue;
                float *dest=side?b->left:b->right;
                if(b->h==h)memcpy(dest,flux,5*h*sizeof(float));
                else for(int k=0;k<5;++k)dest[k]=flux[k]+((flux[k+5]-flux[k])+(flux[k+10]-flux[k]))*(1.f/3.f);
            }
            if(left && right) rep->sampled_seam+=N-h;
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
            else if(left->h==1) {
                for(int k=0;k<5;++k) {
                    float v=0.f;
                    for(int i=1;i<N;++i)v+=flux[i*5+k]-flux[k];
                    left->right[k]=flux[k]+v/N;
                }
            } else project_col(left->right,flux,1,op);
        }
        if(right) {
            if(op->mode==1 || right->h==N) memcpy(right->left,flux,sizeof flux);
            else if(right->h==1) {
                for(int k=0;k<5;++k) {
                    float v=0.f;
                    for(int i=1;i<N;++i)v+=flux[i*5+k]-flux[k];
                    right->left[k]=flux[k]+v/N;
                }
            } else project_col(right->left,flux,1,op);
        }
    }
    return 0;
}

/* Native rmi_rhs_f from flux_v1.h except boundary fluxes provided by the
   reduced coupling above, and transverse contraction below for sampled POD. */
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
    const int m=3,w=b->w,n=5*w;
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
    if(couplings(list,nb,gamma,dy,inflow,inlet,net,branch,op,rep)) return 1;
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
            if(h==3) compress(b->rate,scratch+w*5*N,w,w,op,0);
            else {
                float *rate=scratch+w*5*N;
                for(int i=0;i<n;++i){
                    float v=0.f;
                    for(int y=1;y<N;++y)v+=rate[y*n+i]-rate[i];
                    b->rate[i]=rate[i]+v/N;
                }
                encode_x(b->rate,w);
            }
        } else if(h==1){
            axial_rate(p,b->gas,w,dx,b->left,b->right,b->rate,scratch);
        } else {
            native_interior(p,b->gas,w,h,dx,dy,b->left,b->right,b->rate);
            if(h==3 && sampled_y(b,branch,op,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
        }
        rep->mean+=(h==1)*w;
        rep->rich+=(h==N)*w;
        rep->low+=(!b->rich)*w;
        rep->visits+=w;
        stat->hllc+=support*((h==1 && op->mode==0?count_x(w):2*w)-1)+(j?N:0);
        stat->total+=N*(2*w-1)+(j?N:0);
    }
    stat->rhs_seconds+=wall_clock()-t;
    t=wall_clock();
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        const int w=b->w,n=5*(b->h==1?count_x(w):w);
        float *out=branch?b->q:b->mid;
        if(b->rich) {
            double prev=stat->visited_tiles-stat->skipped_tiles;
            if(decode(out,b->q,b->mid,b->rate,NULL,NULL,NULL,w,N,dt,gamma,map,branch+1,stat)) return 1;
            rep->active+=stat->visited_tiles-stat->skipped_tiles-prev;
        } else {
            /* Full rank cardinal coordinates need no null-space projection. */
            if(branch) {
                for(int l=0;l<b->h*n;++l) out[l]=b->q[l]+.5f*(b->mid[l]-b->q[l]+dt*b->rate[l]);
            } else {
                for(int l=0;l<b->h*n;++l) out[l]=b->q[l]+dt*b->rate[l];
            }
            if(b->h==3 && tracer_trial(out,w,rep)) return 1;
        }
    }
    stat->decode_seconds+=wall_clock()-t;
    return 0;
}

int solve_sampled(int nx,double dx,double dy,double gamma,double cfl,const float *initial,
                  const float *inflow,int frames,const double *times,const TileMap *map,
                  const Rule *op,float *output,double *budget,double *steps,int maxsteps,
                  Report *rep,double *history) {
    const int dim=nx*N*5;
    memset(rep,0,sizeof *rep);
    FastReceipt *s=&rep->stat;
    s->min_dt=INFINITY;
    if(op->check) {rep->rho_min=rep->p_min=rep->y_min=INFINITY; rep->y_max=-INFINITY;}
    if(op->m!=3 || nx%4 || nx<4 || op->m>M || op->m<3 ||
       map->compensate || op->stride<=0) return 9;
    float *store=malloc((op->mode==1?5:4)*dim*sizeof(float));
    RmiGasF *gas=malloc(2*nx*N*sizeof(*gas));
    Domain *list=calloc(nx/4,sizeof(Domain));
    int ret=0;
    if(!list || !gas || !store){ret=1;goto done;}
    float *scratch=store+3*dim;
    RmiGasF inlet;
    int nb=1,it=0;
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
    double wave=gas_all(list,nb,op,rep,gamma,dx,dy,inlet,0,grow);
    for(int f=0;f<frames;++f) {
        while(times[f]-time>1e-14) {
            if(it>=maxsteps || !(wave>0.) || !isfinite(wave)){ret=4;goto done;}
            double dt=fmin(cfl/wave,times[f]-time);
            double boundary[2][5];
            for(int b=0;b<2;++b) {
                if(stage(list,nb,b,dt,map,op,inflow,inlet,gamma,dx,dy,scratch,gas+nx*N,boundary[b],rep)) {
                    ret=5+b;goto done;
                }
                if(b && op->mode!=2 && (it+1)%op->stride==0) {
                    nb=partition(list,nb,nx,store,gas,scratch,op,map,rep);
                    if(nb<=0){ret=7;goto done;}
                }
                double t=wall_clock();
                wave=gas_all(list,nb,op,rep,gamma,dx,dy,inlet,!b,grow);
                s->gas_seconds+=wall_clock()-t;
                if(!isfinite(wave)){ret=8;goto done;}
            }
            for(int v=0;v<5;++v) net[v]+=.5*dt*(boundary[0][v]+boundary[1][v]);
            time+=dt;steps[it++]=dt;s->steps=it;
            s->min_dt=fmin(s->min_dt,dt);s->max_dt=fmax(s->max_dt,dt);
        }
        time=times[f];
        double t=wall_clock();
        float *p=output+dim*f;
        for(int j=0;j<nb;++j) to_dense(p,nx,list+j,op);
        double sum[5]={0};
        /* Contract the volume test directly on the active trial support.
           Each rank-one fine column repeats its decoded state N times. */
        for(int j=0;j<nb;++j) {
            Domain *b=list+j;
            const int h=b->h==1?1:N;
            for(int y=0;y<h;++y){
                const float *v=p+5*(nx*y+b->x);
                for(int k=0;k<5*b->w;++k)sum[k%5]+=(N/h)*(double)v[k];
            }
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
    s->hllc-=rep->sampled_seam;
    free(list);free(gas);free(store);
    return ret;
}
