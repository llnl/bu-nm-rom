/* Transverse POD with sampled HLLC. All high-rank test maps, HLLC evaluations
   and stage updates use the frozen bulk solver. No changes to its kernels. */
#include "../../rmi_dg_eqp3/solver_bulk.c"
#define N 96
#define M 16

typedef struct {
    int m, stride, pad, mode, check;
    float cutoff, tracer;
    const float *decode,*test,*D,*sensor;
    float weak; int buffer;float strong,front,gradient; int hold;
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
    double t_space,t_transfer,t_cfl,t_save,constant,middle;
} Report;
/* Periodic local cardinal trial subspace. D reproduces constants and
   the fine mean, S selects every Jth row, T=S+1*(mean-Smean) is
   conservative and T D = I. No change to axial or transverse spacing. */
#ifndef J
#define J 2
#endif
#define K (N/J)

static inline float qdelta(float a,float b,float c,float d,float e,float g) {
    return (3.f*((a-c)+(g-c))-25.f*((b-c)+(e-c))+150.f*(d-c))*(1.f/256.f);
}
static void stencil_lift(float *restrict out,const float *restrict q,int w,int nx,int no) {
    int k=5*nx,l=5*no;
    for(int j=0;j<K;++j) {
        const float *b=q+k*j,*a=q+k*((j+K-1)%K),*c=q+k*((j+1)%K),*d=q+k*((j+2)%K);
        const float *l2=q+k*((j+K-2)%K),*r2=q+k*((j+3)%K);
        memcpy(out+l*J*j,b,w*5*sizeof(float));
        for(int y=1;y<J;++y) {
            float *p=out+l*(J*j+y);
            for(int r=0;r<5*w;++r) p[r]=b[r]+qdelta(l2[r],a[r],b[r],c[r],d[r],r2[r]);
        }
    }
}
static void stencil_test(float *restrict out,const float *restrict q,int w,int nx,int no) {
    int k=5*nx,l=5*no;
    for(int r=0;r<5*w;++r){
        float mean=0.f;
        for(int j=0;j<K;++j)for(int y=1;y<J;++y)mean+=q[(j*J+y)*k+r]-q[j*J*k+r];
        mean/=N;
        for(int j=0;j<K;++j) out[j*l+r]=q[J*j*k+r]+mean;
    }
}
/* Bound reconstructed tracer by nearest admissible values and return
   the mass defect to the available slack at each column. */
static void tracer_balance(float *p,int w,int n,int nx) {
  for(int x=0;x<w;++x) {
    float d=0.f,t=0.f,r=0.f;
    for(int j=0;j<n;++j){
      float *q=p+5*(j*nx+x);
      float y=fmaxf(0.f,fminf(q[0],q[4]));
      d+=q[4]-y;t+=y;r+=q[0]-y;
      q[4]=y;
    }
    if(d>0&&r>0){
      float a=fminf(1.f,d/r);
      for(int j=0;j<n;++j){
        float *q=p+5*(j*nx+x);
        q[4]+=a*(q[0]-q[4]);
      }
    } else if(d<0&&t>0){
      float a=fmaxf(0.f,1.f+d/t);
      for(int j=0;j<n;++j) p[5*(j*nx+x)+4]*=a;
    }
  }
}
static int odd_lift(Domain *b,const float *restrict q,float gamma,
                    float *restrict plus,RmiGasF *pgas,float *x,float *y) {
    const int w=b->w,n=5*w;
    for(int i=0;i<K;++i) {
        float *restrict p=plus+i*n;
        const float *a=q+((i+K-1)%K)*n,*m=q+i*n,*c=q+((i+1)%K)*n,*d=q+((i+2)%K)*n;
        const float *l2=q+n*((i+K-2)%K),*r2=q+n*((i+3)%K);
        for(int r=0;r<n;++r) p[r]=m[r]+qdelta(l2[r],a[r],m[r],c[r],d[r],r2[r]);
    }
    if(rmi_prepare_gas_f(gamma,plus,pgas,w*K,x,y))return 1;
    return 0;
}
static int stencil_sample(Domain *b,int stage,float gamma,float sy,
                     float *plus,RmiGasF *pgas,float *flux) {
    const int w=b->w,n=5*w;
    const float *restrict q=stage?b->mid:b->q;
    /* At the first stage of the step, reuse the off-grid lift already
       evaluated for the exact CFL on the cardinal reconstruction. */
    if(stage) {
        if(odd_lift(b,q,gamma,plus,pgas,NULL,NULL)) return 1;
    } else { plus=b->q+n*K; pgas=b->gas+w*K; }
    size_t dummy=0;
    int k=0;
#if defined(__aarch64__)
    for(;k+3<w*K;k+=4) {
        RmiFlux4 f=rmi_face_f4(q+5*k,b->gas+k,plus+5*k,pgas+k,1,0,0,&dummy);
        rmi_store_f4(flux+5*k,f,0);
    }
#endif
    for(;k<w*K;++k) rmi_face_f(q+5*k,b->gas[k],plus+5*k,pgas[k],1,flux+5*k);
    for(int i=0;i<K;++i) {
        float *restrict f=b->rate+i*n;
        const float *a=flux+((i+1)%K)*n,*m=flux+i*n,*c=flux+((i+K-1)%K)*n,*d=flux+((i+K-2)%K)*n;
        const float *l2=flux+n*((i+2)%K),*r2=flux+n*((i+K-3)%K);
        for(int r=0;r<n;++r) f[r]+=sy*qdelta(l2[r],a[r],m[r],c[r],d[r],r2[r]);
    }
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
        stencil_lift(out+b->x*5,b->q,w,w,nx);
        tracer_balance(out+b->x*5,w,N,nx);
    } else if (b->h==1) {
        for(int y=0;y<N;++y)
            memcpy(out+5*(nx*y+b->x),b->q,5*w*sizeof(float));
    } else if (b->h==N) {
        for(int y=0;y<N;++y)
            memcpy(out+5*(nx*y+b->x),b->q+5*w*y,5*w*sizeof(float));
    } else {
        for(int y=0;y<N;++y) {
            float *p=out+5*(nx*y+b->x);
            const float *a=op->decode+y*b->h;
            for(int k=0;k<w*5;++k) {
                float z=0.f;
                for(int i=1;i<5;++i) z+=a[i]*(b->q[5*i*w+k]-b->q[k]);
                p[k]=b->q[k]+z;
            }
        }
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
    int mark[nx/4],high[nx/4],old[nx/4];
    double begin=wall_clock();
    const int dim=nx*5*N;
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
                    int y=h==K?J*i:i;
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
    int change=0;
    for(int k=0;k<nx/4;++k) {
        high[k]=1;
        for(int i=k-op->buffer;i<=k+op->buffer;++i)
            if(i>=0 && i<nx/4 && mark[i]) high[k]=5;
        for(int i=k-op->pad;i<=k+op->pad;++i)
            if(i>=0 && i<nx/4 && mark[i]>=2) high[k]=K;
        for(int i=k-op->hold;i<=k+op->hold;++i)
            if(i>=0 && i<nx/4 && mark[i]==3) high[k]=N;
        change|=high[k]!=old[k];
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
            } else if(h==K || m==K) {
                float temp[5*N*u];
                if(m==K) {
                    stencil_lift(temp,p,u,src->w,u);
                    tracer_balance(temp,u,N,u);
                    if(h==1) mean_col(o,temp,u,u);
                    else if(h==5) {
                        for(int y=0;y<5;++y)for(int k=0;k<u*5;++k) {
                            float v=0.f;
                            for(int j=1;j<N;++j) v+=op->test[y*N+j]*(temp[j*5*u+k]-temp[k]);
                            o[5*w*y+k]=temp[k]+v;
                        }
                    } else for(int y=0;y<N;++y)memcpy(o+5*w*y,temp+5*u*y,5*u*sizeof(float));
                } else if(m==N) stencil_test(o,p,u,src->w,w);
                else {
                    for(int y=0;y<K;++y)for(int k=0;k<u*5;++k){
                        float v=0;
                        for(int j=1;j<5;++j)v+=op->decode[J*y*5+j]*(p[j*5*src->w+k]-p[k]);
                        o[5*w*y+k]=p[k]+v;
                    }
                }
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
        } else if(h==5) restrict_tracer(b->q,w,op);
        else if(h==K) tracer_balance(b->q,w,K,w);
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
                      double dx,double dy,RmiGasF inlet,int stage,float grow,float *scratch,RmiGasF *temp) {
    float vx=fabsf(inlet.u)+inlet.a,vy=fabsf(inlet.v)+inlet.a;
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        float x=0,y=0;
        if(rmi_prepare_gas_f(gamma,stage?b->mid:b->q,b->gas,b->h*b->w,
                          stage?NULL:&x,stage?NULL:&y)) return NAN;
        vx=fmaxf(vx,x); vy=fmaxf(vy,y);
    }
    if(!stage) {
        double when=wall_clock();
        for(int j=0;j<nb;++j) {
            Domain *b=list+j;
            if(b->h==K){
                float x,y;
                if(odd_lift(b,b->q,gamma,b->q+5*K*b->w,b->gas+K*b->w,&x,&y))return NAN;
                if(op->check) {
                    float a,c;
                    stencil_lift(scratch,b->q,b->w,b->w,b->w);
                    if(rmi_prepare_gas_f(gamma,scratch,temp,N*b->w,&a,&c))return NAN;
                    rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmax(a-fmaxf(vx,x),c-fmaxf(vy,y)));
                }
                vx=fmaxf(vx,x); vy=fmaxf(vy,y);
            }
            if(b->h==5) for(int x=0;x<b->w;++x)
                if(wave_column(b->q+5*x,b->w,gamma,op,grow,&vx,&vy,rep)) return NAN;
        }
        rep->t_cfl+=wall_clock()-when;
    }
    return vx/dx+vy/dy;
}
static void edge_state(float *out,Domain *b,int side,int stage,const Rule *op) {
    float *q=(stage?b->mid:b->q)+5*(side?b->w-1:0);
    if(b->h==1) for(int i=0;i<N;++i) memcpy(out+i*5,q,5*sizeof(float));
    else if(b->h==K) { stencil_lift(out,q,1,b->w,1); tracer_balance(out,1,N,1); }
    else if(b->h<N) reconstruct_col(out,q,b->w,op);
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
        /* Low-rank seams use five-row collocation on the richer side.
           Integrate with its exact POD mean weights on the rank-one side.
           Physical rank-one boundaries have exactly constant traces. */
        if(op->mode==0 && (!left || left->h<K) && (!right || right->h<K)
           && ((left && right) || (left?left:right)->h==1)) {
            const int n=(left && right)?5:1;
            for(int i=0;i<n;++i) {
                int l=left?((left->h==1?0:i)*left->w+left->w-1):0;
                int r=right?((right->h==1?0:i)*right->w):0;
                const float *p=left?(stage?left->mid:left->q)+5*l:inflow;
                const RmiGasF a=left?left->gas[l]:inlet;
                if(right) rmi_face_f(p,a,(stage?right->mid:right->q)+5*r,right->gas[r],0,flux+5*i);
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
            else if(left->h==1) mean_col(left->right,flux,1,1);
            else project_col(left->right,flux,1,op);
        }
        if(right) {
            if(op->mode==1 || right->h==N) memcpy(right->left,flux,sizeof flux);
            else if(right->h==K) stencil_test(right->left,flux,1,1,1);
            else if(right->h==1) mean_col(right->left,flux,1,1);
            else project_col(right->left,flux,1,op);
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
    const int m=5,w=b->w,n=5*w;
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
            if(h==1) mean_col(b->rate,scratch+w*5*N,w,w);
            else if(h==K) stencil_test(b->rate,scratch+w*5*N,w,w,w);
            else compress(b->rate,scratch+w*5*N,w,w,op,0);
        } else {
            native_interior(p,b->gas,w,h,dx,dy,b->left,b->right,b->rate);
            if(h==K && stencil_sample(b,branch,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
            if(h==5 && sampled_y(b,branch,op,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
        }
        rep->middle+=(h==K)*w;
        rep->low+=(!b->rich)*w;
        rep->constant+=(h==1)*w;
        rep->visits+=w;
        const int shared=j?((!op->mode && h<K && list[j-1].h<K)?5:N):0;
        stat->hllc+=shared+(support==1?w-1:support*(2*w-1));
        stat->total+=N*(2*w-1)+(j?N:0);
    }
    stat->rhs_seconds+=wall_clock()-t;
    t=wall_clock();
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        const int w=b->w,n=5*w;
        float *out=branch?b->q:b->mid;
        if(b->rich) {
            if(decode(out,b->q,b->mid,b->rate,NULL,NULL,NULL,w,N,dt,gamma,map,branch+1,stat)) return 1;
        } else {
            /* Full rank cardinal coordinates need no null-space projection. */
            if(branch) {
                for(int l=0;l<b->h*n;++l) out[l]=b->q[l]+.5f*(b->mid[l]-b->q[l]+dt*b->rate[l]);
            } else {
                for(int l=0;l<b->h*n;++l) out[l]=b->q[l]+dt*b->rate[l];
            }
            if(b->h==5) restrict_tracer(out,w,op);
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
    if(op->m!=5 || nx%4 || nx<4 || op->m>M || op->m<4 ||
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
                if(b && op->mode!=2 && (it+1)%op->stride==0) {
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
        double t=wall_clock();
        float *p=output+dim*f;
        for(int j=0;j<nb;++j) to_dense(p,nx,list+j,op);
        double sum[5]={0};
        for(int k=0;k<dim;++k) sum[k%5]+=p[k];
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
