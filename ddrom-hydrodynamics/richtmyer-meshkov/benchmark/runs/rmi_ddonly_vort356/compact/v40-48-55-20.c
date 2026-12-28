#define WW 48
#define LOCAL 0.2f
#define FORCE 0.8406016564f
#define DRIFT 0.9317298869f
#define SIG 0.02882882423f
#define DISP 0.01645651449f
#define H 2
#define MIX 0.100f
#define G 4
#define AX 40
#define L 3
#define AMPLITUDE .55f
/* Transverse POD with sampled HLLC. All high-rank test maps, HLLC evaluations
   and stage updates use the frozen bulk solver. No changes to its kernels. */
#include "../../rmi_dg_eqp3/solver_bulk.c"
#define N 96
#define M 16

typedef struct {
    int m, stride, pad, mode, check;
    float cutoff, tracer, floor;
    const float *decode,*test,*D,*sensor;
    float velocity_weight,contact_floor,tail_floor;
    int tail_start,tail_pad,tracer_mode,condense_budget;
    int harmonic_everywhere, outer_width;
    float fine_floor;float xs,xi,amp,rhoR;float *modes;
} Rule;
typedef struct {
    int x,w,h,rich,span; int *map,*col;
    float *q,*mid,*rate;
    RmiGasF *gas;
    float left[5*N],right[5*N];
} Domain;
typedef struct {
    FastReceipt stat;
    double low, visits, cfl_full, cfl_maxerr, reassign, n_seams;
    double t_space,t_transfer,t_cfl,t_save,mean,rich,limited,active,sampled_seam;
    double audit_states,rho_min,p_min,y_min,y_max,split_cells,trial_count,budget_difference;
} Report;
#ifndef AX
#define AX 40
#define AMPLITUDE .55f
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



/* Orthogonal block means in x within the trigonometric band. */
/* The harmonic x trial splits mixed groups into independent half
   groups. This adds a mean-free Haar vector on each marked group.
   The cardinal half-group values are the sum/difference coordinates. */
static inline int width_g(const Domain *b,int i){return b->col[i+1]-b->col[i];}
static int group_index(Domain *b,const int *mark){
    int n=0;
    for(int x=0;x<b->span;){
        const int jump=mark[x/G];
        b->col[n]=x;
        for(int i=0;i<jump;++i)b->map[x+i]=n;
        ++n;
        x+=jump;
    }
    b->col[n]=b->span;
    return n;
}
static void project_groups(float *q,const Domain *b) {
    int w=b->span,n=b->w;
    for(int y=0;y<L;++y) for(int i=0;i<n;++i) {
        int width=width_g(b,i);
        const float *p=q+5*(y*w+b->col[i]);
        float *out=q+5*(y*n+i);
        for(int k=0;k<5;++k) {
            float z=0.f;
            for(int a=1;a<width;++a)z+=p[5*a+k]-p[k];
            out[k]=p[k]+z/width;
        }
    }
}
static void expand_group(float *out,const float *p,const Domain *b) {
    for(int i=0;i<b->w;++i){
        const float *state=p+5*i;
        float block[20];
        for(int k=0;k<4;++k)memcpy(block+5*k,state,5*sizeof(float));
        int j=b->col[i], end=b->col[i+1];
        for(;j+4<=end;j+=4)memcpy(out+5*j,block,sizeof block);
        if(j<end)memcpy(out+5*j,block,5*(end-j)*sizeof(float));
    }
}
static inline void reconstruct_col(float *out,const float *restrict q,int w,const Rule *op) {
    const int m=L;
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
    const int m=L;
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
   at L uniformly spaced trigonometric knots. A is square and invertible. */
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
            float row[5*w];float *p=row;
            const float *a=op->decode+y*b->h;
            for(int k=0;k<w*5;++k) {
                float z=0.f;
                for(int i=1;i<L;++i) z+=a[i]*(b->q[5*i*w+k]-b->q[k]);
                p[k]=b->q[k]+z;
            }
            expand_group(out+5*(nx*y+b->x),p,b);
        }
    }
}


/* Limit the mean-free tracer residual using the maximum pointwise
   Euclidean norm sqrt(L-1) of the normalized harmonic rows. */
static float rank_five_amplitude(const float *a){
    const float r=a[1]+a[4],s=a[2]+a[3],u=a[1]-a[4],v=a[2]-a[3];
    const float c1=a[0]+.309016994f*r-.809016994f*s;
    const float c2=a[0]+.309016994f*s-.809016994f*r;
    const float s1=.951056516f*u+.587785252f*v;
    const float s2=.587785252f*u-.951056516f*v;
    return .400002f*(sqrtf(c1*c1+s1*s1)+sqrtf(c2*c2+s2*s2));
}
static int tracer_trial(float *q,int w,const Rule *op,Report *log) {
    for(int x=0;x<w;++x){
        float r=0,t=0,c=0;
        for(int y=0;y<L;++y){
            const float *p=q+5*(x+y*w);
            r+=p[0]; t+=p[4]; c+=p[0]-p[4];
        }
        if(!(r>0))return 1;
        float f=t<c?t/r:1.f-c/r;
        if(!(f>=-1.e-6f && f<=1.000001f))return 1;
        float alpha=0.f,noise=fminf(f,1.f-f);
        if(noise>2.e-6f && op->tracer_mode!=2){
            float sd=0.f,sr=0.f;
            for(int y=0;y<L;++y) {
                const float *p=q+5*(x+y*w);
                float d=p[4]-f*p[0],delta=p[0]-r/L;
                sd+=d*d;sr+=delta*delta;
            }
            float bound=sqrtf(((L-1.f)/L)*sd);
            float rho_width=sqrtf(((L-1.f)/L)*sr);
            float room=.99995f*noise*fmaxf(0.f,r/L-rho_width);
            if(room<bound && op->tracer_mode==1 && L==5){
                float d[5],density[5];
                for(int j=0;j<5;++j){
                    const float *p=q+5*(x+j*w);
                    d[j]=p[4]-f*p[0];density[j]=p[0]-r/L;
                }
                bound=fminf(bound,rank_five_amplitude(d)+2.e-7f*r);
                rho_width=fminf(rho_width,rank_five_amplitude(density)+2.e-7f*r);
                room=.99995f*noise*fmaxf(0.f,r/L-rho_width);
            }
            if(room>=bound)continue;
            alpha=room/bound;
            ++log->limited;
        }
        for(int y=0;y<L;++y){
            float *p=q+5*(x+y*w);
            float base=p[0]*f;
            p[4]=base+alpha*(p[4]-base);
        }
    }
    return 0;
}
static void compress(float *restrict out,const float *restrict q,int w,int nx,const Rule *op,int dense) {
    const int m=L;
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
                     float *scratch,const Rule *op,const TileMap *map,Report *log,int *index,int *col) {
    Rule initial=*op;
    if(log->stat.steps<1){
        initial.cutoff=0.580000000f;
        op=&initial;
    }else if(log->stat.steps>=op->tail_start){
        initial.floor=op->tail_floor;
        initial.pad=op->tail_pad;
        op=&initial;
    }
    int mark[nx/4],high[nx/4],old[nx/4];
    int widths[nx/4],old_widths[nx/4],protect[nx/4];
    double begin=wall_clock();
    const int dim=nx*5*N;
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        int h=b->h,w=b->w;
        for(int x=0;x<b->span;x+=4) {
            const int k=(b->x+x)/4;
            old[k]=h;
            old_widths[k]=h==L?width_g(b,b->map[x]):0;
            widths[k]=G;protect[k]=0;
            mark[k]=op->floor<0.f || op->harmonic_everywhere?L:1;
            if(h==1) continue;
            for(int r=0;r<4;r+=(h==L && old_widths[k]>=G?G:h==L?H:1)) {
                const float *p=b->q+5*(h==L?b->map[x+r]:x+r);
                float a[4]={0}, d[4]={0};
                float qsum=0.f, ls=0.f;
                for(int i=0;i<h;++i) {
                    const float *q=p+5*w*i;
                    const float v=h==N?op->sensor[i]:op->sensor[2*N+i], t=h==N?op->sensor[N+i]:op->sensor[2*N+L+i];
                    for(int c=0;c<4;++c) {
                        a[c]+=v*(q[c]-p[c]);
                        d[c]+=t*(q[c]-p[c]);
                    }
                    qsum+=q[4]; ls+=q[0]-q[4];
                }
                if(h==L && qsum>.02f*(qsum+ls) && ls>.02f*(qsum+ls)){
                    int l=b->map[x?x-1:0],s=b->map[x+4<b->span?x+4:x+3];
                    float v_jump=0;
                    for(int t=0;t<L;++t){
                        const float *a=b->q+5*(l+w*t),*c=b->q+5*(s+w*t);
                        v_jump=fmaxf(v_jump,fabsf(a[2]/a[0]-c[2]/c[0]));
                    }
                    if(v_jump>MIX*.1f)widths[k]=H;
                }
                float m=0.f;
                for(int c=0;c<4;++c) m=fmaxf(m,a[c]*a[c]+d[c]*d[c]);
                const float eps=op->cutoff*h/N;
                float small=op->floor*h/N, signal=m;
                if(op->velocity_weight>0.f){
                    /* Project momentum fluctuations perpendicular to the
                       local density mode. This weights velocity shear in
                       the rank selector, including at nonconstant density. */
                    const float density=(qsum+ls)/h;
                    float speed=0.f;
                    for(int c=1;c<=2;++c){
                        float u=p[c]/p[0];
                        float x=(a[c]-u*a[0])/density, y=(d[c]-u*d[0])/density;
                        speed=fmaxf(speed,x*x+y*y);
                    }
                    signal=(1.f-op->velocity_weight)*m+op->velocity_weight*speed;
                    if(fminf(qsum,ls)>.05f*(qsum+ls))small*=op->contact_floor;
                }
                if(signal>small*small)mark[k]=L;
                const float fine=op->fine_floor*h/N;
                if(signal>fine*fine)protect[k]=1;
                if(m>eps*eps || (qsum>op->tracer*h && ls>op->tracer*h)) {mark[k]=N;break;}
            }
        }
    }
    int change=0;
    for(int k=0;k<nx/4;++k) {
        high[k]=mark[k];
        for(int i=k-op->pad;i<=k+op->pad;++i)
            if(i>=0 && i<nx/4 && mark[i]>=L && high[k]<L) high[k]=L;
        if(high[k]!=L)widths[k]=0;
    }
    /* Preserve a weak harmonic space on broad supports and separate the
       active coefficients where the represented physical shear is large. */
    for(int w=2*G;w<=op->outer_width;w*=2){
        const int groups=w/G;
        for(int k=0;k+groups<=nx/G;k+=groups){
            int merge=1;
            for(int i=k;i<k+groups;++i)
                if(widths[i]!=w/2 || protect[i]){merge=0;break;}
            if(merge)for(int i=k;i<k+groups;++i)widths[i]=w;
        }
    }
    for(int k=0;k<nx/G;++k)change|=high[k]!=old[k] || widths[k]!=old_widths[k];
    if(!change) {log->t_transfer+=wall_clock()-begin;return nb;}
    /* Retain the old coordinates in compact form, transferring means and
       selected rows directly without reprojecting unchanged coordinates. */
    for(int j=0;j<nb;++j) {
        Domain *b=list+j;
        if(b->h==1){
            edges_x(b->q,b->w);
            decode_x(scratch+5*b->x,b->q,b->w);
        } else if(b->h==L) {
            for(int y=0;y<L;++y)expand_group(scratch+5*(nx*y+b->x),b->q+5*y*b->w,b);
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
        *b=(Domain){.x=x,.w=w,.span=w,.h=h,.rich=h==N,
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
            }else if(h==L){
                for(int y=0;y<L;++y)
                    for(int k=0;k<(e-i)*5;++k){
                        float z=0.f;
                        for(int r=1;r<N;++r)z+=op->test[y*N+r]*(src[k+5*r*nx]-src[k]);
                        dst[k+y*w*5]=src[k]+z;
                    }
            }else{
                for(int y=0;y<N;++y)
                    for(int k=0;k<(e-i)*5;++k){
                        float z=0;
                        for(int h=1;h<L;++h)z+=op->decode[L*y+h]*(src[k+h*5*nx]-src[k]);
                        dst[k+y*w*5]=src[k]+z;
                    }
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
        if(h==L){
            b->col=col+2*x;b->map=index+x;
            b->w=group_index(b,widths+x/G);
            project_groups(b->q,b);
            if(tracer_trial(b->q,b->w,op,log))return -1;
        }
    }
    log->t_transfer+=wall_clock()-begin;
    return nb;
}
/* Bound the decoded extrema with the actual decoder matrix 1-norm.
   If inconclusive, compute the exact native 96-row gas speeds. */
/* Wave action on a decoded transverse polynomial. The coefficient
   matrix is packed with the four adjacent output rows as lanes.
   The native gas expression and operations are preserved. */
#if defined(__aarch64__)
static inline int wave_decoded(const float *q,int w,float gamma,const Rule *op,float *vx,float *vy){
    RmiF4 sx=vdupq_n_f32(0),sy=sx;
    const RmiF4 zero=sx,inf=vdupq_n_f32(INFINITY);
    uint32x4_t good=vceqq_f32(zero,zero);
    float dc[L][4];
    for(int k=0;k<4;++k)for(int i=1;i<L;++i)dc[i][k]=q[i*5*w+k]-q[k];
    for(int r=0;r<N;r+=4){
        RmiF4 moment[4]={zero,zero,zero,zero};
        for(int i=1;i<L;++i){
            const RmiF4 a=vld1q_f32(op->decode+N*L+i*N+r);
            for(int k=0;k<4;++k)moment[k]=vfmaq_n_f32(moment[k],a,dc[i][k]);
        }
        for(int k=0;k<4;++k)moment[k]=vaddq_f32(moment[k],vdupq_n_f32(q[k]));
        RmiF4 rho=moment[0],inv=rmi_reciprocal_f4(rho),mx=moment[1],my=moment[2];
        RmiF4 u=vmulq_f32(mx,inv),v=vmulq_f32(my,inv);
        RmiF4 kinetic=vfmaq_f32(vmulq_f32(my,v),mx,u);
        RmiF4 p=vmulq_n_f32(vfmsq_f32(moment[3],kinetic,vdupq_n_f32(.5f)),gamma-1.f);
        RmiF4 a=vsqrtq_f32(vmulq_f32(vmulq_n_f32(p,gamma),inv));
        good=vandq_u32(good,vandq_u32(vcgtq_f32(rho,zero),vcgtq_f32(p,zero)));
        good=vandq_u32(good,vandq_u32(vcltq_f32(rho,inf),vcltq_f32(a,inf)));
        sx=vmaxq_f32(sx,vaddq_f32(vabsq_f32(u),a));
        sy=vmaxq_f32(sy,vaddq_f32(vabsq_f32(v),a));
    }
    *vx=fmaxf(*vx,vmaxvq_f32(sx));
    *vy=fmaxf(*vy,vmaxvq_f32(sy));
    return !rmi_all_f4(good);
}
#endif

#if defined(__aarch64__) && L==5
/* Directional acoustic margins are trigonometric polynomials of degree 2.
   Use the row norm followed by the exact sum of modal amplitudes as
   sufficient lower bounds. Each lane is one signed velocity component. */
static inline int wave_bound5(const float *q,const RmiGasF *g,int w,float gamma,
                          float bx,float by,float grow){
    const RmiF4 neg=(RmiF4){-1,1,-1,1},b=(RmiF4){bx,bx,by,by};
    float beta=.5f*gamma*(gamma-1.f)/g->a;
    float alpha=.5f*(g->a+beta*(g->u*g->u+g->v*g->v));
    RmiF4 f[5];
    float rl=q[0],rh=q[0];
    for(int i=0;i<5;++i){
        const float *r=q+5*w*i;
        const RmiF4 mom=(RmiF4){r[1],r[1],r[2],r[2]};
        float ac=alpha*r[0]+beta*(r[3]-g->u*r[1]-g->v*r[2]);
        f[i]=vfmaq_f32(vfmaq_n_f32(vdupq_n_f32(-ac),b,r[0]),mom,neg);
        rl=fminf(rl,r[0]);rh=fmaxf(rh,r[0]);
    }
    if(rl-grow*(rh-rl)<.01f)return 1;
    RmiF4 a=vaddq_f32(f[1],f[4]),d=vsubq_f32(f[1],f[4]);
    RmiF4 c=vaddq_f32(f[2],f[3]),e=vsubq_f32(f[2],f[3]);
    RmiF4 avg=vaddq_f32(f[0],vaddq_f32(a,c));
    RmiF4 co1=vfmaq_n_f32(vfmaq_n_f32(f[0],a,.309016994f),c,-.809016994f);
    RmiF4 co2=vfmaq_n_f32(vfmaq_n_f32(f[0],c,.309016994f),a,-.809016994f);
    RmiF4 si1=vfmaq_n_f32(vmulq_n_f32(d,.951056516f),e,.587785252f);
    RmiF4 si2=vfmaq_n_f32(vmulq_n_f32(d,.587785252f),e,-.951056516f);
    RmiF4 norm1=vsqrtq_f32(vfmaq_f32(vmulq_f32(co1,co1),si1,si1));
    RmiF4 norm2=vsqrtq_f32(vfmaq_f32(vmulq_f32(co2,co2),si2,si2));
    RmiF4 low=vfmsq_n_f32(avg,vaddq_f32(norm1,norm2),2.f);
    return !(vminvq_f32(low)>.00008f);
}
#endif

#if defined(__aarch64__) && L==3
/* Lower bound each signed acoustic margin on a one-pair harmonic
   trial, using its exact mean and amplitude in real arithmetic. */
static inline int wave_bound3(const float *q,const RmiGasF *g,int w,float gamma,
                              float bx,float by,float grow){
    const float *s=q+5*w,*t=s+5*w;
    int constant=1;
    for(int k=0;k<4;++k) constant&=q[k]==s[k] && q[k]==t[k];
    if(constant)return 0;

    const float rlo=fminf(q[0],fminf(s[0],t[0]));
    const float rhi=fmaxf(q[0],fmaxf(s[0],t[0]));
    if(rlo-grow*(rhi-rlo)<.01f)return 1;

    const RmiF4 sign=(RmiF4){-1,1,-1,1}, bound=(RmiF4){bx,bx,by,by};
    const float beta=.5f*gamma*(gamma-1.f)/g->a;
    const float alpha=.5f*(g->a+beta*(g->u*g->u+g->v*g->v));
    RmiF4 margin[3];
    for(int k=0;k<3;++k){
        const float *p=q+5*w*k;
        const RmiF4 momentum=(RmiF4){p[1],p[1],p[2],p[2]};
        const float acoustic=alpha*p[0]+beta*(p[3]-g->u*p[1]-g->v*p[2]);
        margin[k]=vfmaq_f32(vfmaq_n_f32(vdupq_n_f32(-acoustic),bound,p[0]),momentum,sign);
    }
    const RmiF4 sum=vaddq_f32(margin[1],margin[2]);
    const RmiF4 cosine=vfmaq_n_f32(vnegq_f32(sum),margin[0],2.f);
    const RmiF4 sine=vmulq_n_f32(vsubq_f32(margin[1],margin[2]),1.732050808f);
    const RmiF4 amplitude=vsqrtq_f32(vfmaq_f32(vmulq_f32(cosine,cosine),sine,sine));
    const RmiF4 lower=vsubq_f32(vaddq_f32(margin[0],sum),amplitude);
    return !(vminvq_f32(lower)>.0003f);
}
#endif

static inline int wave_column(const float *q,const RmiGasF *gas,int w,float gamma,const Rule *op,
                               float grow,float *vx,float *vy,Report *rep) {
#if defined(__aarch64__) && L==5
    int check=wave_bound5(q,gas,w,gamma,*vx,*vy,grow);
#elif defined(__aarch64__) && L==3
    int check=wave_bound3(q,gas,w,gamma,*vx,*vy,grow);
#else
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
    if(check) {
        /* A concave homogeneous acoustic momentum function is below
           each tangent hyperplane. Test all four signed wave margins
           on the retained coordinates, using the same decoder norm. */
        RmiGasF p;
        if(rmi_gas_f(gamma,q,&p))return 1;
        float beta=.5f*gamma*(gamma-1.f)/p.a;
        float alpha=.5f*(p.a+beta*(p.u*p.u+p.v*p.v));
        float high[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY},low[4]={INFINITY,INFINITY,INFINITY,INFINITY};
        for(int y=0;y<L;++y){
            const float *s=q+y*w*5;
            float ac=alpha*s[0]+beta*(s[3]-p.u*s[1]-p.v*s[2]);
            float a=*vx*s[0]-ac,b=*vy*s[0]-ac;
            float bound[4]={a-s[1],a+s[1],b-s[2],b+s[2]};
            for(int k=0;k<4;++k){
                low[k]=fminf(low[k],bound[k]);
                high[k]=fmaxf(high[k],bound[k]);
            }
        }
        check=!(lo[0]>.01f);
        for(int k=0;k<4;++k)check|=low[k]<grow*(high[k]-low[k])+.0001f;
    }
#endif
    #if defined(__aarch64__)
    if(check) {
        ++rep->cfl_full;
        if(wave_decoded(q,w,gamma,op,vx,vy))return 1;
        check=0;
    }
#endif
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
            if(b->h==L) for(int x=0;x<b->w;++x)
                if(wave_column(b->q+5*x,b->gas+x,b->w,gamma,op,grow,&vx,&vy,rep)) return NAN;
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
                if(b->h==L) {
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
                rep->audit_states+=N*(b->h==L?width_g(b,i):1);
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
                if(!left || !right)for(int k=0;k<5;++k)net[k]+=(left?-1.:1.)*((double)N/h)*dy*f[k];
            }
            for(int side=0;side<2;++side) {
                Domain *b=side?right:left;
                if(!b)continue;
                float *dest=side?b->left:b->right;
                if(b->h==h)memcpy(dest,flux,5*h*sizeof(float));
                else for(int k=0;k<5;++k) {
                    float d=0;
                    for(int u=1;u<L;++u)d+=flux[k+5*u]-flux[k];
                    dest[k]=flux[k]+d/L;
                }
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
    const int m=L,w=b->w,n=5*w;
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
            int span=b->span;to_dense(scratch,span,&low,op);
            if(rmi_prepare_gas_f(gamma,scratch,gp,span*N,NULL,NULL))return 1;
            native_interior(scratch,gp,span,N,dx,dy,b->left,b->right,scratch+span*5*N);
            if(h==L) {compress(b->rate,scratch+span*5*N,span,span,op,0);project_groups(b->rate,b);}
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
            native_interior(p,b->gas,w,h,h==L?G*dx:dx,dy,b->left,b->right,b->rate);
            if(h==L) {
                for(int i=0;i<w;++i)if(width_g(b,i)!=G){
                    const float scale=(float)G/width_g(b,i);
                    for(int y=0;y<L;y++)for(int k=0;k<5;k++)
                        b->rate[5*(y*w+i)+k]*=scale;
                }
            }
            if(h==L && sampled_y(b,branch,op,gamma,1.f/dy,scratch,gp,scratch+n*h)) return 1;
        }
        if(h==L){
            for(int i=0;i<w;++i)if(width_g(b,i)==H)rep->split_cells+=H;
            rep->trial_count+=b->w;
        }
        rep->mean+=(h==1)*b->span;
        rep->rich+=(h==N)*b->span;
        rep->low+=(!b->rich)*b->span;
        rep->visits+=b->span;
        stat->hllc+=support*((h==1 && op->mode==0?count_x(w):2*(op->mode==1?b->span:w))-1)+(j?N:0);
        stat->total+=N*(2*b->span-1)+(j?N:0);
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
            if(b->h==L && tracer_trial(out,w,op,rep)) return 1;
        }
    }
    stat->decode_seconds+=wall_clock()-t;
    return 0;
}


/* A translated Gaussian first-odd curl mode. Profile parameters fitted on
 * the independent train parents, with translation by the incident flux and
 * local velocity. The first component is swept shock displacement, the
 * second integrated circulation, the third axial center, the fourth variance. */
enum { NG=(768+AX-1)/AX };
typedef struct {float a,g,x,v;} Sheet;
typedef struct {Sheet z,mid;float s,uc,flux,force,amp;} Transport;
static inline float drshock(float p,float p0,float r){
    return (p-p0)*sqrtf(2.f/(r*(2.4f*p+.4f*p0)));
}
static Transport start_transport(const float *inflow,RmiGasF inlet,const Rule *op) {
    float lo=inlet.p,hi=3*lo;
    for(int i=0;i<22;++i) {
        float mid=.5f*(lo+hi);
        if(drshock(mid,1.f,op->rhoR)+drshock(mid,inlet.p,inflow[0])<inlet.u)lo=mid;
        else hi=mid;
    }
    float uc=drshock(lo,1.f,op->rhoR),at=(op->rhoR-1.f)/(op->rhoR+1.f);
    Transport tr={.s=inflow[1]/(inflow[0]-1.f),.uc=uc,.flux=inflow[1],
       .amp=op->amp,.force=FORCE*25.1327412287f*at*op->amp*uc};
    tr.z=(Sheet){op->xs-op->xi,0.f,op->xi,SIG*SIG};return tr;
}
static __attribute__((always_inline)) inline void advance_sheet(Transport *tr,int branch,
             float dt,float flux,const float *q){
    Sheet z=branch?tr->mid:tr->z;
    float s=tr->s*flux/tr->flux;
    float u=tr->uc;
    const int col=(int)(z.x*192.f/AX);
    if(z.a>0 && col>=0 && col<NG) {
        const float *v=q+5*col;
        u+=LOCAL*(v[1]/v[0]-u);
    }
    float w=z.a/tr->amp;
    float deposit=.75f*fmaxf(0,1-w*w)*s/tr->amp;
    float vc=z.a>0?u:0;
    Sheet rate={s,tr->force*deposit,DRIFT*vc,DISP*vc};
    Sheet *out=branch?&tr->z:&tr->mid;
#define RKFIELD(q) out->q=branch?tr->z.q+.5f*(z.q-tr->z.q+dt*rate.q):z.q+dt*rate.q;
    RKFIELD(a) RKFIELD(g) RKFIELD(x) RKFIELD(v)
#undef RKFIELD
}
static const float phase[48]={0.9994645875f,0.9951847267f,0.9866433321f,0.9738769793f,0.9569403357f,0.9359059268f,0.9108638249f,0.8819212643f,0.8492021815f,0.8128466846f,0.7730104534f,0.7298640727f,0.683592302f,0.6343932842f,0.5824776969f,0.5280678507f,0.4713967368f,0.4127070298f,0.3522500479f,0.2902846773f,0.227076263f,0.1628954734f,0.09801714033f,0.03271908282f,-0.03271908282f,-0.09801714033f,-0.1628954734f,-0.227076263f,-0.2902846773f,-0.3522500479f,-0.4127070298f,-0.4713967368f,-0.5280678507f,-0.5824776969f,-0.6343932842f,-0.683592302f,-0.7298640727f,-0.7730104534f,-0.8128466846f,-0.8492021815f,-0.8819212643f,-0.9108638249f,-0.9359059268f,-0.9569403357f,-0.9738769793f,-0.9866433321f,-0.9951847267f,-0.9994645875f};
static inline int lower_x(Sheet z){return (int)(z.x*192.f)-WW/2;}
/* Lift each perturbation only at interior cells. The energy update u dm
   reduces pressure by (gamma-1) dm^2 / (2 rho). The maximum x-speed is
   bounded by |u| + a + |dm|/rho and the maximum y-speed by |v| + a. */
static void coefficients(const float *row,Sheet z,float vx,float vy,
         float *mx,float *en,int *limited){
    const float inv=.5f/z.v;
    float scale=(.39894228040143f/(192.f*.06540312923f))*z.g/sqrtf(z.v);
    int begin=lower_x(z),prev=-1;
    float room=0.f;
    for(int i=0;i<WW;++i){
        int x=begin+i,j=x/AX;
        const float *p=row+5*x;
        const int width=width_x(768,j),r=x-AX*j;
        int id=2*j+(r>=width/2);
        if(id!=prev){
            RmiGasF g;
            rmi_gas_f(1.4f,p,&g);
            float cap=fminf(.5f*g.a,vx-(fabsf(g.u)+g.a)-.00001f);
            room=vy>fabsf(g.v)+g.a+.00001f?fmaxf(0,cap):0;
            prev=id;
        }
        float d=(x+.5f)/192.f-z.x;
        float mode=scale*expf(-inv*d*d);
        if(r==0 || r==width-1)mode=0;
        if(mode>room){mode=room;(*limited)++;}
        mx[i]=p[0]*mode;
        en[i]=p[1]*mode;
    }
}
static void exact_lift(float *row,const float *mx,const float *en,int y){
    float c=phase[y<48?y:95-y];
    for(int i=0;i<WW;++i){
        float *q=row+5*i;
        q[1]=fmaf(mx[i],c,q[1]);q[3]=fmaf(en[i],c,q[3]);
    }
}
static int exact_sheet(const float *state,Sheet z,float vx,float vy,Report *rep){
    if(z.g==0.f)return 0;
    float base[768*5],mx[WW],en[WW],decoded[WW*5];
    RmiGasF gas[WW];float ex=0,ey=0;
    int clipping=0;
    decode_x(base,state,768);
    coefficients(base,z,vx,vy,mx,en,&clipping);
    rep->limited+=clipping;
    rep->trial_count+=WW;
    for(int y=0;y<N;++y){
        float x=0,a=0;
        memcpy(decoded,base+5*lower_x(z),sizeof(decoded));
        exact_lift(decoded,mx,en,y);
        if(rmi_prepare_gas_f(1.4f,decoded,gas,WW,&x,&a))return 1;
        ex=fmaxf(ex,x);ey=fmaxf(ey,a);
        for(int i=0;i<WW;++i)rep->p_min=fmin(rep->p_min,gas[i].p);
    }
    rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmax(ex-vx,ey-vy));
    return 0;
}
/* Construct each unique physical row once, then copy to its reflected
   and period-translated partners. All copies are dense and timed. */
void lift_sheet(float *state,const float *coefs,int frames){
    float tmp[WW*5];
    for(int f=1;f<frames;++f){
        const float *r=coefs+f*(1+2*WW);
        int offset=(int)r[0]; if(!offset)continue;
        float *dest=state+5*(f*192*768+offset);
        float base[WW*5];
        memcpy(base,dest,sizeof base);
        for(int y=0;y<48;++y){
            memcpy(tmp,base,sizeof tmp);
            exact_lift(tmp,r+1,r+1+WW,y);
            memcpy(dest+5*y*768,tmp,sizeof tmp);
            memcpy(dest+5*(95-y)*768,tmp,sizeof tmp);
            memcpy(dest+5*(96+y)*768,tmp,sizeof tmp);
            memcpy(dest+5*(191-y)*768,tmp,sizeof tmp);
        }
    }
}

/* A single persistent mean band spans the period. Condense its
   projected stage into one operation on the retained group coordinates.
   The native gas and HLLC kernels are unmodified. All repeated transverse
   fluxes and all axial interior fluxes within a test support cancel. */
static inline __attribute__((always_inline)) double compact_stage(
        Domain *b, int branch, float dt, const float *inflow, RmiGasF inlet,
        float gamma, double dx,double dy, double *net, Report *rep, Transport *tr, float *maxima) {
    enum { n=(768+AX-1)/AX };
    const float *state=branch?b->mid:b->q;
    float *out=branch?b->q:b->mid;
    float left[5], right[5], flux[(n+1)*5], rate[n*5];
    rmi_face_f(inflow,inlet,state+5*n,b->gas[0],0,left);
    rmi_physical_f(state+5*(3*n-1),b->gas[2*n-1],0,right);
    for(int k=0;k<5;++k)
        net[k]=(double)N*(float)dy*left[k]-(double)N*(float)dy*right[k];
    axial_rate(state,b->gas,768,(float)dx,left,right,rate,flux);
    advance_sheet(tr,branch,dt,left[0],state);
    if(branch) {
        for(int k=0;k<5*n;++k)out[k]=b->q[k]+.5f*(b->mid[k]-b->q[k]+dt*rate[k]);
    }else{
        for(int k=0;k<5*n;++k)out[k]=b->q[k]+dt*rate[k];
    }
    edges_x(out,768);
    float vx=0.f,vy=0.f;
    if(rmi_prepare_gas_f(gamma,out+5*n,b->gas,2*n,&vx,&vy))return NAN;
    maxima[0]=fmaxf(fabsf(inlet.u)+inlet.a,vx);
    maxima[1]=fmaxf(fabsf(inlet.v)+inlet.a,vy);
    rep->low+=768;rep->mean+=768;rep->visits+=768;
    rep->stat.hllc+=n-1;
    rep->stat.total+=N*(2*768-1);
    return fmaxf(fabsf(inlet.u)+inlet.a,vx)/dx + fmaxf(fabsf(inlet.v)+inlet.a,vy)/dy;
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
    if(op->m!=L || nx%4 || nx<4 || op->m>M || op->m<L ||
       map->compensate || op->stride<=0) return 9;
    float *store=malloc((op->mode==1?5:4)*dim*sizeof(float));
    RmiGasF *gas=malloc(2*nx*N*sizeof(*gas));
    Domain *list=calloc(nx/4,sizeof(Domain));
    int ret=0,index[nx],col[2*nx];
    if(!list || !gas || !store){ret=1;goto done;}
    float *scratch=store+3*dim;
    RmiGasF inlet;
    int nb=1,it=0;
    double time=0.,start[5]={0},net[5]={0};
    list[0]=(Domain){.x=0,.w=nx,.span=nx,.h=N,.rich=1,.q=store,.mid=store+dim,.rate=store+2*dim,.gas=gas};
    if(rmi_gas_f(gamma,inflow,&inlet) ||
       decode(store,initial,NULL,NULL,NULL,NULL,NULL,nx,N,0,gamma,map,0,s)) {ret=2;goto done;}
    for(int i=0;i<dim;++i) start[i%5]+=initial[i];
    Rule packed=*op;
    float full[2*N*L];
    memcpy(full,op->decode,N*L*sizeof(float));
    for(int i=0;i<L;++i)for(int j=0;j<N;++j)full[N*L+i*N+j]=op->decode[j*L+i];
    packed.decode=full;
    op=&packed;
    float grow=0.f;
    for(int y=0;y<N;++y) {
        float sum=0.f;
        for(int i=0;i<op->m;++i)sum+=fabsf(op->decode[y*op->m+i]);
        grow=fmaxf(grow,.5f*(sum-1.f)+1e-4f);
    }
    if(op->mode!=2) nb=partition(list,nb,nx,store,gas,scratch,op,map,rep,index,col);
    if(nb<=0){ret=3;goto done;}
    double wave=gas_all(list,nb,op,rep,gamma,dx,dy,inlet,0,grow);
    Transport transport=start_transport(inflow,inlet,op);
    float maxima[2]={0};
    /* The rank-one stage is persistent once the first transverse
       residual and remapping have been incorporated. */
    for(int f=0;f<frames;++f) {
        while(times[f]-time>1e-14) {
            if(it>=maxsteps || !(wave>0.) || !isfinite(wave)){ret=4;goto done;}
            double dt=fmin(cfl/wave,times[f]-time);
            double boundary[2][5];
            for(int b=0;b<2;++b) {
                if(op->mode==0 && nb==1 && nx==768 && list[0].h==1) {
                    double t=wall_clock();
                    wave=compact_stage(list,b,dt,inflow,inlet,gamma,dx,dy,boundary[b],rep,&transport,maxima);
                    rep->t_space+=wall_clock()-t;
                    if(op->check) {
                        /* Independent decoded gas maximum and stage bounds
                           on the two endpoint traces of each retained group. */
                        double exact=gas_all(list,nb,op,rep,gamma,dx,dy,inlet,!b,grow);
                        if(!isfinite(exact) || exact_sheet(b?list->q:list->mid,b?transport.z:transport.mid,maxima[0],maxima[1],rep)){ret=8;goto done;}
                        if(b)rep->cfl_maxerr=fmax(rep->cfl_maxerr,(exact-wave)*dx);
                    }
                    if(!isfinite(wave)){ret=8;goto done;}
                    continue;
                }
                if(nx==768 && op->mode==0)advance_sheet(&transport,b,dt,inflow[1],list->q);
                if(stage(list,nb,b,dt,map,op,inflow,inlet,gamma,dx,dy,scratch,gas+nx*N,boundary[b],rep)) {
                    ret=5+b;goto done;
                }
                if(b && op->mode!=2 && (nb!=1 || list[0].h!=1) && (it+1)%op->stride==0) {
                    nb=partition(list,nb,nx,store,gas,scratch,op,map,rep,index,col);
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
        const int sparse=(op->mode==0 && !op->check && op->floor>10.f && op->cutoff>10.f && op->tracer>10.f);
        float *p=output+((!sparse || !f)?dim*f:0);
        if(sparse && f) {
            if(nb!=1 || list[0].h!=1) {ret=11;goto done;}
            p=output+dim+2*nx*5*(f-1);
            decode_x(p,list[0].q,nx);
            memcpy(p+nx*5,p,nx*5*sizeof(float));
        } else for(int j=0;j<nb;++j) to_dense(p,nx,list+j,op);
        double sum[5]={0};
        /* Contract the volume test directly on the active trial support.
           Each rank-one fine column repeats its decoded state N times. */
        for(int j=0;j<nb;++j) {
            Domain *b=list+j;
            if(b->h==L && op->condense_budget){
                for(int y=0;y<L;++y)for(int i=0;i<b->w;++i)for(int k=0;k<5;++k)
                    sum[k]+=(double)(N*width_g(b,i))*b->q[5*(y*b->w+i)+k]/L;
                continue;
            }
            const int h=b->h==1?1:N;
            for(int y=0;y<h;++y){
                const float *v=p+5*(nx*y+b->x);
                if(b->h==L){
                    for(int i=0;i<b->w;++i)for(int k=0;k<5;++k)
                        sum[k]+=width_g(b,i)*(double)v[5*b->col[i]+k];
                }else for(int k=0;k<5*b->span;++k)sum[k%5]+=(N/h)*(double)v[k];
            }
        }
        if(f && nb==1 && list[0].h==1 && op->mode==0 && nx==768) {
            Sheet z=transport.z; int begin=lower_x(z);
            float *c=op->modes+f*(1+2*WW); c[0]=0.f;
            if(z.g>0){
                if(begin<=0 || begin+WW>=768){ret=14;goto done;}
                c[0]=begin; int clipping=0;
                coefficients(p,z,maxima[0],maxima[1],c+1,c+1+WW,&clipping);
                if(op->check)for(int y=0;y<N;++y)exact_lift(p+5*(nx*y+begin),c+1,c+1+WW,y);
            }
        }
        if(op->check && op->condense_budget){
            double dense[5]={0.};
            for(int k=0;k<dim;++k)dense[k%5]+=p[k];
            for(int k=0;k<5;++k)rep->budget_difference=fmax(rep->budget_difference,2*dx*dy*fabs(dense[k]-sum[k]));
            if(rep->budget_difference>1.e-6){ret=10;goto done;}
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
