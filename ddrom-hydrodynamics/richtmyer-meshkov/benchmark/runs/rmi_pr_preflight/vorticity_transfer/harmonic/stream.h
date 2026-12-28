/* Single volume test on a moving four-plateau nonlinear trial. The integrals
   determine the wave positions. Every update represents a fresh HLLC action. */
typedef struct {
    float q[40];
    RmiGasF gas[8];
    int a,b,c,d,delta,w,shock;
    float displacement;
} Fan;
typedef struct {
    float Q[5];
    float amplitude;
    Fan lift;
} Coords;
static float constants[64];
void fan_setup(const float *p){memcpy(constants,p,sizeof(constants));}
static inline int cells(float q){return (int)(q*192.f+.5f);}
static inline int clamp_i(int n,int lo,int hi){return n<lo?lo:(n>hi?hi:n);}
static inline void lift_fan(Coords *z){
    Fan *out=&z->lift;
    const float *p=constants;
    const float rs=p[0],us=p[1],ps=p[2],pl=p[3],ul=p[4],rl=p[5],rh=p[6],sr=p[7];
    const float right=p[8],xi=p[9];
    const float heavy=z->Q[4],light=z->Q[0]-heavy;
    const float inc=light-rs*xi;
    const int post=inc>0;
    const float s=post?fmaxf(0,xi+inc*sr/(rs*us)):(light-xi)/(rs-1.f);
    const float xc=post?(light-(rs-rl)*s)/rl:xi;
    out->displacement=post?xc-xi:inc*ul/(rs*us);
    const float xr=post?(heavy+rh*xc-4.f*right)/(rh-right):xi;
    const int x=clamp_i(cells(xc),1,767);
    const int a=clamp_i(cells(s),0,x);
    const int r=clamp_i(cells(xr),x,768);
    out->a=a;out->b=x-a;out->c=r-x;out->d=768-r;
    float amp=z->amplitude;
    if(post){
        float k=fmaxf(0.f,fminf(25.999f,(xc-xi)*10.f));
        int i=(int)k;
        amp*=p[10+i]+(k-i)*(p[11+i]-p[10+i]);
    }
    amp*=BAND_FACTOR;
    int maxdelta=out->b;
    if(post && out->c<maxdelta)maxdelta=out->c;
    out->delta=clamp_i(cells(amp),0,maxdelta);
    int w=POST_WIDTH;
    if(!post)w=START_WIDTH;
    out->w=clamp_i(w,0,maxdelta-out->delta);
    int S=post?SHOCK_WIDTH:INITIAL_WIDTH;
    if(!out->c && post)S=0;
    if(post)out->shock=clamp_i(S,0,clamp_i(out->c-out->delta-out->w,0,out->d>0?out->d-1:0));
    else out->shock=clamp_i(S,0,clamp_i(out->b-out->delta-out->w,0,out->a));
    float *v=out->q;
    float leftfactor=(light*192)/(rs*a+(post?rl:1.f)*(x-a));
    float rightfactor=(heavy*192)/(rh*(r-x)+right*(768-r));
    float rho[4]={rs*leftfactor,(post?rl:1.f)*leftfactor,rh*rightfactor,right*rightfactor};
    float u[4]={us,post?ul:0.f,ul,0.f};
    float pressures[4]={ps,post?pl:1.f,pl,1.f};
    int length[4]={a,x-a,r-x,768-r};
    float momentum=0,energy=0;
    for(int i=0;i<4;++i){
        float *q=v+5*i;
        q[0]=rho[i];q[1]=rho[i]*u[i];q[2]=z->Q[2]*.25f;
        q[3]=2.5f*pressures[i]+.5f*q[1]*u[i];q[4]=i>=2?rho[i]:0;
        momentum+=length[i]*q[1];energy+=length[i]*q[3];
    }
    float mx=(192.f*z->Q[1]-momentum)*(1.f/768.f);
    float E=(192.f*z->Q[3]-energy)*(1.f/768.f);
    for(int i=0;i<4;++i){v[5*i+1]+=mx;v[5*i+3]+=E;}
}
static inline void row_fan(const Fan *b,float *q,int d){
    int h=b->shock,w=b->w;
    int post=b->c>0;
    int n[]={b->a-(post?0:h),post?0:h,post?0:h,b->b+d-w-(post?0:h),w,w,post?b->c-d-w-h:0,post?h:0,post?h:0,post?b->d-h:b->d-d-w};
    int idx[]={0,6,7,1,4,5,2,6,7,3};
    for(int i=0;i<10;++i)for(int j=0;j<n[i];++j,q+=5)memcpy(q,b->q+5*idx[i],5*sizeof(float));
}
#include "corridor.h"
static inline double fan_speed(Coords *z,float gamma,RmiGasF inlet,double dx,double dy,int check,Report *rep,
           float *full,RmiGasF *checkgas,int advance){
    lift_fan(z);
    Fan *f=&z->lift;
    const float extra=bound_increment(f);
    int idx[]={f->a,f->b,f->c,f->d};
    float vx=0,vy=0;
    int live=f->a?0:1;
    for(int i=0;i<4;i++)if(!idx[i])memcpy(f->q+5*i,f->q+5*live,5*sizeof(float));
    if(!advance && !check){
        /* The intermediate test sees the outer traces of the volume
           support. Positivity of the omitted shoulders follows by
           convexity. The next accepted dt uses the full support. */
        if(rmi_prepare_gas_f(gamma,f->q,f->gas,4,NULL,NULL))return NAN;
        if(extra>0.f && !positive_shear(f,extra))return NAN;
        return 1.;
    }
    for(int i=0;i<2;i++){
        const int l=i?(f->c?2:0):1,r=i?(f->c?3:1):(f->c?2:3);
        float *a=f->q+5*l,*b=f->q+5*r;
        int active=i?f->shock:f->w;
        for(int k=0;k<5;k++){
            float dv=BLEND*(b[k]-a[k]);
            f->q[5*(4+i*2)+k]=active?a[k]+dv:a[k];
            f->q[5*(5+i*2)+k]=active?b[k]-dv:b[k];
        }
    }
    if(rmi_prepare_gas_f(gamma,f->q,f->gas,8,&vx,&vy))return NAN;
    if(extra>0.f){
        if(!positive_shear(f,extra))return NAN;
        vx+=extra+2.e-5f;
        vy+=2.e-5f;
    }
    if(check){
        restore_fan(f,full,1);
        float x=0,y=0;
        if(rmi_prepare_gas_f(gamma,full,checkgas,768*N,&x,&y))return NAN;
        rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmax(x-vx,y-vy));
        rep->audit_states+=768*N;
        double mx=0.,en=0.;
        for(int k=0;k<768*N;k++){
            mx+=full[5*k+1];
            en+=full[5*k+3];
            rep->p_min=fmin(rep->p_min,checkgas[k].p);
        }
        rep->limited=fmax(rep->limited,fabs(mx*dx/N-z->Q[1])/4.);
        rep->limited=fmax(rep->limited,fabs(en*dx/N-z->Q[3])/4.);
        rep->cfl_full++;
        for(int i=0;i<8;++i){
            float rho=f->q[5*i],Y=f->q[5*i+4]/rho;
            rep->rho_min=fmin(rep->rho_min,rho);rep->p_min=fmin(rep->p_min,f->gas[i].p);
            rep->y_min=fmin(rep->y_min,Y);rep->y_max=fmax(rep->y_max,Y);
        }
    }
    if(check){
        int length[]={f->a,f->b,f->c,f->d};
        for(int j=0;j<5;++j){
            double total=0;
            for(int i=0;i<4;++i)total+=length[i]*(double)f->q[5*i+j];
            rep->limited=fmax(rep->limited,fabs(total*dx-z->Q[j])/4.);
        }
    }
    return fmaxf(vx,fabsf(inlet.u)+inlet.a)/dx+fmaxf(vy,fabsf(inlet.v)+inlet.a)/dy;
}
static inline float mode_initial(const float *q,double dx,const Domain *list,int nb){
    double sum=0;
    for(int y=0;y<N;++y){
        double a=0;
        for(int j=0;j<nb;++j)if(list[j].h!=1)
            for(int i=list[j].x;i<list[j].x+list[j].span;++i)a+=q[(y*768+i)*5+4]-q[5*i+4];
        sum+=cos(6.283185307179586*(y+.5)/N)*a;
    }
    return (float)(-2*dx*sum/(N*constants[8]));
}
static __attribute__((noinline)) double advance_fan(Coords *z,int branch,float dt,const float *inflow,RmiGasF inlet,float gamma,
            double dx,double dy,double *net,Report *rep,int check,int audit,
            float *full,float *rate,RmiGasF *checkgas){
    const Fan *f=&z[branch].lift;
    int leftidx=f->a?0:1,rightidx=f->d?3:2;
    float a[5],b[5];
    rmi_face_f(inflow,inlet,f->q+5*leftidx,f->gas[leftidx],0,a);
    rmi_physical_f(f->q+5*rightidx,f->gas[rightidx],0,b);
    for(int k=0;k<5;k++){
        net[k]=(double)(N*(float)dy)*a[k]-(double)(N*(float)dy)*b[k];
        float step=dt*(a[k]-b[k]);
        z[!branch].Q[k]=branch?z[0].Q[k]+.5f*(z[1].Q[k]-z[0].Q[k]+step):z[0].Q[k]+step;
    }
    if(check && audit){
        double native[5];
        rmi_rhs_f(full,checkgas,768,N,(float)dx,(float)dy,inflow,inlet,rate,native,0,0,NULL);
        double restricted[5]={0};
        for(int j=0;j<768*N*5;j++)restricted[j%5]+=rate[j];
        for(int j=0;j<5;j++){
            rep->trial_count=fmax(rep->trial_count,fabs(net[j]-native[j]));
            rep->split_cells=fmax(rep->split_cells,fabs(restricted[j]*dx*dy-net[j]));
        }
    }
    rep->low+=768;rep->mean+=768;rep->visits+=768;
    rep->stat.total+=N*(2*768-1);
    return fan_speed(z+!branch,gamma,inlet,dx,dy,check,rep,full,checkgas,branch);
}

_Static_assert(sizeof(Fan)<=768*5*sizeof(float),"compact support size");
_Static_assert(BAND%2==0,"two-row microtiles");
void materialize(float *out,const float *compact,int frames){
    const int dim=768*5*N;
    memcpy(out,compact,dim*sizeof(float));
    memcpy(out+dim,compact,dim*sizeof(float));
    for(int i=1;i<frames;i++){
        Fan frame;
        memcpy(&frame,compact+dim+(i-1)*768*5,sizeof(Fan));
        restore_fan(&frame,out+dim*2*i,0);
    }
}
