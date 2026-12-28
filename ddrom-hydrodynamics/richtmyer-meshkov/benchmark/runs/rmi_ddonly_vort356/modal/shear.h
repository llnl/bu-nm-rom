/* Conservative impulse coordinate and moving shear reconstruction. */
enum { SW=72, EN=(768+AX-1)/AX };
typedef struct { int x; float mix; const float *lo,*hi; float dm[SW],de[SW]; } Shear;
static inline void advance_impulse(const float *table,float *history,
                                 const float *flux,int stage,float dt) {
    float rate=table[1]*(flux[0]+table[0]*flux[1]);
    if(stage)history[0]+=.5f*(history[1]-history[0]+dt*rate);
    else history[1]=history[0]+dt*rate;
}
/* Columns at group boundaries are unmodified. At an interior point d,
   the lift adds rho*d and rho*u*d to m_x and E. The change in pressure
   is -(gamma-1)*rho*d*d/2. Both increments vanish on the y test. */
static int prepare_shear(Shear *p, const float *table, float z, const float *states,
                         float vx, float vy) {
    float phase=(z-table[5])*table[6];
    int n=(int)table[7];
    if(phase<0 || phase>=(float)(n-1))return 0;
    int index=(int)phase;
    p->mix=phase-index;
    p->x=(int)((table[3]+z*table[4])*192+.5f)-SW/2;
    if(p->x<0||p->x+SW>768)return 0;
    const float *envelope=table+8+SW*index;
    p->lo=table+8+SW*n+N*SW*index; p->hi=p->lo+N*SW;
    int previous=-1;
    float ur=0, rho=0, cap=0;
    for(int j=0;j<SW;++j) {
        int x=p->x+j,group=x/AX,start=group*AX,w=width_x(768,group);
        int e=group+(x-start>=w/2)*EN;
        if(e!=previous) {
            RmiGasF g;
            const float *q=states+5*e;
            if(rmi_gas_f(1.4f,q,&g))return 0;
            rho=q[0];ur=q[1];
            cap=fmaxf(0.f,fminf(g.a*.95f,vx-(fabsf(g.u)+g.a)-1.e-4f));
            if(fabsf(g.v)+g.a+1.e-5f>=vy)cap=0.f;
            previous=e;
        }
        float limit=envelope[j]+p->mix*(envelope[j+SW]-envelope[j]);
        float a=limit>cap?cap/limit:1.f;
        if(x==start||x+1==start+w)a=0;
        p->dm[j]=rho*a;p->de[j]=ur*a;
    }
    return 1;
}
static void lift_shear(float *q, const Shear *p, int stride, int count){
    for(int y=0;y<N;++y) {
        float *out=q+5*(y*stride+p->x);
        const float *a=p->lo+SW*y,*b=p->hi+SW*y;
        for(int i=0;i<SW;++i){
            float du=a[i]+p->mix*(b[i]-a[i]);
            float m=out[5*i+1]+p->dm[i]*du;
            float e=out[5*i+3]+p->de[i]*du;
            out[5*i+1]=m;
            out[5*i+3]=e;
            if(count==2){
                out[5*(N*stride+i)+1]=m;
                out[5*(N*stride+i)+3]=e;
            }
        }
    }
}
void lift_outputs(float *output,const float *table,const float *samples,int frames){
    for(int f=1;f<frames;++f){
        const float *h=samples+f*(3+10*EN);
        Shear p;
        if(prepare_shear(&p,table,h[0],h+3,h[1],h[2]))
            lift_shear(output+5*768*2*N*f,&p,768,2);
    }
}
static int diagnose_shear(const float *q,const float *table,float z,float gamma,
                          float vx,float vy,int branch,Report *rep){
    Shear p;
    if(!prepare_shear(&p,table,z,q+5*EN,vx,vy))return 0;
    float buf[SW*N*5];
    RmiGasF g[SW*N];
    for(int y=0;y<N;++y)for(int j=0;j<SW;++j) {
        int x=p.x+j,i=x/AX;
        const float *t=q+5*((1+(x-i*AX>=width_x(768,i)/2))*EN+i);
        memcpy(buf+5*(SW*y+j),t,5*sizeof(float));
    }
    p.x=0;
    lift_shear(buf,&p,SW,1);
    float a,b;
    if(rmi_prepare_gas_f(gamma,buf,g,N*SW,&a,&b))return 1;
    for(int i=0;i<SW*N;++i)rep->p_min=fmin(rep->p_min,pressure32(buf+5*i,gamma));
    if(branch)rep->cfl_maxerr=fmax(rep->cfl_maxerr,fmaxf(a-vx,b-vy));
    return 0;
}
