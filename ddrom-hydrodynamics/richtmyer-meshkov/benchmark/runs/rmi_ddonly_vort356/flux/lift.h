/* RMI shear closure on the kernel of the volume test. Every group
   endpoint survives intact. Pressure decreases by (gamma-1)*rho*du^2/2
   and the velocity increment is bounded by the measured acoustic slack. */
static void phase_init(float *phase) {
    for(int i=0;i<N;++i)phase[i]=AMP*cosf((i+.5f)*(6.283185307179586f/N));
}
static int pulse(float *dest,const float *initial,double time,const float *phase,int periods,Report *check){
    const int nx=768,n=(768+AX-1)/AX;
    const float tc=.75f/(1.35f*1.1832159566f);
    const float hit=fminf(1.f,fmaxf(0.f,.5f+((float)time-tc)/.11f));
    if(hit<=0)return 0;
    float center=0.f, vx=0.f,vy=0.f;
    float traces[2*n*5];RmiGasF gas[2*n];
    for(int j=0;j<n;j++){
        int h=width_x(nx,j)/2;
        for(int k=0;k<2;k++) {
            const float *p=initial+5*(j*AX+k*(2*h-1));
            center+=h*(1-p[4]/p[0]);
            memcpy(traces+5*(j+n*k),p,5*sizeof(float));
        }
    }
    if(rmi_prepare_gas_f(1.4f,traces,gas,2*n,&vx,&vy))return 1;
    const float width=WIDTH*sqrtf(.06f+fmaxf(0.f,(float)time-tc));
    float slope=(2.f/3.f)/width;
    const float extent=192.f*fminf(CAP,AMP+1.5f*width);
    int lo=fmaxf(1.f,center-extent),hi=fminf(nx-1,center+extent+1.f);
    for(int x=lo;x<hi;x++){
        const int j=x/AX,k=x-j*AX,h=width_x(nx,j)/2;
        if(k==0||k==2*h-1)continue;
        const float *p=traces+5*(j+n*(k>=h));
        RmiGasF g=gas[j+n*(k>=h)];
        if(g.a+fabsf(g.v)>=vy-.00008f)continue;
        float margin=vx-g.a-fabsf(g.u)-.00008f;
        if(margin<=0.f)continue;
        float r[N],offset=(center-(x+.5f))*(1.f/192.f);
        for(int y=0;y<N;y++){
            float z=fminf(1.f,fmaxf(-1.f,(offset+phase[y])*slope));
            r[y]=z*(.75f-.25f*z*z);
        }
        float sum[4]={0};
        for(int y=0;y<N;y+=4)for(int v=0;v<4;v++)sum[v]+=r[y+v];
        float mean=(sum[0]+sum[1]+sum[2]+sum[3])/N;
        float scale=p[0]*fminf(GAIN*hit,fminf(.35f*g.a,margin/(.500005f+fabsf(mean))));
        float ref[N*5];
        for(int y=0;y<N;y++){
            float dm=scale*(r[y]-mean);
            float mx=p[1]+dm,e=p[3]+g.u*dm;
            if(dest)for(int m=0;m<periods;m++){
                float *z=dest+5*(x+(y+m*N)*nx);
                z[1]=mx;z[3]=e;
            }
            if(check){float *z=ref+5*y;memcpy(z,p,5*sizeof(float));z[1]=mx;z[3]=e;}
        }
        if(check){
            RmiGasF zg[N];float a,b;
            if(rmi_prepare_gas_f(1.4f,ref,zg,N,&a,&b))return 2;
            check->cfl_maxerr=fmax(check->cfl_maxerr,fmax(a-vx,b-vy));
            double mx=0,e=0;
            for(int y=0;y<N;++y){check->p_min=fmin(check->p_min,zg[y].p);mx+=ref[5*y+1];e+=ref[5*y+3];}
            check->lift_count+=N;
            check->mean_defect=fmax(check->mean_defect,fmax(fabs(mx/N-p[1]),fabs(e/N-p[3])));
        }
    }
    return 0;
}
int lift_impulse(float *dest,const double *times,int frames) {
    float phase[N];phase_init(phase);
    for(int f=1;f<frames;f++){
        float *q=dest+5*2*N*768*f;
        if(pulse(q,q,times[f],phase,2,NULL))return 1;
    }
    return 0;
}
