/* Periodic local cardinal trial subspace. D reproduces constants and
   the fine mean, S selects every Jth row, T=S+1*(mean-Smean) is
   conservative and T D = I. No change to axial or transverse spacing. */
#ifndef J
#define J 4
#endif
#define K (N/J)

static inline float hermite(float a,float b,float c,float d,float t){
    float L=-t*(1.f-t)*(2.f-t)*(1.f/6.f);
    float R=-(1.f+t)*t*(1.f-t)*(1.f/6.f);
    float C=.5f*(1.f+t)*t*(2.f-t);
    return (L*(a-b)+C*(c-b))+R*(d-b);
}
static void stencil_lift(float *restrict out,const float *restrict q,int w,int nx,int no) {
    int k=5*nx,l=5*no;
    for(int j=0;j<K;++j) {
        const float *b=q+k*j,*a=q+k*((j+K-1)%K),*c=q+k*((j+1)%K),*d=q+k*((j+2)%K);
        memcpy(out+l*J*j,b,w*5*sizeof(float));
        for(int y=1;y<J;++y) {
            float *p=out+l*(J*j+y);
            for(int r=0;r<5*w;++r) p[r]=b[r]+hermite(a[r],b[r],c[r],d[r],(float)y/J);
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
static int stencil_sample(Domain *b,int stage,float gamma,float sy,
                     float *plus,RmiGasF *pgas,float *flux) {
    const int w=b->w,n=5*w;
    const float *restrict q=stage?b->mid:b->q;
    for(int i=0;i<K;++i) {
        float *restrict p=plus+i*n;
        const float *a=q+((i+K-1)%K)*n,*m=q+i*n,*c=q+((i+1)%K)*n,*d=q+((i+2)%K)*n;
        for(int r=0;r<n;++r) p[r]=m[r]+hermite(a[r],m[r],c[r],d[r],1.f/J);
    }
    if(rmi_prepare_gas_f(gamma,plus,pgas,w*K,NULL,NULL))return 1;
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
        for(int r=0;r<n;++r) f[r]+=sy*hermite(a[r],m[r],c[r],d[r],1.f/J);
    }
    return 0;
}
