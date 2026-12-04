// 256 or 512 x 128 density-current benchmark. Coordinates in the field arrays
// are (x,z), while patch entries use the same (x,z) ordering.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <vector>
#include <type_traits>
#include <cstring>
// Unaligned four-cell loads, including halo neighbors on the end lanes.
using F4 = float __attribute__((ext_vector_type(4)));
static inline F4 load4(const float* p){F4 x;std::memcpy(&x,p,sizeof(x));return x;}
static inline void store4(float* p,F4 x){std::memcpy(p,&x,sizeof(x));}
#include <cmath>
#include <algorithm>
#include <cstdint>
using Vec=std::vector<float>;
constexpr int Z=128,C=Z/8,S=Z+2;
constexpr float h=50.f,diff=75.f/h;
static void mm(int m,int n,int k,const float*a,const float*b,float*c,bool tr=false){
    cblas_sgemm(CblasRowMajor,CblasNoTrans,tr?CblasTrans:CblasNoTrans,m,n,k,1.f,a,k,b,tr?k:n,0.f,c,n);
}
static int offset(int p,int B){return (1+8*(p%B))*S+1+8*(p/B);}
template<bool fast>
static int solve_impl(const float* initial,const float* modes,const float* sine,
 int rank,int steps,float tol,float* frames,float* counts,
 const int* sites,const float* project,int ns,float threshold,int nz, uint8_t* mask,
 int X, int intervals){
 if((X!=256 && X!=512)||intervals<1||intervals>600)return -4;
 const int N=X*Z,B=X/8,P=B*C,L=(X+2)*S;
 if(ns<1||ns>64||nz<1||nz>Z||!std::isfinite(threshold))return -2;
 int loc[64];
 for(int i=0;i<ns;i++){
    if(sites[i]<0||sites[i]>=64)return -3;
    loc[i]=sites[i]/8*S+sites[i]%8;
 }
 if(rank<0||rank>64||steps<1||steps>100||!std::isfinite(tol))return -1;
 const int r=rank?rank:64;
 const float dt=5.f/steps;
 Vec kbuf(fast ? 8*2*P*r : 0);
 // Custom explicit RK tableau for the quadratic semi-discrete equations.
 // Each row forms the next state, starting with k1 at the step base.
 // The last row gives the weights of the final update. See verify_wall.py.

 constexpr float A[9][9]={
{4.97285105616e-02f},
{-2.75803499485e-01f,5.26290952913e-01f},
{5.16037068744e-02f,-9.79429408124e-02f,5.75487544212e-01f},
{-1.22125841635e-01f,2.69774090188e-01f,2.31761756628e-01f,3.16535456214e-01f},
{2.01166821330e-01f,1.22152819068e-01f,-1.99903837042e-01f,-6.20863848044e-02f,6.80878710763e-01f},
{2.10650479730e-01f,0,-1.24709075394e-01f,-1.61284686566e-02f,2.80072567526e-01f,9.58692893793e-02f},
{2.48755636509e-01f,0,0,-1.19446149692e-01f,2.61247706422e-01f,-4.09778132038e-02f,1.55945969793e-01f},
{2.30261770836e-01f,0,0,0,3.72594231246e-01f,1.60335932751e-01f,-2.08422960646e-01f,2.87473246230e-01f},
{-1.31273119043e-02f,1.76590503866e-01f,2.54603292090e-01f,3.22217915902e-03f,3.98590839963e-01f,-5.60101597484e-02f,-6.74492672859e-02f,1.06052924331e-01f,1.97526999530e-01f}};
 Vec q(2*L),psi(L),corn(L),inv(N),freq(N),rhs(2*N),local(2*N),a(2*P*r),base(a.size()),da(a.size()),acc(fast ? 0 : a.size());
 std::vector<int> ids,active(P);ids.reserve(P);
 // Eliminate x columns from right to left for each vertical sine mode.
 // The last diagonal includes reflection across the physical right wall.
 double pivot[Z]={};
 for(int x=X-1;x>=0;--x)for(int j=0;j<Z;++j){
   double s=sin(M_PI*(j+1)/(2*Z));
   pivot[j]=1./(2+4*s*s+(x==0)+(x==X-1)-pivot[j]);
   inv[x*Z+j]=pivot[j];
 }
 int width=0;
 auto add=[&](int p){
    if(!active[p]){active[p]=1;ids.push_back(p);width=std::max(width,(p%B+1)*8);}
 };
 // Initially nonzero patches, followed by a one-patch guard band.
 for(int p=0;p<P;p++)for(int f=0;f<2;f++)for(int j=0;j<64;j++){
    float v=initial[f*N+(8*(p/B)+j/8)*X+8*(p%B)+j%8];
    if(v!=0)add(p);
    local[f*N+64*p+8*(j%8)+j/8]=v;
 }
 if(tol<0)for(int p=0;p<P;p++)add(p);
 for(int f=0;f<2;f++){
    if(rank)mm(P,r,64,local.data()+f*N,modes+f*64*r,a.data()+f*P*r);
    else std::copy_n(local.data()+f*N,N,a.data()+f*N);
 }
 // Keep coefficients in stable activation order.
 base=a;std::fill(a.begin(),a.end(),0.f);
 for(int f=0;f<2;f++)for(int i=0;i<(int)ids.size();i++)
   std::copy_n(base.data()+(f*P+ids[i])*r,r,a.data()+(f*P+i)*r);
 auto decode=[&](){
   int m=ids.size();
   for(int f=0;f<2;f++){
     const float* u=a.data()+f*P*r;
     if(rank){mm(m,64,r,u,modes+f*64*r,local.data()+f*N,true);u=local.data()+f*N;}
     for(int i=0;i<m;i++){
       float* t=q.data()+f*L+offset(ids[i],B);
       for(int x=0;x<8;x++)for(int j=0;j<8;j++)t[x*S+j]=u[i*64+x*8+j];
     }
   }
 };
 for(int frame=0;frame<=intervals;frame++){
   decode();
   if constexpr(fast){
     // Block the output transpose to avoid strided writes across 128 rows.
     for(int j=0;j<Z;j+=8)for(int x=0;x<X;x++)for(int k=j;k<j+8;k++)
       frames[frame*N+k*X+x]=q[(x+1)*S+1+k];
   }else{
     for(int x=0;x<X;x++)for(int j=0;j<Z;j++)frames[frame*N+j*X+x]=q[(x+1)*S+1+j];
   }
   if(frame==intervals)break;
   int old=ids.size();
   if(tol>=0)for(int i=0;i<old;i++){
     int p=ids[i];float peak=0;
     for(int f=0;f<2;f++)for(int k=0;k<r && (!fast || peak<=tol);k++)peak=std::max(peak,std::abs(a[(f*P+i)*r+k])*(f?100.f:1.f));
     if(peak>tol){
       if(p%B)add(p-1);
       if(p%B<B-1)add(p+1);
       if(p>=B)add(p-B);
       if(p<P-B)add(p+B);
     }
   }
   int m=ids.size(),dense=m;
   // Reorder coefficient blocks only at output times. Use the full stencil
   // in strong patches and in patches adjoining strong interface values.
   if(rank && ns<64 && threshold>0){
     dense=0;
     for(int i=0;i<m;i++){
       float peak=0.f;
       for(int f=0;f<2 && (!fast || peak<=threshold);f++){
         const float* u=q.data()+f*L+offset(ids[i],B);
         if(fast && std::abs(u[3*S+3])*(f?100.f:1.f)>threshold){peak=INFINITY;break;}
         float mx=0.f;
         for(int x=0;x<8;x++)for(int z=-1;z<=8;z++)mx=std::max(mx,std::abs(u[x*S+z]));
         for(int z=0;z<8;z++)mx=std::max(mx,std::max(std::abs(u[z-S]),std::abs(u[z+8*S])));
         peak=std::max(peak,mx*(f?100.f:1.f));
       }
       if(peak>threshold){
         if(i!=dense){
           std::swap(ids[i],ids[dense]);
           for(int f=0;f<2;f++)std::swap_ranges(a.data()+(f*P+i)*r,a.data()+(f*P+i+1)*r,a.data()+(f*P+dense)*r);
         }
         ++dense;
       }
     }
   }
   // Optional visualization replay. Record the actual residual sites per patch.
   if(mask) for(int i=0;i<m;i++) mask[frame*P+ids[i]]=i<dense?64:ns;
   counts[frame]=m;counts[intervals+frame]=dense;
   // One extra zero-source column gives the streamfunction at the far
   // face of the active strip. Eliminated columns still affect the inverse.
   int w=std::min(X,width+1);

   for(int step=0;step<steps;step++){
     for(int f=0;f<2;f++)std::copy_n(a.data()+f*P*r,m*r,base.data()+f*P*r);
     for(int stage=0;stage<(fast ? 9 : 4);stage++){
       if(step||stage)decode();
       for(int f=0;f<2;f++){
          auto u=q.data()+f*L;float sign=f?-1.f:1.f;
          for(int x=1;x<=width;x++){u[x*S]=sign*u[x*S+1];u[x*S+Z+1]=sign*u[x*S+Z];}
          for(int j=1;j<=Z;j++){u[j]=sign*u[S+j];if(width==X)u[(X+1)*S+j]=sign*u[X*S+j];}
       }
       cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,w,nz,Z,-h*h,q.data()+L+S+1,S,sine,Z,0.f,freq.data(),Z);
       for(int x=w-1;x>=0;x--){
          float* u=freq.data()+x*Z;
          for(int j=0;j<nz;j++)u[j]=(u[j]+(x==w-1?0:u[Z+j]))*inv[x*Z+j];
       }
       for(int x=1;x<w;x++)for(int j=0;j<nz;j++)freq[x*Z+j]+=inv[x*Z+j]*freq[(x-1)*Z+j];
       cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,w,Z,nz,1.f,freq.data(),Z,sine,Z,0.f,psi.data()+S+1,S);
       for(int x=1;x<=std::min(X-1,width);x++)for(int j=1;j<Z;j++){
          int k=x*S+j;corn[k]=.25f/h*(psi[k]+psi[k+1]+psi[k+S]+psi[k+S+1]);
       }
       if constexpr (fast) {
       for(int i=0;i<dense;i++){
          int off=offset(ids[i],B);
          for(int x=0;x<8;x++)for(int j=0;j<8;j+=4){
             int k=off+x*S+j;
             const float* c=corn.data()+k;
             F4 l=load4(c-S-1),b=load4(c-1),t=load4(c-S),v=load4(c);
             F4 left=diff+.5f*(l-t),right=diff+.5f*(v-b);
             F4 down=diff+.5f*(b-l),up=diff+.5f*(t-v);
             for(int f=0;f<2;f++){
                const float* u=q.data()+k+f*L;
                F4 val=left*load4(u-S)+right*load4(u+S)+down*load4(u-1)+up*load4(u+1)-4*diff*load4(u);
                if(f)val+=9.81f/600.f*(load4(q.data()+k+S)-load4(q.data()+k-S));
                store4(rhs.data()+f*N+64*i+8*x+j,val/h);
             }
          }
       }
       } else {
       for(int i=0;i<dense;i++){
          int off=offset(ids[i],B);
          for(int x=0;x<8;x++)for(int j=0;j<8;j++){
             int k=off+x*S+j;
             float l=corn[k-S-1],b=corn[k-1],t=corn[k-S],v=corn[k];
             // Central fluxes. The center advection terms cancel by discrete incompressibility.
             for(int f=0;f<2;f++){
                const float* u=q.data()+k+f*L;
                rhs[f*N+64*i+8*x+j]=((diff+.5f*(l-t))*u[-S]+(diff+.5f*(v-b))*u[S]+
                  (diff+.5f*(b-l))*u[-1]+(diff+.5f*(t-v))*u[1]-4*diff*u[0]
                  +(f?9.81f/600.f*(q[k+S]-q[k-S]):0.f))/h;
             }
          }
       }
       }
       for(int i=dense;i<m;i++){
          int off=offset(ids[i],B);
          for(int j=0;j<ns;j++){
             int k=off+loc[j];
             float l=corn[k-S-1],b=corn[k-1],t=corn[k-S],v=corn[k];
             // Central fluxes. The center advection terms cancel by discrete incompressibility.
             for(int f=0;f<2;f++){
                const float* u=q.data()+k+f*L;
                rhs[f*N+64*dense+(i-dense)*ns+j]=((diff+.5f*(l-t))*u[-S]+(diff+.5f*(v-b))*u[S]+
                  (diff+.5f*(b-l))*u[-1]+(diff+.5f*(t-v))*u[1]-4*diff*u[0]
                  +(f?9.81f/600.f*(q[k+S]-q[k-S]):0.f))/h;
             }
          }
       }
       for(int f=0;f<2;f++){
         const float* d=rhs.data()+f*N;
         if(rank){
           auto dst=da.data()+f*P*r;
           if(dense)mm(dense,r,64,d,modes+f*64*r,dst);
           if(m>dense)mm(m-dense,r,ns,d+64*dense,project+f*ns*r,dst+dense*r);
           d=dst;
         }
         auto u=a.data()+f*P*r;auto b=base.data()+f*P*r;
         if constexpr (fast) {
           float* K=kbuf.data()+f*P*r;
           const int stride=2*P*r;
           auto update=[&](auto tag){
             constexpr int j=decltype(tag)::value;
             for(int k=0;k<m*r;k++){
               float y=A[j][j]*d[k];
               if constexpr(j<8)K[j*stride+k]=d[k];
               if constexpr(j>0 && A[j][0]!=0)y+=A[j][0]*K[0*stride+k];
               if constexpr(j>1 && A[j][1]!=0)y+=A[j][1]*K[1*stride+k];
               if constexpr(j>2 && A[j][2]!=0)y+=A[j][2]*K[2*stride+k];
               if constexpr(j>3 && A[j][3]!=0)y+=A[j][3]*K[3*stride+k];
               if constexpr(j>4 && A[j][4]!=0)y+=A[j][4]*K[4*stride+k];
               if constexpr(j>5 && A[j][5]!=0)y+=A[j][5]*K[5*stride+k];
               if constexpr(j>6 && A[j][6]!=0)y+=A[j][6]*K[6*stride+k];
               if constexpr(j>7 && A[j][7]!=0)y+=A[j][7]*K[7*stride+k];
               u[k]=b[k]+dt*y;
             }
           };
           switch(stage){
             case 0:update(std::integral_constant<int,0>{});break;
             case 1:update(std::integral_constant<int,1>{});break;
             case 2:update(std::integral_constant<int,2>{});break;
             case 3:update(std::integral_constant<int,3>{});break;
             case 4:update(std::integral_constant<int,4>{});break;
             case 5:update(std::integral_constant<int,5>{});break;
             case 6:update(std::integral_constant<int,6>{});break;
             case 7:update(std::integral_constant<int,7>{});break;
             case 8:update(std::integral_constant<int,8>{});break;
           }
         } else {
           auto sum=acc.data()+f*P*r;
           if(stage==3){
             for(int k=0;k<m*r;k++)u[k]=b[k]+(dt/6)*(sum[k]+d[k]);
           }else{
             float fac=stage==2?dt:dt*.5f;
             for(int k=0;k<m*r;k++){
               sum[k]=stage==0?d[k]:sum[k]+2*d[k];
               u[k]=b[k]+fac*d[k];
             }
           }
         }
       }
     }
   }
 }
 return 0;
}

extern "C" int solve_grid_v2(const float* initial,const float* modes,const float* sine,
 int rank,int steps,float tol,float* frames,float* counts,
 const int* sites,const float* project,int ns,float threshold,int nz, uint8_t* mask,
 int X, int intervals, int method){
 if(method!=0 && method!=1)return -5;
 const auto solver=method ? solve_impl<true> : solve_impl<false>;
 return solver(initial,modes,sine,rank,steps,tol,frames,counts,sites,project,
               ns,threshold,nz,mask,X,intervals);
}
