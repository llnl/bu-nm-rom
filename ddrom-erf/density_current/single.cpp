// Fixed 512 x 128 density-current benchmark. Coordinates in the field arrays
// are (x,z), while patch entries use the same (x,z) ordering.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using Vec=std::vector<float>;
constexpr int X=512,Z=128,N=X*Z,B=X/8,C=Z/8,P=B*C,S=Z+2,L=(X+2)*S;
constexpr float h=50.f,diff=75.f/h;
static void mm(int m,int n,int k,const float*a,const float*b,float*c,bool tr=false){
    cblas_sgemm(CblasRowMajor,CblasNoTrans,tr?CblasTrans:CblasNoTrans,m,n,k,1.f,a,k,b,tr?k:n,0.f,c,n);
}
static int offset(int p){return (1+8*(p%B))*S+1+8*(p/B);}
extern "C" int solve(const float* initial,const float* modes,const float* sine,
 int rank,int steps,float tol,float* frames,float* counts,
 const int* sites,const float* project,int ns,float threshold,int nz, uint8_t* mask){
 if(ns<1||ns>64||nz<1||nz>Z||!std::isfinite(threshold))return -2;
 int loc[64];
 for(int i=0;i<ns;i++){
    if(sites[i]<0||sites[i]>=64)return -3;
    loc[i]=sites[i]/8*S+sites[i]%8;
 }
 if(rank<0||rank>64||steps<1||steps>100||!std::isfinite(tol))return -1;
 const int r=rank?rank:64;
 const float dt=5.f/steps;
 Vec q(2*L),psi(L),corn(L),inv(N),freq(N),rhs(2*N),local(2*N),a(2*P*r),base(a.size()),da(a.size()),acc(a.size());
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
       float* t=q.data()+f*L+offset(ids[i]);
       for(int x=0;x<8;x++)for(int j=0;j<8;j++)t[x*S+j]=u[i*64+x*8+j];
     }
   }
 };
 for(int frame=0;frame<=180;frame++){
   decode();
   for(int x=0;x<X;x++)for(int j=0;j<Z;j++)frames[frame*N+j*X+x]=q[(x+1)*S+1+j];
   if(frame==180)break;
   int old=ids.size();
   if(tol>=0)for(int i=0;i<old;i++){
     int p=ids[i];float peak=0;
     for(int f=0;f<2;f++)for(int k=0;k<r;k++)peak=std::max(peak,std::abs(a[(f*P+i)*r+k])*(f?100.f:1.f));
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
       for(int f=0;f<2;f++){
         const float* u=q.data()+f*L+offset(ids[i]);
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
   counts[frame]=m;counts[180+frame]=dense;
   // One extra zero-source column gives the streamfunction at the far
   // face of the active strip. Eliminated columns still affect the inverse.
   int w=std::min(X,width+1);
   for(int step=0;step<steps;step++){
     for(int f=0;f<2;f++)std::copy_n(a.data()+f*P*r,m*r,base.data()+f*P*r);
     for(int stage=0;stage<4;stage++){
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
       for(int i=0;i<dense;i++){
          int off=offset(ids[i]);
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
       for(int i=dense;i<m;i++){
          int off=offset(ids[i]);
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
         {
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
