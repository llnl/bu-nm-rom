// Included by kernels.cpp. Dimension and storage checks are in native.setup_fused.
namespace {
constexpr int total=2*segments;
constexpr double ds=2*half_ds;

// For isotropic bending and zero rest strain, energy does not depend on spin
// itself. Its derivative enters only through twist = spin' + sin(b)*azimuth'.
template<int W, int Q, int R=W>
void elastic(const double* q,const double* B,const double* weights,const int* ids,
             const double* loads,double force,double* r,double* band,int begin=0,int end=-1) {
    constexpr bool reduced=W==width;
    constexpr int blocks=reduced?patches:segments;
    constexpr int dim=blocks*(W-3)+3;
    if(end<0) end=blocks;
    auto col=[](int j){return j<R-3?j:j+W-R;};
    for(int p=begin;p<end;++p) {
        const int base=p*(W-3);
        double local[R][R]={};
        for(int s=0;s<Q;++s) {
            const int site=p*Q+s;
            const double* A=B+s*6*W;
            double x[6]={};
            for(int k : {0,1,3,4,5})
                for(int j=0;j<R;++j) x[k]+=A[k*W+col(j)]*q[base+col(j)];
            const double ca=std::cos(x[0]),sa=std::sin(x[0]);
            const double cb=std::cos(x[1]),sb=std::sin(x[1]);
            const double a=x[3],b=x[4],t=18*(x[5]+sb*a);
            const double* f=loads+3*ids[site];
            double h=ca*f[0]+sa*f[1], l=ca*f[1]-sa*f[0];
            double g[]={reduced?force*sa*cb:-l*cb,
                         (t-a*sb)*a*cb+(reduced?force*ca*sb:h*sb-f[2]*cb),
                         0.,a*cb*cb+t*sb,b,t};
            const double k00=h*cb,k01=l*sb;
            const double k11=a*a*(17*cb*cb+sb*sb)-t*a*sb+h*cb+f[2]*sb;
            const double k13=(16*a*sb+t)*cb, k15=18*cb*a;
            const double k33=1+17*sb*sb,k35=18*sb;
            const double w=weights[site];
            for(int ii=0;ii<R;++ii) {
                const int i=col(ii);
                const double u=A[i],v=A[W+i],da=A[3*W+i],db=A[4*W+i],dt=A[5*W+i];
                r[base+i]+=w*(u*g[0]+v*g[1]+da*g[3]+db*g[4]+dt*g[5]);
                const double h0=w*(k00*u+k01*v),h1=w*(k01*u+k11*v+k13*da+k15*dt);
                const double h3=w*(k13*v+k33*da+k35*dt),h4=w*db;
                const double h5=w*(k15*v+k35*da+18*dt);
                for(int jj=0;jj<=ii;++jj) {
                    int j=col(jj);
                    local[ii][jj]+=h0*A[j]+h1*A[W+j]+h3*A[3*W+j]+h4*A[4*W+j]+h5*A[5*W+j];
                }
            }
        }
        for(int i=0;i<R;++i)
            for(int j=0;j<=i;++j) band[(col(i)-col(j))*dim+base+col(j)]+=local[i][j];
    }
}
}

extern "C" void assemble_rod(int red,const double* q,const double* B,const double* w,
                            const int* ids,const double* loads,double force,double* r,double* K) {
    if(red) elastic<18,8>(q,B,w,ids,loads,force,r,K);
    else elastic<6,1>(q,B,w,ids,loads,force,r,K);
}

// Distance to a fixed point changes by at most the arc length traversed.
// Skip only sites provably outside the contact shell, with one site of slack.
static int trace_rod(const double* y,double* x,int step,double radius,int* pairs,double* trig) {
    if(step<1 || cells%step || !(radius>0)) return -1;
    x[0]=x[1]=x[2]=0;
    for(int s=0;s<segments;++s) {
        double a=.5*(y[3*s]+y[3*s+3]), b=.5*(y[3*s+1]+y[3*s+4]);
        const double ca=std::cos(a),sa=std::sin(a),cb=std::cos(b),sb=std::sin(b);
        if(trig) {
            trig[4*s]=ca; trig[4*s+1]=sa;
            trig[4*s+2]=cb; trig[4*s+3]=sb;
        }
        x[3*s+3]=x[3*s]+ds*ca*cb;
        x[3*s+4]=x[3*s+1]+ds*sa*cb;
        x[3*s+5]=x[3*s+2]+ds*sb;
    }
    for(int i=segments+1;i<=total;++i)
        for(int k=0;k<3;++k) {
            double mid=x[3*segments+k];
            x[3*i+k]=mid+(mid-x[3*(total-i)+k])*(k==2?-1:1);
        }
    int count=0;
    for(int i=0;i<=total-256;i+=step) {
        for(int j=i+256;j<=total;) {
            double dx=x[3*i]-x[3*j],dy=x[3*i+1]-x[3*j+1],dz=x[3*i+2]-x[3*j+2];
            double d=std::sqrt(dx*dx+dy*dy+dz*dz);
            if(d<radius) {
                if(count>=450) return -2;
                pairs[2*count]=i; pairs[2*count+1]=j; ++count;
            }
            j+=step*std::max(1,int((d-radius)/(ds*step)));
        }
    }
    return count;
}

extern "C" int geometry(const double* y,double* x,int step,double radius,int* pairs) {
    return trace_rod(y,x,step,radius,pairs,nullptr);
}
