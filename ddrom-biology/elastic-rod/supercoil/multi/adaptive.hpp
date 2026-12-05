// The prefix before the contact region has no contact right-hand sides.
// Eliminate it with a single residual column and recover it after Woodbury.
namespace {
int active_ids(int base,int pivot,int rank,int* ids) {
    int n=0;
    for(int i=pivot+1;i<3+rank;++i) ids[n++]=base+i;
    for(int i=stride;i<width;++i) ids[n++]=base+i;
    return n;
}
}
extern "C" int prefix(double* K,double* rhs,int count,int rank,int back) {
    if(count<0 || count>patches || rank<1 || rank>12) return 1;
    Factor a{K,rhs,1};
    int ids[width];
    if(!back) {
        for(int i=0;i<3;++i) {
            for(int j=0;j<width;++j) a.entry(i,j)=i==j?1.:0.;
            rhs[i]=0.;
        }
        for(int p=0;p<count;++p) {
            int base=p*stride;
            for(int k=0;k<3+rank;++k)
                if(!a.eliminate(base+k,ids,active_ids(base,k,rank,ids))) return 2;
        }
    } else {
        for(int p=count-1;p>=0;--p) {
            int base=p*stride;
            for(int k=2+rank;k>=0;--k)
                a.recover(base+k,ids,active_ids(base,k,rank,ids));
        }
    }
    return 0;
}
