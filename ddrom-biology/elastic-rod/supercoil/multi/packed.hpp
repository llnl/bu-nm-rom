// Build the residual and both factors of the contact tangent together.
// Geometry returns both orientations. Only one member of a mirror pair
// contributes to the half-domain solve, but retain every force for reporting.
struct PairData {
    double n[3], load, radial, transverse;
};

static int build_contact(
    int red, const double* q, const double* y, const double* x, const int* pairs,
    int count, int step, double radius, double stiff, double force,
    const double* basis, const double* B, const double* weights, const int* ids,
    double* r, double* band, double* forces, double* G, double* U, int capacity,
    int* first,int low,int outer,const double* trig) {
    if(count<1 || count>450 || step<1 || cells%step || capacity<1) return -1;
    const int dim=red?nd:3*(segments+1);
    std::vector<double> loads(3*(segments+1),0.);
    loads[0]=force;
    std::vector<PairData> data;
    std::vector<int> sites;
    int rows=0, lo=segments;
    for(int k=0;k<count;++k) {
        if(pairs[2*k+1]<segments || pairs[2*k+1]>total) return -2;
        const int i=pairs[2*k],j=total-pairs[2*k+1];
        if(i<0 || j<0 || i>segments || j>segments || i%step || j%step) return -2;
        PairData p{};
        double d2=0;
        for(int a=0;a<3;++a) {
            p.n[a]=x[3*(total-j)+a]-x[3*i+a];
            d2+=p.n[a]*p.n[a];
        }
        double d=std::sqrt(d2);
        if(!(d>0)) return -3;
        double delta=radius-d;
        forces[k]=stiff*delta*delta;
        if(i>j) continue;
        const double scale=i==j?.5:1.;
        p.load=forces[k]*scale;
        p.transverse=p.load/d;
        p.radial=2*scale*stiff*delta+p.transverse;
        for(int a=0;a<3;++a) {
            p.n[a]/=d;
            const double v=p.load*p.n[a];
            loads[3*i+a]+=v;
            loads[3*j+a]+=a==2?-v:v;
        }
        data.push_back(p);
        sites.push_back(i);
        sites.push_back(j);
        lo=std::min(lo,i);
        rows+=i==j?2:3;
    }
    if(rows>capacity || rows!=count+int(data.size())) return -4;
    for(int k=3;k<int(loads.size());++k) loads[k]+=loads[k-3];
    if(outer<0 || outer>patches || outer*cells>lo || low<0 || low>patches || low*cells>lo || (low && !red)) return -6;
    if(low) {
        elastic<18,8,12>(q,B,weights,ids,loads.data(),force,r,band,0,low);
        elastic<18,8>(q,B,weights,ids,loads.data(),force,r,band,low);
    } else assemble_rod(red,q,B,weights,ids,loads.data(),force,r,band);
    // A chord only depends on segments from its first site to the midpoint.
    // Include the entire first affected patch because its basis is nonlocal.
    const int offset=red?(lo/cells)*stride:3*lo;
    *first=offset;
    std::vector<double> J(3*data.size()*dim,0.);
    if(chord_range(y,basis,sites.data(),int(data.size()),step,red,J.data(),outer*cells,trig)) return -5;
    int row=0;
    for(int k=0;k<int(data.size());++k) {
        const auto& p=data[k];
        const double* j=J.data()+3*k*dim;
        const int rank=sites[2*k]==sites[2*k+1]?2:3;
        double* g=G+row*dim;
        double* u=U+row*dim;
        for(int a=0;a<rank;++a)
            std::copy_n(j+a*dim,dim,g+a*dim);
        for(int c=offset;c<dim;++c) {
            const double v=p.n[0]*j[c]+p.n[1]*j[dim+c]+p.n[2]*j[2*dim+c];
            if(red) r[c]-=p.load*v;
            for(int a=0;a<rank;++a)
                u[a*dim+c]=p.radial*p.n[a]*v-p.transverse*j[a*dim+c];
        }
        row+=rank;
    }
    return rows;
}

extern "C" int contact_system(
    int red, const double* q, const double* y, const double* x, const int* pairs,
    int count, int step, double radius, double stiff, double force,
    const double* basis, const double* B, const double* weights, const int* ids,
    double* r, double* band, double* forces, double* G, double* U, int capacity,
    int* first,int low,int outer) {
    return build_contact(red,q,y,x,pairs,count,step,radius,stiff,force,basis,B,
                         weights,ids,r,band,forces,G,U,capacity,first,low,outer,nullptr);
}
