// Single-rank driver for libROM's distributed EQP solver.
// Input is a row-major double matrix G^T, with one row per point.
#include "mpi.h"
#include "linalg/NNLS.h"
#include <fstream>
#include <limits>
#include <cmath>
#include <iostream>
int main(int argc, char **argv) {
    if (argc < 7 || argc > 9) {
        std::cerr << "usage: librom_eqp Gt.bin npoints nconstraints delta max_nnz output.bin [normalize [target.bin]]\n";
        return 2;
    }
    int n=std::stoi(argv[2]),m=std::stoi(argv[3]),cap=std::stoi(argv[5]);
    double delta=std::stod(argv[4]);
    if(n<1 || m<n || cap<0 || cap>n || !(delta>0 && std::isfinite(delta)) ||
       1LL*m*(n+6LL)>std::numeric_limits<int>::max()) return 2;
    MPI_Init(&argc,&argv);
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    if (ranks!=1) {MPI_Finalize(); return 2;}
    int result=0;
    {
        CAROM::Matrix gt(n,m,true);
        std::ifstream file(argv[1],std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(gt.getData()),sizeof(double)*n*m)) {
            std::cerr<<"Cannot read constraint matrix\n";
            MPI_Abort(MPI_COMM_WORLD,3);
        }
        CAROM::Vector w(n,true),lo(m,false),hi(m,false),sol(n,true);
        for(int i=0;i<n;++i) {
            w(i)=1.;
            if (argc>=8) {
                double sum=0.;
                for(int j=0;j<m;++j) sum+=gt(i,j)*gt(i,j);
                w(i)=std::sqrt(sum);
                if (!(w(i)>0.)) MPI_Abort(MPI_COMM_WORLD,5);
                for(int j=0;j<m;++j) gt(i,j)/=w(i);
            }
        }
        if (argc==9) {
            std::ifstream target(argv[8],std::ios::binary);
            if (!target.read(reinterpret_cast<char*>(hi.getData()),sizeof(double)*m)) {
                std::cerr<<"Cannot read target vector\n";
                MPI_Abort(MPI_COMM_WORLD,6);
            }
        } else {
            gt.transposeMult(w,hi);
        }
        for(int i=0;i<m;++i) {lo(i)=hi(i)-delta; hi(i)+=delta;}
        CAROM::NNLSSolver nnls(1.e-14,0,cap,1);
        nnls.solve_parallel_with_scalapack(gt,lo,hi,sol);
        for(int i=0;i<n;++i) sol(i)/=w(i);
        std::ofstream output(argv[6],std::ios::binary);
        if(!output.write(reinterpret_cast<const char*>(sol.getData()),sizeof(double)*n)) result=4;
    }
    MPI_Finalize();
    return result;
}
