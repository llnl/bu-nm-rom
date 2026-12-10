// Accelerate's symmetric direct solver. The Python caller owns CSC storage.
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
void *factor(int n, long *ptr, int *idx, double *data) {
    SparseAttributes_t attr = {0};
    attr.kind = SparseSymmetric;
    attr.triangle = SparseLowerTriangle;
    SparseMatrix_Double a = {{n,n,ptr,idx,attr,1},data};
    SparseOpaqueFactorization_Double *f = malloc(sizeof(*f));
    if (!f) return NULL;
    *f = SparseFactor(SparseFactorizationCholesky, a);
    if (f->status != SparseStatusOK) {
        SparseCleanup(*f);
        free(f);
        return NULL;
    }
    return f;
}
void apply(void *handle, int n, double *b, double *x) {
    DenseVector_Double rhs = {n,b}, sol = {n,x};
    SparseSolve(*(SparseOpaqueFactorization_Double*)handle, rhs, sol);
}
void release(void *handle) {
    SparseCleanup(*(SparseOpaqueFactorization_Double*)handle);
    free(handle);
}
