// Accelerate's symmetric direct solver. The Python caller owns CSC storage.
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
void *factor(int n, long *ptr, int *idx, float *data, int *order) {
    SparseAttributes_t attr = {0};
    attr.kind = SparseSymmetric;
    attr.triangle = SparseLowerTriangle;
    SparseMatrix_Float a = {{n,n,ptr,idx,attr,1},data};
    SparseOpaqueFactorization_Float *f = malloc(sizeof(*f));
    if (!f) return NULL;
    SparseSymbolicFactorOptions opts = {
        .orderMethod = SparseOrderUser, .order = order,
        .malloc = malloc, .free = free
    };
    SparseNumericFactorOptions num = {0};
    *f = SparseFactor(SparseFactorizationCholesky, a, opts, num);
    if (f->status != SparseStatusOK) {
        SparseCleanup(*f);
        free(f);
        return NULL;
    }
    return f;
}
void apply(void *handle, int n, float *b, float *x) {
    DenseVector_Float rhs = {n,b}, sol = {n,x};
    SparseSolve(*(SparseOpaqueFactorization_Float*)handle, rhs, sol);
}
void release(void *handle) {
    SparseCleanup(*(SparseOpaqueFactorization_Float*)handle);
    free(handle);
}
