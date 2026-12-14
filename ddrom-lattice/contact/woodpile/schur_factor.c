#include <Accelerate/Accelerate.h>
#include <stdlib.h>

void *wp_factor(int n, long *columns, int *rows, double *values) {
    SparseAttributes_t attr = {0};
    attr.kind = SparseSymmetric;
    attr.triangle = SparseLowerTriangle;
    SparseMatrixStructure pattern = {.rowCount=n, .columnCount=n,
        .columnStarts=columns, .rowIndices=rows, .attributes=attr, .blockSize=1};
    SparseMatrix_Double matrix = {.structure=pattern, .data=values};
    SparseOpaqueFactorization_Double *f = malloc(sizeof(*f));
    if (!f) return NULL;
    *f = SparseFactor(SparseFactorizationCholesky, matrix);
    if (f->status != SparseStatusOK) { SparseCleanup(*f); free(f); return NULL; }
    return f;
}

void wp_solve(void *handle, int n, double *rhs) {
    DenseVector_Double vector = {.count=n, .data=rhs};
    SparseSolve(*(SparseOpaqueFactorization_Double *)handle,vector);
}

void wp_destroy(void *handle) {
    if (handle) { SparseCleanup(*(SparseOpaqueFactorization_Double *)handle); free(handle); }
}

typedef struct {
    SparseMatrixStructure pattern;
    SparseOpaqueSymbolicFactorization symbolic;
} SchurPlan;

void *wp_plan(int n, long *columns, int *rows, int reuse_order, int *ordering) {
    SchurPlan *plan = malloc(sizeof(*plan));
    if (!plan) return NULL;
    SparseAttributes_t attr = {0};
    attr.kind = SparseSymmetric;
    attr.triangle = SparseLowerTriangle;
    plan->pattern = (SparseMatrixStructure){.rowCount=n, .columnCount=n,
        .columnStarts=columns, .rowIndices=rows, .attributes=attr, .blockSize=1};
    SparseSymbolicFactorOptions opt = {.control=SparseDefaultControl,
        .orderMethod=(reuse_order == 1 || reuse_order == 3) ? SparseOrderUser : (reuse_order == 2 ? SparseOrderMetis : SparseOrderAMD),
        .order=(reuse_order == 3 ? NULL : ordering), .malloc=malloc, .free=free};
    plan->symbolic = SparseFactor(SparseFactorizationCholesky, plan->pattern, opt);
    if (plan->symbolic.status != SparseStatusOK) {
        SparseCleanup(plan->symbolic); free(plan); return NULL;
    }
    return plan;
}

void wp_freeplan(void *ptr) {
    SchurPlan *p = ptr;
    if (p) { SparseCleanup(p->symbolic); free(p); }
}

int wp_scatter(int n, const long *p, const int *j, const int *ap, const int *aj,
               const double *av, double *values) {
    // CSR upper triangle is CSC lower for the symmetric operator.
    int missing = 0;
    for (int i=0; i<n; i++) {
        long k=p[i], end=p[i+1];
        for (int h=ap[i]; h<ap[i+1]; h++) {
            int c=aj[h];
            if (c<i || av[h]==0.) continue;
            while (k<end && j[k]<c) ++k;
            if (k==end || j[k]!=c) { ++missing; continue; }
            values[k] += av[h];
        }
    }
    return missing;
}

void *wp_numeric(void *ptr, double *values) {
    SchurPlan *p = ptr;
    SparseMatrix_Double A = {.structure=p->pattern, .data=values};
    SparseOpaqueFactorization_Double *f = malloc(sizeof(*f));
    if (!f) return NULL;
    *f = SparseFactor(p->symbolic, A);
    if (f->status != SparseStatusOK) { SparseCleanup(*f); free(f); return NULL; }
    return f;
}

void *wp_numeric_float(void *ptr, float *values) {
    SchurPlan *p = ptr;
    SparseMatrix_Float A = {.structure=p->pattern, .data=values};
    SparseOpaqueFactorization_Float *f = malloc(sizeof(*f));
    if (!f) return NULL;
    *f = SparseFactor(p->symbolic, A);
    if (f->status != SparseStatusOK) { SparseCleanup(*f); free(f); return NULL; }
    return f;
}

void wp_solve_float(void *ptr, int n, float *rhs) {
    DenseVector_Float v = {.count=n, .data=rhs};
    SparseSolve(*(SparseOpaqueFactorization_Float *)ptr,v);
}

void wp_free_float(void *ptr) {
    if (ptr) { SparseCleanup(*(SparseOpaqueFactorization_Float *)ptr); free(ptr); }
}

// Fixed-pattern CSR product. Each output row has its own slots; independent
// row ranges can be evaluated concurrently without atomic scatter operations.
void wp_product_slots(int n, const int *ap, const int *ai, const int *bp,
                      const int *bi, const int *cp, const int *ci, int *work,
                      int *slots, long *starts) {
    long pos=0;
    for (int row=0; row<n; row++) {
        starts[row]=pos;
        for (int k=cp[row]; k<cp[row+1]; k++) work[ci[k]]=k;
        for (int k=ap[row]; k<ap[row+1]; k++) {
            int j=ai[k];
            for (int l=bp[j]; l<bp[j+1]; l++) slots[pos++]=work[bi[l]];
        }
    }
    starts[n]=pos;
}

void wp_product(int begin, int end, long pos, const int *ap, const int *ai,
                const double *av, const int *bp, const double *bv,
                const int *slots, double *out) {
    for (int row=begin; row<end; row++) {
        for (int k=ap[row]; k<ap[row+1]; k++) {
            int j=ai[k];
            double a=av[k];
            for (int l=bp[j]; l<bp[j+1]; l++) out[slots[pos++]]+=a*bv[l];
        }
    }
}
