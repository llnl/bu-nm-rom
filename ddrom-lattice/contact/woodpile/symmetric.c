#include <Accelerate/Accelerate.h>
#include <string.h>
/* Solve a symmetric CSC system from its lower triangle. */
int solve_symmetric(int n, int positive, long *columns, int *rows, double *values, double *rhs) {
    SparseAttributes_t attr = {0};
    attr.kind = SparseSymmetric;
    attr.triangle = SparseLowerTriangle;
    SparseMatrixStructure pattern = {.rowCount=n, .columnCount=n,
        .columnStarts=columns, .rowIndices=rows, .attributes=attr, .blockSize=1};
    SparseMatrix_Double matrix = {.structure=pattern, .data=values};
    SparseOpaqueFactorization_Double f = SparseFactor(positive ? SparseFactorizationCholesky : SparseFactorizationLDLT, matrix);
    if (f.status != SparseStatusOK) { int status=f.status; SparseCleanup(f); return status; }
    DenseVector_Double vector = {.count=n, .data=rhs};
    SparseSolve(f,vector);
    SparseCleanup(f);
    return 0;
}
