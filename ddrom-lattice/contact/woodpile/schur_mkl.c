// Linux oneMKL backend for the existing symmetric full and packed DD-FEM plans.
// Operate on zero-based CSR upper triangles, matching CSC lower storage.
#include <mkl.h>
#include <math.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#ifdef MKL_ILP64
#error Requires LP64 oneMKL
#endif

typedef struct Plan Plan;
typedef struct {
    Plan *owner;
    void *pt[64];
    int iparm[64], single, initialized, active;
    void *values;
} Numeric;
struct Plan {
    int n, nz, refs, threads;
    int *ia, *ja, *perm;
    Numeric factor[2];
};

static int call(Numeric *f, int phase, void *rhs, void *sol) {
    Plan *p = f->owner;
    int one=1, spd=2, silent=0, error=0;
    double dummy=0;
    int old=mkl_set_num_threads_local(p->threads);
    pardiso(f->pt,&one,&one,&spd,&phase,&p->n,f->values,p->ia,p->ja,p->perm,
            &one,f->iparm,&silent,rhs ? rhs : &dummy,sol ? sol : &dummy,&error);
    mkl_set_num_threads_local(old);
    return error;
}

static void reset_factor(Numeric *f) {
    if (f->initialized) call(f,-1,NULL,NULL);
    free(f->values);
    f->values=NULL;
    f->initialized=0;
    memset(f->pt,0,sizeof f->pt);
}

void wp_freeplan(Plan *p) {
    if (!p || --p->refs) return;
    reset_factor(&p->factor[0]);
    reset_factor(&p->factor[1]);
    free(p->ia); free(p->ja); free(p->perm); free(p);
}

Plan *wp_plan(int n, const long *columns, const int *rows, int mode, const int *order) {
    if (n<=0 || columns[0] || columns[n] > INT_MAX || columns[n]<n) return NULL;
    Plan *p=calloc(1,sizeof *p);
    if (!p) return NULL;
    p->refs=1; p->n=n; p->nz=(int)columns[n];
    const char *nt=getenv("WOODPILE_THREADS");
    p->threads=nt ? atoi(nt) : 1;
    if (p->threads<1) goto fail;
    p->ia=malloc(((size_t)n+1)*sizeof(int));
    p->ja=malloc((size_t)p->nz*sizeof(int));
    if (!p->ia || !p->ja) goto fail;
    for (int i=0;i<n;++i) {
        if (columns[i]>=columns[i+1] || columns[i+1]>p->nz || rows[columns[i]]!=i) goto fail;
        p->ia[i]=(int)columns[i];
        int prev=i-1;
        for (long j=columns[i];j<columns[i+1];++j) {
            if (rows[j]<=prev || rows[j]>=n) goto fail;
            prev=rows[j];
        }
    }
    p->ia[n]=p->nz;
    memcpy(p->ja,rows,(size_t)p->nz*sizeof(int));
    // Only the packed DD-FEM path supplies its interior-first ordering (mode 4).
    // Full FEM uses PARDISO's own ordering on each sparsity change.
    if (mode==4) {
        p->perm=malloc((size_t)n*sizeof(int));
        if (!p->perm || !order) goto fail;
        for (int i=0;i<n;++i) p->perm[i]=-1;
        for (int i=0;i<n;++i) {
            if (order[i]<0 || order[i]>=n || p->perm[order[i]]!=-1) goto fail;
            p->perm[order[i]]=i;
        }
    }
    for (int k=0;k<2;++k) {
        p->factor[k].owner=p;
        p->factor[k].single=k;
    }
    return p;
fail:
    wp_freeplan(p);
    return NULL;
}

static Numeric *factor(Plan *p, const void *values, int single) {
    Numeric *f=&p->factor[single];
    if (f->active) return NULL;
    size_t bytes=(size_t)p->nz*(single?sizeof(float):sizeof(double));
    if (!f->initialized) {
        int spd=2;
        pardisoinit(f->pt,&spd,f->iparm);
        f->iparm[0]=1; f->iparm[1]=2;
        f->iparm[4]=p->perm ? 1 : 0;
        f->iparm[7]=single ? 0 : 2;
        f->iparm[27]=single; f->iparm[34]=1;
        f->values=malloc(bytes);
        if (!f->values) return NULL;
    }
    memcpy(f->values,values,bytes);
    int phase=f->initialized ? 22 : 12;
    f->initialized=1;
    int status=call(f,phase,NULL,NULL);
    if (status) {
        reset_factor(f);
        return NULL;
    }
    ++p->refs;
    f->active=1;
    return f;
}

Numeric *wp_numeric(Plan *p, double *a) { return factor(p,a,0); }
Numeric *wp_numeric_float(Plan *p, float *a) { return factor(p,a,1); }
Numeric *wp_factor(int n, long *ia, int *ja, double *a) {
    Plan *p=wp_plan(n,ia,ja,2,NULL);
    Numeric *result=p ? wp_numeric(p,a) : NULL;
    wp_freeplan(p);
    return result;
}

static int solve(Numeric *f, int n, void *rhs, size_t width) {
    if (!f || !f->active || f->owner->n!=n) return -1;
    void *x=malloc((size_t)n*width);
    if (!x) return -2;
    int status=call(f,33,rhs,x);
    if (!status) memcpy(rhs,x,(size_t)n*width);
    free(x);
    return status;
}
int wp_solve(Numeric *f,int n,double *b) { return solve(f,n,b,sizeof *b); }
int wp_solve_float(Numeric *f,int n,float *b) { return solve(f,n,b,sizeof *b); }

void wp_destroy(Numeric *f) {
    if (f) {
        f->active=0;
        wp_freeplan(f->owner);
    }
}
void wp_free_float(Numeric *f) { wp_destroy(f); }

#include "schur_scatter.h"
