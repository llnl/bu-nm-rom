// Dense modal blocks, row-major throughout. The only nodal tangent in the
// material kernel is one transient 24 by 24 brick, held on the worker stack.
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#undef I
#include "../self_contact/hex.c"

typedef struct { int n, r, q, v; } Block;
typedef struct { int i, j, pos; } Pair;
typedef struct { int begin, end, owner, face, ii, ij, jj; } Group;
typedef struct { int a, b, i, j; } Link;

// A worker owns a sequence of components of one colour. Two components
// of that colour cannot write to the same shared face.
double modal(int first, int last, const Group *groups, const int *order,
             const int *cells, const int *rows, const Block *blocks,
             const double *V, const double *grad, const double *wt, const double *u,
             double mu, double lam, double *force, double *matrix, double *energy,
             double *work) {
    const int here[8]={0,1,2,3,4,5,6,7};
    double minJ=INFINITY;
    for (int k=first; k<last; k++) {
        Group g=groups[k];
        Block a=blocks[g.owner], b=g.face<0 ? (Block){0} : blocks[g.face];
        int width=a.r+b.r;
        double *aa=work, *ba=aa+a.n*a.r, *B=ba+b.n*width, *Z=B+24*width;
        if (matrix) {
            if (k==first || groups[k-1].owner!=g.owner)
                memset(aa,0,a.n*a.r*sizeof(double));
            memset(ba,0,b.n*width*sizeof(double));
        }
        for (int l=g.begin; l<g.end; l++) {
            int e=order[l];
            const int *row=rows+24*e;
            double j, ue[24], f[24]={0}, K[576];
            for (int h=0; h<8; h++)
                memcpy(ue+3*h,u+3*cells[8*e+h],3*sizeof(double));
            if (matrix) memset(K,0,sizeof K);
            double W=integrate(1,here,grad+192*e,wt+8*e,ue,mu,lam,f,
                               matrix ? K : NULL,energy+e,&j);
            if (!isfinite(W)) return -INFINITY;
            minJ=fmin(j,minJ);
            if (matrix) memset(B,0,24*width*sizeof(double));
            for (int h=0; h<24; h++) {
                if (row[h]==0) continue; // symmetry constraint
                int port=row[h]<0;
                Block t=port ? b : a;
                int id=(port ? -row[h] : row[h])-1;
                const double *v=V+t.v+id*t.r;
                double *y=force+t.q;
                for (int p=0; p<t.r; p++) y[p]+=v[p]*f[h];
                if (matrix)
                    memcpy(B+h*width+(port?a.r:0),v,t.r*sizeof(double));
            }
            if (!matrix) continue;
            // Right contraction at the brick. Accumulate actions, not K_e.
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,24,width,24,
                        1.,K,24,B,width,0.,Z,width);
            for (int h=0; h<24; h++) {
                int x=row[h];
                if (!x) continue;
                double *t=x>0 ? aa+(x-1)*a.r : ba+(-x-1)*width;
                for (int p=0; p<(x>0?a.r:width); p++) t[p]+=Z[h*width+p];
            }
        }
        if (!matrix) continue;
        // Finish left contraction once per port and once per volume.
        if (b.r) {
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,a.r,b.r,b.n,
                        1.,ba,width,V+b.v,b.r,1.,matrix+g.ij,b.r);
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,b.r,b.r,b.n,
                        1.,V+b.v,b.r,ba+a.r,width,1.,matrix+g.jj,b.r);
        }
        if (k+1==last || groups[k+1].owner!=g.owner)
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,a.r,a.r,a.n,
                        1.,V+a.v,a.r,aa,a.r,1.,matrix+g.ii,a.r);
    }
    return minJ;
}

// Group surface Hessian entries by pair of POD blocks. Entries in each
// linked list are in reverse physical-row order. Diagonal blocks use both
// triangles. Off-diagonal blocks need just one orientation.
int links(int n, int m, const int *tags, const int *ap, const int *aj,
          const double *av, int *head, Link *link) {
    int count=0;
    for (int i=0; i<n; i++) {
        int a=tags[2*i];
        if (a<0) continue;
        for (int h=ap[i]; h<ap[i+1]; h++) {
            int j=aj[h], b=tags[2*j];
            if (a>b || av[h]==0.) continue;
            int key=a*m+b;
            link[h]=(Link){tags[2*i+1],tags[2*j+1],head[key],h};
            count+=head[key]<0;
            head[key]=h;
        }
    }
    return count;
}

void trace(int first, int last, const Pair *pairs, const int *heads,
           const Link *link, const double *av, const Block *blocks, const double *V,
           double *out, double *work) {
    for (int k=first; k<last; k++) {
        Pair p=pairs[k];
        Block a=blocks[p.i], b=blocks[p.j];
        double *left=work, *right=left+a.n*a.r;
        int prev=-1, r=-1;
        for (int h=heads[k]; h>=0; h=link[h].i) {
            Link e=link[h];
            if (e.a!=prev) {
                prev=e.a;
                r++;
                memcpy(left+r*a.r,V+a.v+e.a*a.r,a.r*sizeof(double));
                memset(right+r*b.r,0,b.r*sizeof(double));
            }
            double *y=right+r*b.r;
            const double *x=V+b.v+e.b*b.r;
            for (int j=0; j<b.r; j++) y[j]+=av[e.j]*x[j];
        }
        cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,a.r,b.r,r+1,
                    1.,left,a.r,right,b.r,0.,out+p.pos,b.r);
    }
}

void matvec(int n, const Pair *pair, const Block *blocks, const double *val,
            const double *x, double *y) {
    for (int k=0; k<n; k++) {
        Pair p=pair[k];
        Block a=blocks[p.i], b=blocks[p.j];
        cblas_dgemv(CblasRowMajor,CblasNoTrans,a.r,b.r,1.,val+p.pos,b.r,
                    x+b.q,1,1.,y+a.q,1);
        if (p.i!=p.j)
            cblas_dgemv(CblasRowMajor,CblasTrans,a.r,b.r,1.,val+p.pos,b.r,
                        x+a.q,1,1.,y+b.q,1);
    }
}

// Symbolic block graph to scalar CSC lower. The leading offset of each
// neighbour in a row is constant relative to that row's diagonal.
void pattern(int m, const Block *block, const int *offset, int64_t *ap, int *aj) {
    int64_t pos=0;
    ap[0]=0;
    for (int i=0; i<m; i++) {
        Block a=block[i];
        for (int row=0; row<a.r; row++) {
            for (int j=i; j<m; j++) if (offset[m*i+j]>=0) {
                Block b=block[j];
                for (int c=j==i?row:0; c<b.r; c++) aj[pos++]=b.q+c;
            }
            ap[a.q+row+1]=pos;
        }
    }
}

int scatter(int n, int m, const Pair *pair, const Block *block, const double *val,
            const int *offset, const int64_t *ap, double *out) {
    int missing=0;
    for (int k=0; k<n; k++) {
        Pair p=pair[k];
        Block a=block[p.i], b=block[p.j];
        int base=offset[p.i*m+p.j];
        if (base<0) { missing++; continue; }
        for (int h=0; h<a.r; h++) {
            int lo=p.i==p.j?h:0;
            double *dest=out+ap[a.q+h]+(base+lo-h);
            const double *src=val+p.pos+h*b.r+lo;
            for (int j=0; j<b.r-lo; j++) dest[j]+=src[j];
        }
    }
    return missing;
}
