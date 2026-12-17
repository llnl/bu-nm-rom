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
