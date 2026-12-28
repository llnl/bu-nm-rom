/* Donor-trained phase bands move the full conservative contact in matched
   opposite volume contributions. The eight thermodynamic states stay fixed. */
static inline int layouts(Fan *f, int *shifts)
{
    const int n = 12;
    const int reach_left = f->b - (f->c ? 0 : f->shock);
    const int reach_right = f->c ? f->c-f->shock : f->d;
    const int room = reach_left < reach_right ? reach_left : reach_right;
    int width = (int)nearbyint(f->w*1.55);
    if (width >= room) width = room > 0 ? room-1 : 0;
    const int limit = room-width-1 > 0 ? room-width-1 : 0;
    float phase[n];
    if (f->c == 0) {
        for (int j=0;j<n;++j) phase[j]=initial_phase[j];
    } else {
        float u = fmaxf(0.f, fminf(25.999f, ((f->a+f->b)/192.f-constants[9])*10.f));
        int k = (int)u;
        for (int j=0;j<n;++j) phase[j]=phase_table[k][j]+(u-k)*(phase_table[k+1][j]-phase_table[k][j]);
    }
    double sum=0., peak=0.;
    for (int j=0;j<n;++j) sum+=phase[j];
    const float mean = (float)(sum/n);
    for (int j=0;j<n;++j) {
        phase[j]-=mean;
        peak=fmax(peak,fabs(phase[j]));
    }
    double scale = 192.*f->initial_amplitude;
    if (peak*scale > limit) scale=limit/peak;
    double accumulated=0.;
    int previous=0;
    for (int j=0;j<n-1;++j) {
        accumulated+=phase[j]*scale;
        int current=(int)nearbyint(accumulated);
        shifts[j]=current-previous;
        previous=current;
    }
    shifts[n-1]=-previous;
    for (int j=0;j<n;++j) {
        if (shifts[j] < -reach_left+width || shifts[j] > reach_right-width) {
            for (int k=0;k<n;++k) shifts[k]=0;
            break;
        }
    }
    return width;
}

static inline void restore_fan(const Fan *b, float *out, int diagnostic)
{
    Fan local = *b;
    int shifts[12];
    local.w = layouts(&local, shifts);
    for (int y=0;y<N;++y) {
        int folded = y<48 ? y : 95-y;
        row_fan(&local,out+768*5*y,shifts[folded/4]);
    }
}
