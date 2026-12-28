/* Conservative donor concentration transfer on the moving contact.
   Positive and negative changes to heavy mass balance over a period.
   The correction touches no gas fields or exterior trace. */
enum { half_extent=96, support=192, phases=3, knots=38, width=768*5 };
static const float *shape;
void set_profile(const float *p){shape=p;}

static void tracer_rows(float rows[phases][width], const Fan *f){
    const int center=f->a+f->b;
    const int i0=clamp_i(center-half_extent,1,767);
    const int i1=clamp_i(center+half_extent,1,767);
    const int bin=clamp_i((int)((center*(1.f/192.f)-constants[9])*20.f+.5f),0,knots-1);
    const float *table=shape+bin*phases*support;
    const int weights[phases]={5,2,5};
    _Alignas(64) float add[phases][support];
    double positive=0.,negative=0.;
    for(int j=0;j<phases;++j){
        row_fan(f,rows[j],(1-j)*f->delta);
        const float *target=table+j*support;
        double pos=0.,neg=0.;
        for(int i=i0;i<i1;i++){
            const float *q=rows[j]+i*5;
            int slot=i-center+half_extent;
            float d=q[0]*target[slot]-q[4];
            add[j][slot]=d;
            pos+=d>0.f?d:0.f;
            neg-=d<0.f?d:0.f;
        }
        positive+=weights[j]*pos;
        negative+=weights[j]*neg;
    }
    float p=positive>negative?(float)(negative/positive):1.f;
    float n=negative>positive?(float)(positive/negative):1.f;
    for(int j=0;j<phases;++j)for(int i=i0;i<i1;i++){
        float d=add[j][i-center+half_extent];
        float *q=rows[j]+i*5;
        q[4]=fminf(q[0],fmaxf(0.f,q[4]+(d>0.f?p:n)*d));
    }
}

static inline void restore_fan(const Fan *b,float *p,int diagnostic){
    _Alignas(128) float rows[phases][width];
    tracer_rows(rows,b);
    for(int i=0;i<(diagnostic?N:2*N);i++){
        int index=i%N;
        int y=index<48?index:95-index;
        int j=y<BAND?0:(y>=48-BAND?2:1);
        memcpy(p+width*i,rows[j],width*sizeof(float));
    }
}
