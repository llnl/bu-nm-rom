/* Exactly the same bounded tracer transfer for dense checks and online output. */
#include "contact.c"
#define SCHEDULE 2
#define materialize uncorrected_decoder
#include "../../rmi_next/decoder/decoder.h"
#undef materialize
void materialize(float *restrict out,const float *restrict compact,int frames){
    const int dim=N*row_len;
    memcpy(out,compact,N*row_bytes);
    memcpy(out+dim,compact,N*row_bytes);
    for(int t=1;t<frames;t++){
        Fan f;
        memcpy(&f,compact+dim+(t-1)*row_len,sizeof(f));
        float *p=out+t*2*dim;
        _Alignas(128) float rows[phases][width];
        tracer_rows(rows,&f);
        for(int run=0;run<9;run++)
            for(int k=0;k<count[run];k+=4,p+=4*row_len)quartet(p,rows[kind[run]]);
    }
}
