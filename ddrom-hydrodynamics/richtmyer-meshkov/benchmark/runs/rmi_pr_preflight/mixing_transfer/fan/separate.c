/* Separate active tracer dictionary construction from the compressed run decoder. */
#include "contact.c"
#define SCHEDULE 2
#define materialize uncorrected_decoder
#include "../../rmi_next/decoder/decoder.h"
#undef materialize
static __attribute__((noinline)) void emit_donor(float *restrict out,float rows[phases][width]){
    for(int run=0;run<9;run++)
        for(int k=0;k<count[run];k+=4,out+=4*row_len)quartet(out,rows[kind[run]]);
}
void materialize(float *restrict out,const float *restrict compact,int frames){
    const int dim=N*row_len;
    memcpy(out,compact,N*row_bytes);
    memcpy(out+dim,compact,N*row_bytes);
    for(int t=1;t<frames;t++){
        Fan f;
        memcpy(&f,compact+dim+(t-1)*row_len,sizeof(f));
        _Alignas(128) float rows[phases][width];
        tracer_rows(rows,&f);
        emit_donor(out+t*2*dim,rows);
    }
}
