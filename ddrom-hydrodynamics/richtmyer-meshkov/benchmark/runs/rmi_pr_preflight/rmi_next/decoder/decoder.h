/* Exact dense output on the three displacement levels of the moving contact.
 * Each code word is one whole axial row from the reduced wave coordinates.
 * The first state uses the actual full period. No hidden output representation. */
#include <stdint.h>
_Static_assert(BAND==20 && N==96, "This run schedule requires the prescribed 20-cell bands");
enum { row_len=768*5, row_bytes=row_len*4, chunk=16384 };
_Static_assert(sizeof(float)==4 && row_bytes==15360, "FP32 cell layout");
static const int kind[9]={0,1,2,1,0,1,2,1,0};
static const int count[9]={20,8,40,8,40,8,40,8,20};

/* A complete 16 KiB page lies within a doubled row with an extra 1 KiB
 * wrap. Last and first fragments handle arbitrary malloc alignment. */
static inline void pages(float *out, const Fan *f) {
    _Alignas(128) unsigned char dict[3][32768];
    for(int level=0;level<3;level++){
        unsigned char *e=dict[level];
        row_fan(f,(float *)e,(1-level)*f->delta);
        memcpy(e+row_bytes,e,row_bytes);
        memcpy(e+2*row_bytes,e,chunk-row_bytes);
    }
    unsigned char *d=(unsigned char *)out;
    for(int run=0;run<9;run++){
        const unsigned char *base=dict[kind[run]];
        size_t remaining=count[run]*row_bytes,offset=0;
        size_t first=(-(uintptr_t)d)&(chunk-1);
        if(first){
            memcpy(d,base,first);
            d+=first;remaining-=first;offset=first%row_bytes;
        }
        while(remaining>=chunk){
            memcpy(d,base+offset,chunk);
            remaining-=chunk;
            d+=chunk;
            offset+=chunk-row_bytes;
            if(offset>=row_bytes)offset-=row_bytes;
        }
        memcpy(d,base+offset,remaining);
        d+=remaining;
    }
}

/* A 128-byte slice of the active displacement word expands into four
 * successive physical rows, guaranteed equal only in the reduced trial. */
#if defined(__aarch64__)
static inline __attribute__((always_inline)) void emit128(float *p,
                float32x4_t a,float32x4_t b,float32x4_t c,float32x4_t d,
                float32x4_t e,float32x4_t g,float32x4_t h,float32x4_t i){
#if SCHEDULE==2
    __asm__ volatile (
       "stnp %q1, %q2, [%0]\n"
       "stnp %q3, %q4, [%0, #32]\n"
       "stnp %q5, %q6, [%0, #64]\n"
       "stnp %q7, %q8, [%0, #96]\n"
       : : "r"(p),"w"(a),"w"(b),"w"(c),"w"(d),"w"(e),"w"(g),"w"(h),"w"(i) : "memory");
#else
    vst1q_f32(p,a);vst1q_f32(p+4,b);
    vst1q_f32(p+8,c);vst1q_f32(p+12,d);
    vst1q_f32(p+16,e);vst1q_f32(p+20,g);
    vst1q_f32(p+24,h);vst1q_f32(p+28,i);
#endif
}
#endif

static inline void quartet(float *restrict out, const float *restrict src) {
#if defined(__aarch64__)
    for(int j=0;j<row_len;j+=32){
        const float *t=src+j;
        float32x4_t a=vld1q_f32(t),b=vld1q_f32(t+4),c=vld1q_f32(t+8),d=vld1q_f32(t+12);
        float32x4_t e=vld1q_f32(t+16),g=vld1q_f32(t+20),h=vld1q_f32(t+24),i=vld1q_f32(t+28);
        emit128(out+j,a,b,c,d,e,g,h,i);
        emit128(out+j+row_len,a,b,c,d,e,g,h,i);
        emit128(out+j+2*row_len,a,b,c,d,e,g,h,i);
        emit128(out+j+3*row_len,a,b,c,d,e,g,h,i);
    }
#else
    for(int k=0;k<4;k++)memcpy(out+k*row_len,src,row_bytes);
#endif
}
static inline void four_rows(float *out,const Fan *f){
    _Alignas(128) float dict[3][row_len];
    for(int level=0;level<3;level++)row_fan(f,dict[level],(1-level)*f->delta);
    for(int run=0;run<9;run++)
        for(int k=0;k<count[run];k+=4,out+=4*row_len)quartet(out,dict[kind[run]]);
}

/* Seed the five runs in the first period, then emit a complete macrotemplate. */
static inline void period(float *out,const Fan *f){
    _Alignas(128) float dict[3][2*row_len];
    for(int level=0;level<3;level++){
        row_fan(f,dict[level],(1-level)*f->delta);
        memcpy(dict[level]+row_len,dict[level],row_bytes);
    }
    float *dst=out;
    for(int run=0;run<5;run++){
        int n=run==4?20:count[run];
        for(int k=0;k<n;k+=2,dst+=2*row_len)
            memcpy(dst,dict[kind[run]],2*row_bytes);
    }
    memcpy(dst,out,N*row_bytes);
}

void materialize(float *restrict out, const float *restrict compact,int frames) {
    const int dim=N*row_len;
    memcpy(out,compact,N*row_bytes);
    memcpy(out+dim,compact,N*row_bytes);
    for(int t=1;t<frames;t++){
        Fan f;
        memcpy(&f,compact+dim+(t-1)*row_len,sizeof(f));
        float *p=out+t*2*dim;
#if SCHEDULE==0
        pages(p,&f);
#elif SCHEDULE==1 || SCHEDULE==2
        four_rows(p,&f);
#elif SCHEDULE==3
        period(p,&f);
#elif SCHEDULE==4
        restore_fan(&f,p,0);
#else
#error "Unexpected schedule"
#endif
    }
}
