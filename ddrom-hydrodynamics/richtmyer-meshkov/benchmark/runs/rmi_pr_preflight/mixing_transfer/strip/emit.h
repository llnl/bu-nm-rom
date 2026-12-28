/* Emit four independent rows, broadcasting rank-one segments only.
   Inputs are packed in 5-field AoS layout. */
enum { nf=768*5 };
#if defined(__aarch64__)
#include <arm_neon.h>
static inline __attribute__((always_inline)) void push128(float *p,
                float32x4_t a,float32x4_t b,float32x4_t c,float32x4_t d,
                float32x4_t e,float32x4_t g,float32x4_t h,float32x4_t i){
    __asm__ volatile (
       "stnp %q1, %q2, [%0]\n"
       "stnp %q3, %q4, [%0, #32]\n"
       "stnp %q5, %q6, [%0, #64]\n"
       "stnp %q7, %q8, [%0, #96]\n"
       : : "r"(p),"w"(a),"w"(b),"w"(c),"w"(d),"w"(e),"w"(g),"w"(h),"w"(i) : "memory");
}
#endif
static inline __attribute__((always_inline)) void emit(float *restrict out,const float *restrict src,int length,int count) {
    int j=0;
#if defined(__aarch64__)
    for(;j+32<=length;j+=32){
        const float *t=src+j;
        float32x4_t a=vld1q_f32(t),b=vld1q_f32(t+4),c=vld1q_f32(t+8),d=vld1q_f32(t+12);
        float32x4_t e=vld1q_f32(t+16),g=vld1q_f32(t+20),h=vld1q_f32(t+24),i=vld1q_f32(t+28);
        for(int l=0;l<count;l++)push128(out+j+l*nf,a,b,c,d,e,g,h,i);
    }
#endif
    if(j!=length)for(int l=0;l<count;l++)memcpy(out+l*nf+j,src+j,(length-j)*sizeof(float));
}
