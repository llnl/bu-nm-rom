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
