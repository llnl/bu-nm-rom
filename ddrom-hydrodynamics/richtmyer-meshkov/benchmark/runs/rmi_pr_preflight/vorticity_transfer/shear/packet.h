#define SCHEDULE 2
enum { row_len=768*5 };
_Static_assert(N==96 && SW==72 && AX==96, "moving shear geometry");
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

static inline void quartet(float *restrict out, const float *restrict src,int length) {
#if defined(__aarch64__)
    for(int j=0;j<length;j+=32){
        const float *t=src+j;
        float32x4_t a=vld1q_f32(t),b=vld1q_f32(t+4),c=vld1q_f32(t+8),d=vld1q_f32(t+12);
        float32x4_t e=vld1q_f32(t+16),g=vld1q_f32(t+20),h=vld1q_f32(t+24),i=vld1q_f32(t+28);
        emit128(out+j,a,b,c,d,e,g,h,i);
        emit128(out+j+row_len,a,b,c,d,e,g,h,i);
        emit128(out+j+2*row_len,a,b,c,d,e,g,h,i);
        emit128(out+j+3*row_len,a,b,c,d,e,g,h,i);
    }
#else
    for(int k=0;k<4;k++)memcpy(out+k*row_len,src,4*length);
#endif
}

/* The central strip has genuine transverse variation. Only the two
 * flanks use the rank-one replication. Keep one padded copy of the moving
 * window so repeated periods need no second evaluation of the shear. */
static void lift_prefix(float *q, const Shear *p, int stride, int limit){
    for(int y=0;y<4;++y) {
        float *out=q+5*(y*stride+p->x);
        const float *a=p->lo+SW*(y+limit),*b=p->hi+SW*(y+limit);
        for(int i=0;i<SW;++i){
            float du=a[i]+p->mix*(b[i]-a[i]);
            float m=out[5*i+1]+p->dm[i]*du;
            float e=out[5*i+3]+p->de[i]*du;
            out[5*i+1]=m;
            out[5*i+3]=e;
        }
    }
}
void shear_output(float *restrict out,const float *restrict compact,
                  const float *table,const float *samples,int frames){
    const int dim=N*row_len;
    memcpy(out,compact,dim*sizeof(float));
    memcpy(out+dim,compact,dim*sizeof(float));
    out+=2*dim;
    _Alignas(128) float base[row_len];
    for(int t=1;t<frames;t++){
        const float *s=samples+t*(3+10*EN);
        for(int j=0;j<EN;j++)for(int side=0;side<2;side++){
            const float *q=s+3+5*(side*EN+j);
            float *dest=base+5*(AX*j+AX/2*side);
            for(int i=0;i<AX/2;i++)memcpy(dest+5*i,q,5*sizeof(float));
        }
        Shear p;
        if(!prepare_shear(&p,table,s[0],s+3,s[1],s[2])){
            for(int y=0;y<2*N;y+=4,out+=4*row_len)quartet(out,base,row_len);
            continue;
        }
        int start=p.x/32*32,end=((p.x+SW+31)/32)*32;
        int w=end-start,left=5*start,right=5*end;
        _Alignas(128) float strip[128*4*5];
        p.x-=start;
        for(int y=0;y<N;y+=4){
            for(int i=0;i<4;i++)memcpy(strip+i*w*5,base+left,w*5*sizeof(float));
            lift_prefix(strip,&p,w,y);
            for(int z=0;z<2;z++){
                float *dst=out+row_len*(y+z*N);
                quartet(dst,base,left);
                for(int l=0;l<4;l++){
                    float *dest=dst+l*row_len+left;
                    const float *data=strip+5*w*l;
#if defined(__aarch64__)
                    for(int j=0;j<5*w;j+=32){
                        const float *v=data+j;
                        emit128(dest+j,vld1q_f32(v),vld1q_f32(v+4),vld1q_f32(v+8),vld1q_f32(v+12),
                            vld1q_f32(v+16),vld1q_f32(v+20),vld1q_f32(v+24),vld1q_f32(v+28));
                    }
#else
                    memcpy(dest,data,w*5*sizeof(float));
#endif
                }
                quartet(dst+right,base+right,row_len-right);
            }
        }
        out+=2*dim;
    }
}
