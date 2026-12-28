/* Consecutive two-row levels of a zero-mean cosine shear. Its support is
 * interior to the moving fan, so the projected boundary integral is unchanged. */
#include "../../mixing_transfer/strip/emit.h"
enum { levels=24, extent=32, seg=extent*5+32, profile=levels*extent };
static const float *shear;
void install_shear(const float *table){shear=table;}
static inline float bound_increment(const Fan *b){
    float coord=(b->displacement-shear[0])*shear[1];
    if(coord<0.f||coord>=shear[2]-1.f)return 0.f;
    int j=(int)coord;
    return fmaxf(shear[5+j],shear[6+j]);
}
static inline int positive_shear(const Fan *f,float e){
    float c=fminf(fminf(f->gas[0].a,f->gas[1].a),fminf(f->gas[2].a,f->gas[3].a));
    return e<.95f*c;
}
static __attribute__((noinline)) void emit_corridor(float *restrict out,const float *restrict base,
    const float dict[levels][seg],int left){
    const int right=left+seg;
    const int size=seg;
    for(int y=0;y<2*N;y+=4,out+=4*nf){
        int a=(y%N)/2;
        int j=a<24?a:47-a;
        int k=a<24?a+1:46-a;
        emit(out,base,left,4);
        emit(out+left,dict[j],size,2);
        emit(out+left+2*nf,dict[k],size,2);
        emit(out+right,base+right,nf-right,4);
    }
}
static inline void restore_fan(const Fan *b,float *out,int check){
    _Alignas(128) float base[nf],dict[levels][seg];
    row_fan(b,base,0);
    const int stop=check?N:2*N;
    const float coord=(b->displacement-shear[0])*shear[1];
    const int x=(int)((shear[3]+b->displacement*shear[4])*192.f+.5f)-extent/2;
    if(coord<0.f||coord>=shear[2]-1.f||x<1||x+extent>=768){
        if(check)for(int y=0;y<stop;y++)memcpy(out+y*nf,base,sizeof(base));
        else for(int y=0;y<stop;y+=4)emit(out+y*nf,base,nf,4);
        return;
    }
    const int idx=(int)coord;
    const int n=(int)shear[2];
    const float blend=coord-idx;
    const float *data=shear+5+n+idx*profile;
    int left=(5*x)&~31;
    int right=left+seg;
    if(right>nf){right=nf;left=right-seg;}
    int shift=5*x-left;
    int size=right-left;
    for(int j=0;j<levels;j++){
        float *row=dict[j];
        memcpy(row,base+left,sizeof(float)*size);
        const float *a=data+j*extent,*v=a+profile;
        for(int k=0;k<extent;k++){
            float d=a[k]+blend*(v[k]-a[k]);
            float *q=row+shift+5*k;
            q[3]+=q[1]*d;
            q[1]+=q[0]*d;
        }
    }
    if(check){
        for(int y=0;y<stop;y++,out+=nf){
            int j=(y<48?y:95-y)/2;
            memcpy(out,base,sizeof(base));
            memcpy(out+left,dict[j],size*sizeof(float));
        }
        return;
    }
    emit_corridor(out,base,dict,left);
}
