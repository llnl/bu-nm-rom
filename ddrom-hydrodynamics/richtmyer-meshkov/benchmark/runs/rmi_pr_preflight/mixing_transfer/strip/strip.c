#include "../../../rmi_ddonly_full_gate/density_packed/g16246.c"
#include "emit.h"

/* The packed trajectory consists of one transverse mean plus a variable
   list of full-height exceptions per frame. Each entry is an actual
   decoded strip. No overwrite or traversal of a full uniform array. */
void write_strip(float *restrict out,const float *restrict base,
                  const int *restrict records,const float *restrict tile,int nt){
    for(int f=0;f<nt;f++,records+=385,base+=nf){
        int count=records[0];
        for(int y=0;y<2*N;y+=4,out+=4*nf){
            int pos=0;
            const float *q=tile;
            for(int j=0;j<count;j++){
                int x=5*records[2*j+1],size=5*records[2*j+2];
                emit(out+pos,base+pos,x-pos,4);
                for(int i=0;i<4;i++)emit(out+i*nf+x,q+size*(y%N+i),size,1);
                q+=N*size;
                pos=x+size;
            }
            emit(out+pos,base+pos,nf-pos,4);
        }
        for(int j=0;j<count;j++)tile+=5*N*records[2*j+2];
    }
}
