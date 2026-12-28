/* Three exact contact levels ordered as −, neutral, +. Only the interior
   cells of each support receive contact corrections. */
#ifndef BAND
#define BAND 19
#endif
void write_bands(float *restrict out,const float *restrict compact,int nt){
    memcpy(out,compact,N*nf*sizeof(float));
    memcpy(out+N*nf,compact,N*nf*sizeof(float));
    out+=2*N*nf;
    const float *base=compact+N*nf;
    for(int f=1;f<nt;f++,base+=nf*2){
        _Alignas(128) float rows[2][nf];
        memcpy(rows[0],base,nf*sizeof(float));
        memcpy(rows[1],base,nf*sizeof(float));
        for(int j=0;j<768;j+=AX){
            int h=(768-j<AX?768-j:AX)/2;
            for(int b=0;b<2;++b){
                int x=j+b*h;
                const float *q=base+5*(x+b*(h-1));
                if(h<2 || !mixed(q))continue;
                for(int band=0;band<2;band++){
                    float z[5];
                    contact_row(q,48*band,z);
                    float *p=rows[band]+5*(x+1-b);
                    for(int k=0;k<h-1;++k)memcpy(p+k*5,z,5*sizeof(float));
                }
            }
        }
        const float *r[3]={rows[0],base,rows[1]};
        const int n[9]={BAND,48-2*BAND,2*BAND,48-2*BAND,2*BAND,48-2*BAND,2*BAND,48-2*BAND,BAND};
        const int level[9]={0,1,2,1,0,1,2,1,0};
        for(int j=0;j<9;j++){
            int k=n[j];
            for(;k>=4;k-=4,out+=4*nf)emit(out,r[level[j]],nf,4);
            if(k) { emit(out,r[level[j]],nf,k);out+=nf*k; }
        }
    }
}
