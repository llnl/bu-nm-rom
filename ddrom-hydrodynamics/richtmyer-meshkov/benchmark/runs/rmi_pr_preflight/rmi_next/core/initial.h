/* Cache a transverse tile map only for byte-identical input rows. A mapped
   tile with nonconstant output still contributes all four decoder rows. */
static int initial_transfer(float *packed,const float *init,int nx,float gamma,
          const TileMap *map,FastReceipt *stats,int *single){
    float tile[20*N];
    for(int x=0;x<nx;x+=4){
        const float *base=init+5*x;
        int identical=1;
        for(int i=1;i<N;++i)if(memcmp(base,base+i*nx*5,20*sizeof(float))){identical=0;break;}
        int rows=identical?4:N;
        for(int i=0;i<rows;++i)memcpy(tile+20*i,base+nx*5*i,20*sizeof(float));
        FastReceipt temp={0};
        if(decode(tile,tile,NULL,NULL,NULL,NULL,NULL,4,rows,0,gamma,map,0,&temp))return 1;
        int copies=N/rows;
        stats->visited_tiles+=copies*temp.visited_tiles;
        stats->skipped_tiles+=copies*temp.skipped_tiles;
        stats->linear_tiles+=copies*temp.linear_tiles;
        stats->gas_limits+=copies*temp.gas_limits;
        stats->tracer_limits+=copies*temp.tracer_limits;
        int compact=identical;
        if(compact){
            for(int i=1;i<4;++i)if(memcmp(tile,tile+20*i,20*sizeof(float)))compact=0;
            for(int k=4;k<20;k+=5)if(!(tile[k]<10.f))compact=0;
        }
        single[x/4]=compact;
        if(compact)memcpy(packed+5*x,tile,20*sizeof(float));
        else for(int i=0;i<N;++i)memcpy(packed+5*(x+nx*i),tile+20*(i%rows),20*sizeof(float));
    }
    return 0;
}
