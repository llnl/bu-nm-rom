/* Mixed-precision stage solver for the frozen 4×4 rank-68 projections. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "flux_v1.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct {
    double hllc,total,guarded,gas_limits,tracer_limits,retries;
    double min_dt,max_dt,steps,peak_conservation;
    double skipped_tiles,linear_tiles,visited_tiles;
    double rhs_seconds,decode_seconds,gas_seconds;
} FastReceipt;

typedef struct {
    float test[4][80], lift[4][80], input[4][80], output[4][4];
    float bias[4], centered_bias[4], tangent[80], tangent_lift[4];
    float quiet, linear, tracer_slack;
    int nh, compensate;
} TileMap;

static double wall_clock(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (double)ts.tv_sec+1e-9*ts.tv_nsec;
}

static inline float dot80(const float *a,const float *b) {
#if defined(__aarch64__)
    float32x4_t accum[4]={vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0)};
    for (int i=0;i<80;i+=16) {
        accum[0]=vfmaq_f32(accum[0],vld1q_f32(a+i),vld1q_f32(b+i));
        accum[1]=vfmaq_f32(accum[1],vld1q_f32(a+i+4),vld1q_f32(b+i+4));
        accum[2]=vfmaq_f32(accum[2],vld1q_f32(a+i+8),vld1q_f32(b+i+8));
        accum[3]=vfmaq_f32(accum[3],vld1q_f32(a+i+12),vld1q_f32(b+i+12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(accum[0],accum[1]),vaddq_f32(accum[2],accum[3])));
#else
    float total=0.f;
    for (int i=0;i<80;++i) total+=a[i]*b[i];
    return total;
#endif
}

static inline float rational32(float a) { return .5f*(a+a/(1.f+a*a)); }

static inline float pressure32(const float *q,float gamma) {
    return (gamma-1.f)*(q[3]-.5f*(q[1]*q[1]+q[2]*q[2])/q[0]);
}

static inline void cell_means(const float *work,float *mean) {
    for (int v=0;v<5;++v) {
        double sum=0.;
        for (int k=v;k<80;k+=5) sum+=work[k];
        mean[v]=(float)(sum/16.);
    }
}

static int repair(float *work,float gamma,float slack,int gas_bad,int tracer_bad,FastReceipt *stats) {
    const float eps=1e-8f;
    float mean[5];
    cell_means(work,mean);
    const float bound=slack*fmaxf(1.f,mean[0]);
    if (!(mean[0]>eps) || !(pressure32(mean,gamma)>eps) ||
        mean[4]<-bound || mean[4]>mean[0]+bound) return 1;
    if (gas_bad) {
        ++stats->gas_limits;
        float theta=1.f;
        for (int k=0;k<80;k+=5) {
            if (work[k]<eps) theta=fminf(theta,(mean[0]-eps)/(mean[0]-work[k])*(1.f-2e-6f));
        }
        for (int k=0;k<80;k+=5) {
            float q[4];
            for (int v=0;v<4;++v) q[v]=mean[v]+theta*(work[k+v]-mean[v]);
            if (pressure32(q,gamma)>eps) continue;
            float lo=0.f,hi=theta;
            for (int it=0;it<24;++it) {
                float mid=.5f*(lo+hi);
                for (int v=0;v<4;++v) q[v]=mean[v]+mid*(work[k+v]-mean[v]);
                if (pressure32(q,gamma)>eps) lo=mid; else hi=mid;
            }
            theta=lo;
        }
        for (int k=0;k<80;k+=5) {
            for (int v=0;v<4;++v) work[k+v]=mean[v]+theta*(work[k+v]-mean[v]);
            tracer_bad |= work[k+4]>work[k]+bound;
        }
    }
    if (tracer_bad) {
        ++stats->tracer_limits;
        const float fraction=mean[4]/mean[0];
        float theta=1.f;
        for (int k=0;k<80;k+=5) {
            float base=fraction*work[k], delta=work[k+4]-base;
            if (work[k+4]<0.f) theta=fminf(theta,-base/delta);
            else if (work[k+4]>work[k]) theta=fminf(theta,(work[k]-base)/delta);
        }
        theta=fmaxf(0.f,theta)*(1.f-2e-6f);
        for (int k=0;k<80;k+=5) {
            float base=fraction*work[k];
            work[k+4]=base+theta*(work[k+4]-base);
        }
    }
    return 0;
}

static inline __attribute__((always_inline)) int decode4(
    float *dest, const float *state, const float *mid, const float *rate,
    float *next_low,const float *state_low,const float *mid_low,
    int nx,int ny,float dt,float gamma,const TileMap *map,int nh,int stage,int compensate,FastReceipt *stats) {
    float work[80],centered[80],anchor[20],local_low[80];
    size_t skipped=0,linear=0,visited=0;
    for (int y=0;y<ny;y+=4) {
        for (int x=0;x<nx;x+=4) {
            for (int row=0;row<4;++row) {
                size_t start=((size_t)(y+row)*nx+x)*5;
                float *out=work+row*20;
                if (stage==0) memcpy(out,state+start,20*sizeof(float));
                else if (compensate) {
                    for (int k=0;k<20;++k) {
                        size_t i=start+k;
                        double a=(double)state[i]+state_low[i], inc=(double)dt*rate[i];
                        double value=stage==1 ? a+inc : a+.5*((double)mid[i]+mid_low[i]-a+inc);
                        out[k]=(float)value;
                        local_low[row*20+k]=(float)(value-(double)out[k]);
                    }
                } else {
#if defined(__aarch64__)
                    float32x4_t step=vdupq_n_f32(dt);
                    for (int k=0;k<20;k+=4) {
                        size_t i=start+k;
                        float32x4_t a=vld1q_f32(state+i),r=vld1q_f32(rate+i);
                        if (stage==1) vst1q_f32(out+k,vfmaq_f32(a,step,r));
                        else {
                            float32x4_t delta=vsubq_f32(vld1q_f32(mid+i),a);
                            vst1q_f32(out+k,vfmaq_n_f32(a,vfmaq_f32(delta,step,r),.5f));
                        }
                    }
#else
                    for (int k=0;k<20;++k) {
                        size_t i=start+k;
                        out[k]=stage==1 ? state[i]+dt*rate[i] : state[i]+.5f*(mid[i]-state[i]+dt*rate[i]);
                    }
#endif
                }
            }
            ++visited;
            for (int i=0;i<20;++i) anchor[i]=work[i%5];
            float range=0.f;
#if defined(__aarch64__)
            float32x4_t ext=vdupq_n_f32(0.f);
            for (int row=0;row<80;row+=20) {
                for (int k=0;k<20;k+=4) {
                    float32x4_t diff=vsubq_f32(vld1q_f32(work+row+k),vld1q_f32(anchor+k));
                    vst1q_f32(centered+row+k,diff);
                    ext=vmaxq_f32(ext,vabsq_f32(diff));
                }
            }
            range=vmaxvq_f32(ext);
#else
            for (int k=0;k<80;++k) {
                centered[k]=work[k]-anchor[k%20];
                range=fmaxf(range,fabsf(centered[k]));
            }
#endif
            if (range<=map->quiet) ++skipped;
            else {
                float coeff[4];
                for (int j=0;j<4;++j) coeff[j]=dot80(map->test[j],centered);
                if (nh==4) {
                    if (range<=map->linear) {
                        ++linear;
                        float v=dot80(map->tangent,centered);
                        for (int j=0;j<4;++j) coeff[j]+=map->tangent_lift[j]*v;
                    } else {
                        for (int h=0;h<4;++h) {
                            float z=dot80(map->input[h],centered);
                            float hidden=rational32(map->bias[h]+z)-map->centered_bias[h];
                            for (int j=0;j<4;++j) coeff[j]+=map->output[h][j]*hidden;
                        }
                    }
                }
                for (int k=0;k<80;++k) {
                    float v=coeff[0]*map->lift[0][k]+coeff[1]*map->lift[1][k]+
                            coeff[2]*map->lift[2][k]+coeff[3]*map->lift[3][k];
                    if (compensate && stage!=0) {
                        double value=(double)work[k]+local_low[k]+v;
                        work[k]=(float)value;
                        local_low[k]=(float)(value-work[k]);
                    } else work[k]+=v;
                }
            }
            int gas_bad=0,tracer_bad=0;
            for (int k=0;k<80;k+=5) {
                const float a=work[k],u=work[k+1],v=work[k+2],e=work[k+3],q=work[k+4];
                gas_bad |= !(a>1e-8f && a*(e-4e-8f)>.5f*(u*u+v*v));
                tracer_bad |= q < -map->tracer_slack || q>a+map->tracer_slack;
            }
            if ((gas_bad || tracer_bad) && repair(work,gamma,map->tracer_slack,gas_bad,tracer_bad,stats)) return 1;
            for (int row=0;row<4;++row) {
                size_t start=((size_t)(y+row)*nx+x)*5;
                memcpy(dest+start,work+20*row,20*sizeof(float));
                if (compensate) {
                    if (stage==0 || gas_bad || tracer_bad) memset(next_low+start,0,20*sizeof(float));
                    else memcpy(next_low+start,local_low+20*row,20*sizeof(float));
                }
            }
        }
    }
    stats->skipped_tiles+=skipped;
    stats->linear_tiles+=linear;
    stats->visited_tiles+=visited;
    return 0;
}

#define STAGE_CALL(s) (map->compensate ? (map->nh ? decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,4,s,1,stats) : decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,0,s,1,stats)) : (map->nh ? decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,4,s,0,stats) : decode4(dest,state,mid,rate,next_low,state_low,mid_low,nx,ny,dt,gamma,map,0,s,0,stats)))

static int decode(float *dest,const float *state,const float *mid,const float *rate,
                  float *next_low,const float *state_low,const float *mid_low,
                  int nx,int ny,float dt,float gamma,const TileMap *map,int stage,FastReceipt *stats) {
    if (stage==1) return STAGE_CALL(1);
    if (stage==2) return STAGE_CALL(2);
    return STAGE_CALL(0);
}

static inline double gas_cache(const float *q,RmiGasF *g,size_t cells,float gamma,
                               double dx,double dy,RmiGasF inlet,int waves) {
    float x=0.f,y=0.f;
    if (rmi_prepare_gas_f(gamma,q,g,cells,waves ? &x:NULL,waves ? &y:NULL)) return NAN;
    x=fmaxf(x,fabsf(inlet.u)+inlet.a);
    y=fmaxf(y,fabsf(inlet.v)+inlet.a);
    return (double)x/dx+(double)y/dy;
}

int rmi_float_solve(int nx,int ny,double dx,double dy,double gamma,double cfl,
        const float *initial,const float *inflow,int frames,const double *times,
        const TileMap *map,int mode,float tolerance,float *output,double *budgets,
        double *steps,int maxsteps,FastReceipt *stats) {
    size_t cells=(size_t)nx*ny,dim=5*cells;
    if (nx<4 || ny<4 || nx%4 || ny%4) return 9;
    float *memory=malloc((4+3*map->compensate)*dim*sizeof(float));
    RmiGasF *g=malloc(cells*sizeof(*g)),inlet;
    if (!memory || !g) {free(memory);free(g);return 1;}
    float *state=memory,*mid=state+dim,*next=mid+dim,*rate=next+dim;
    float *state_low=rate+dim,*mid_low=state_low+(map->compensate?dim:0),
          *next_low=mid_low+(map->compensate?dim:0);
    memset(stats,0,sizeof(*stats));
    stats->min_dt=INFINITY;
    int rc=0,it=0;
    double t=0.,integral[5]={0},start[5]={0},area=dx*dy;
    if (rmi_gas_f((float)gamma,inflow,&inlet) ||
        decode(state,initial,NULL,NULL,state_low,NULL,NULL,nx,ny,0.f,(float)gamma,map,0,stats)) {
        rc=2;goto done;
    }
    for (size_t k=0;k<dim;++k) start[k%5]+=initial[k];
    double wave=gas_cache(state,g,cells,(float)gamma,dx,dy,inlet,1);
    for (int frame=0;frame<frames;++frame) {
        const double stop=times[frame];
        while (stop-t>1e-14) {
            if (it>=maxsteps || !isfinite(wave) || wave<=0.) {rc=3;goto done;}
            double dt=fmin(cfl/wave,stop-t);
            double first[5],second[5];
            int attempt;
            for (attempt=0;attempt<13;++attempt) {
                if (attempt) wave=gas_cache(state,g,cells,(float)gamma,dx,dy,inlet,1);
                if (!isfinite(wave)) break;
                size_t calls=0;
                double when=wall_clock();
                rmi_rhs_f(state,g,nx,ny,(float)dx,(float)dy,inflow,inlet,rate,first,mode,tolerance,&calls);
                stats->rhs_seconds+=wall_clock()-when;
                stats->hllc+=calls;stats->total+=(size_t)ny*(2*nx-1);
                when=wall_clock();
                const int bad1=decode(mid,state,NULL,rate,mid_low,state_low,NULL,nx,ny,(float)dt,
                                     (float)gamma,map,1,stats);
                stats->decode_seconds+=wall_clock()-when;
                if (!bad1) {
                    when=wall_clock();
                    double midwave=gas_cache(mid,g,cells,(float)gamma,dx,dy,inlet,0);
                    stats->gas_seconds+=wall_clock()-when;
                    if (isfinite(midwave)) {
                        calls=0;
                        when=wall_clock();
                        rmi_rhs_f(mid,g,nx,ny,(float)dx,(float)dy,inflow,inlet,rate,second,mode,tolerance,&calls);
                        stats->rhs_seconds+=wall_clock()-when;
                        stats->hllc+=calls;stats->total+=(size_t)ny*(2*nx-1);
                        when=wall_clock();
                        const int bad2=decode(next,state,mid,rate,next_low,state_low,mid_low,nx,ny,(float)dt,
                                             (float)gamma,map,2,stats);
                        stats->decode_seconds+=wall_clock()-when;
                        if (!bad2) {
                            when=wall_clock();
                            wave=gas_cache(next,g,cells,(float)gamma,dx,dy,inlet,1);
                            stats->gas_seconds+=wall_clock()-when;
                            if (isfinite(wave)) break;
                        }
                    }
                }
                ++stats->retries;
                dt*=.5;
            }
            if (attempt==13 || !isfinite(wave) || !(dt>0.) || t+dt==t) {rc=4;goto done;}
            float *tmp=state;state=next;next=tmp;
            if (map->compensate) {tmp=state_low;state_low=next_low;next_low=tmp;}
            for (int k=0;k<5;++k) integral[k]+=.5*dt*(first[k]+second[k]);
            t+=dt;steps[it++]=dt;stats->steps=it;
            stats->min_dt=fmin(stats->min_dt,dt);stats->max_dt=fmax(stats->max_dt,dt);
        }
        t=stop;
        double finish[5]={0};
        for (size_t k=0;k<dim;++k) {
            double u=state[k];
            if (map->compensate) u+=state_low[k];
            finish[k%5]+=u;
            output[(size_t)frame*dim+k]=(float)u;
        }
        for (int v=0;v<5;++v) {
            double err=area*(finish[v]-start[v])-integral[v];
            budgets[5*frame+v]=err;
            stats->peak_conservation=fmax(stats->peak_conservation,fabs(err));
        }
    }
done:
    free(g);
    free(memory);
    return rc;
}
