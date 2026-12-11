// Orthographic depth-buffer rasterizer for the structured 3 x 3 x 25 strut mesh.
#include <math.h>
#include <stdint.h>
typedef struct { double x,y,z; } Point;
typedef struct { int w,h; unsigned char *rgb; float *depth; } View;

static void triangle(View v,Point a,Point b,Point c,const uint8_t *color){
    double u=b.x-a.x,t=b.y-a.y,s=c.x-a.x,r=c.y-a.y;
    double det=u*r-t*s;
    if (fabs(det)<1e-8) return;
    int left=fmax(0,ceil(fmin(a.x,fmin(b.x,c.x))));
    int right=fmin(v.w-1,floor(fmax(a.x,fmax(b.x,c.x))));
    int top=fmax(0,ceil(fmin(a.y,fmin(b.y,c.y))));
    int bottom=fmin(v.h-1,floor(fmax(a.y,fmax(b.y,c.y))));
    double nx=t*(c.z-a.z)-r*(b.z-a.z),ny=s*(b.z-a.z)-u*(c.z-a.z);
    double light=(0.76+0.31*copysign(1.,det)*(-.52*nx-.63*ny+.58*det)/sqrt(nx*nx+ny*ny+det*det));
    for(int y=top;y<=bottom;y++)for(int x=left;x<=right;x++){
        double i=((x-a.x)*r-(y-a.y)*s)/det,j=(u*(y-a.y)-t*(x-a.x))/det;
        if(i < -1e-7 || j < -1e-7 || i+j>1.0000001) continue;
        int k=y*v.w+x;
        double z=a.z+i*(b.z-a.z)+j*(c.z-a.z);
        if(z>v.depth[k]){
            v.depth[k]=z;
            for(int d=0;d<3;d++)v.rgb[3*k+d]=(uint8_t)fmin(255.,color[d]*light);
        }
    }
}
static void face(View v,Point *p,int a,int b,int c,int d,const uint8_t *color){
    triangle(v,p[a],p[b],p[c],color);
    triangle(v,p[a],p[c],p[d],color);
}
// Draw the idealized junctions and spring graph as schematic solid glyphs.
// z0 and z1 are center elevations at opposite ends of a glyph.
static void bridge(View v,double angle,double x,double y,double z0,double z1,
                   double dx,double dy,double dz,int along_y,const uint8_t *col){
    double s=sin(angle),c=cos(angle),el=.235,scale=v.h/142.;
    Point p[8];
    for(int k=0;k<8;k++){
        double a=x+((k&1)?.5:-.5)*dx, b=y+((k&2)?.5:-.5)*dy;
        double z=((k&(along_y?2:1))?z1:z0)+((k&4)?.5:-.5)*dz-64.5;
        double front=s*a+c*b;
        p[k]=(Point){v.w*.5+scale*(c*a-s*b),v.h*.5+scale*(sin(el)*front-cos(el)*z),scale*(cos(el)*front+sin(el)*z)};
    }
    face(v,p,0,1,3,2,col); face(v,p,4,5,7,6,col);
    face(v,p,0,1,5,4,col); face(v,p,2,3,7,6,col);
    face(v,p,0,2,6,4,col); face(v,p,1,3,7,5,col);
}

static void junctions(View v,double angle,const double *xyz,const double *heights){
    const uint8_t cap[]={104,131,160},link[]={67,90,125};
    for(int i=0;i<500;i++){
        int tier=i/50,col=(i/10)%5,row=i%10;
        double x=9*(col-2),y=3*row-13.5;
        if(tier==0) bridge(v,angle,x,y,-.35,-.35,8.1,1.15,.7,0,cap);
        if(tier==9){
            double top=117+heights[i]+xyz[3*(225*i+24)+2]+.35;
            bridge(v,angle,x,y,top,top,8.1,1.15,.7,0,cap);
        }
        if(!tier) continue;
        // The 1 mm spacer spans the lower tier's top and this tier's bottom.
        double z=13*tier+heights[i]-.5;
        bridge(v,angle,x,y,z,z,8.1,1.15,1.,0,cap);
        if(col<4) bridge(v,angle,x+4.5,y,z,z+heights[i+10]-heights[i],1.,.6,.55,0,link);
        if(row<9) bridge(v,angle,x,y+1.5,z,z+heights[i+1]-heights[i],.65,1.95,.55,1,link);
    }
}

void render(int w,int h,unsigned char *rgb,float *depth,const double *xyz,
            const double *heights,const uint8_t *colors,double angle){
    View v={w,h,rgb,depth};
    junctions(v,angle,xyz,heights);
    double s=sin(angle),c=cos(angle),el=.235,scale=h/142.;
    for(int i=0;i<500;i++)for(int sign=-1;sign<=1;sign+=2){
        Point p[225];
        for(int k=0;k<225;k++){
            const double *a=xyz+3*(i*225+k);
            double x=sign*a[0]+9*((i/10)%5-2),y=a[1]+3*(i%10)-14;
            double z=a[2]+13*(i/50)+heights[i]-64.5;
            double front=s*x+c*y;
            p[k]=(Point){w*.5+scale*(c*x-s*y),h*.5+scale*(sin(el)*front-cos(el)*z),scale*(cos(el)*front+sin(el)*z)};
        }
        const uint8_t *col=colors+3*i;
        for(int d=0;d<2;d++)for(int j=0;j<2;j++){
            for(int k=0;k<24;k++){
                int a=d*150+j*25+k;
                face(v,p,a,a+25,a+26,a+1,col);
                a=d*50+j*75+k;
                face(v,p,a,a+75,a+76,a+1,col);
            }
            for(int k=0;k<2;k++){
                int a=d*24+j*75+k*25;
                face(v,p,a,a+25,a+100,a+75,col);
            }
        }
    }
}

// The solid variant draws only actual exterior faces of the assembled mesh.
#include <stdlib.h>
int surface(int w,int h,unsigned char *rgb,float *depth,const double *xyz,
            int n,const int32_t *faces,const int32_t *owners,int nf,
            const uint8_t *colors,double angle){
    View v={w,h,rgb,depth};
    Point *p=malloc(sizeof(*p)*(size_t)n);
    if(!p) return 1;
    double s=sin(angle),c=cos(angle),el=.235,scale=h/142.;
    for(int k=0;k<n;k++){
        double x=xyz[3*k]-18,y=xyz[3*k+1]-14,z=xyz[3*k+2]-64.5;
        double front=s*x+c*y;
        p[k]=(Point){w*.5+scale*(c*x-s*y),h*.5+scale*(sin(el)*front-cos(el)*z),scale*(cos(el)*front+sin(el)*z)};
    }
    for(int k=0;k<nf;k++){
        const int32_t *a=faces+4*k;
        face(v,p,a[0],a[1],a[2],a[3],colors+3*owners[k]);
    }
    free(p);
    return 0;
}
