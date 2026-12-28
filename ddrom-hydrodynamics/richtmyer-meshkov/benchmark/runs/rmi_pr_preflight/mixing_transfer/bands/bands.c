/* Dense reconstruction of the twelve donor-trained phase bands. */
#include "band_solver.c"
#define SCHEDULE 2
enum { row_len=768*5, row_bytes=row_len*4 };
#include "quartets.h"

void materialize(float *restrict out, const float *restrict compact, int frames)
{
    const int dim=N*row_len;
    memcpy(out,compact,N*row_bytes);
    memcpy(out+dim,compact,N*row_bytes);
    for (int t=1;t<frames;++t) {
        Fan f;
        memcpy(&f,compact+dim+(t-1)*row_len,sizeof(f));
        int shifts[12];
        f.w = layouts(&f, shifts);
        float *frame=out+t*2*dim;
        _Alignas(128) float row[row_len];
        for (int j=0;j<12;++j) {
            row_fan(&f,row,shifts[j]);
            int top=4*j, bottom=92-4*j;
            quartet(frame+top*row_len,row);
            quartet(frame+bottom*row_len,row);
            quartet(frame+(N+top)*row_len,row);
            quartet(frame+(N+bottom)*row_len,row);
        }
    }
}
