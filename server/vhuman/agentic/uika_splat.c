/* Front-to-back canonical Gaussian compositing. Input rows are sorted by depth.
 * Preserve the tensor renderer's three-sigma tile selection. */
#include <math.h>
#include <stddef.h>

void uika_splat(const float *rows, size_t count, int size, float *output) {
    for (size_t i = 0; i < count; ++i) {
        const float *g = rows + 13*i;
        if (!(g[10] > 0.f && g[6] > 0.f)) continue;
        int bounds[4];
        for (int axis = 0; axis < 2; ++axis) {
            const float r = g[11+axis], center = g[axis];
            float lo = 32.f*floorf((center-r)/32.f);
            float hi = 32.f*(1.f+floorf((center+r)/32.f));
            /* Beyond seven sigma a sample is below 3e-11 opacity. */
            lo = fmaxf(lo, floorf(center-2.34f*r));
            hi = fminf(hi, ceilf(center+2.34f*r));
            bounds[axis] = (int)fminf(size, fmaxf(0.f, lo));
            bounds[axis+2] = (int)fmaxf(0.f, fminf(size, hi));
        }
        for (int y = bounds[1]; y < bounds[3]; ++y) {
            float dy = y + .5f - g[1];
            float *p = output + 5*((size_t)y*size + bounds[0]);
            for (int x = bounds[0]; x < bounds[2]; ++x, p += 5) {
                float dx = x + .5f - g[0];
                float q = dx*dx*g[2] + dx*dy*(g[3]+g[4]) + dy*dy*g[5];
                float a = fminf(.99f, g[6]*expf(-.5f*q));
                float w = (1.f-p[4])*a;
                for (int c = 0; c < 4; ++c) p[c] += w*g[7+c];
                p[4] += w;
            }
        }
    }
}
