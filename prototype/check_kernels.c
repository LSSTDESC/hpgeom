/*
 * Compare the vectorized kernels with the scalar code. From this directory:
 *
 *   cc -O3 -fno-math-errno -fno-trapping-math -ffp-contract=off $ARCH -c \
 *       ../hpgeom/hpgeom_vectorized.c
 *   cc -O2 $ARCH -o check_kernels check_kernels.c hpgeom_vectorized.o \
 *       ../hpgeom/hpgeom_utils.c ../hpgeom/hpgeom_stack.c -lm
 *   ./check_kernels        # time per element
 *   ./check_kernels acc    # number of pixels that differ, and largest differences
 *
 * ARCH is empty on arm. On x86-64 use "-march=x86-64-v3" for AVX2, or
 * "-march=x86-64-v4 -mprefer-vector-width=512" for AVX-512.
 */
#include <stdio.h>
#include <time.h>
#include "../hpgeom/healpix_geom.c"
#include "../hpgeom/hpgeom_vectorized.h"
#define N 1000000
#define B 256
static double lon[N], lat[N], th[N], ph[N], z[N], a[N], b[N], c[N], d[N], x[N], y[N];
static int64_t p[N], q[N];
static char err[ERR_SIZE];
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
static uint64_t sd = 88172645463325252ULL;
static double u(void) {
    sd ^= sd << 13;
    sd ^= sd >> 7;
    sd ^= sd << 17;
    return (sd >> 11) * 0x1p-53;
}
#define TT(name, code)                             \
    {                                              \
        double bst = 1e30;                         \
        for (int r = 0; r < 25; r++) {             \
            double t = now();                      \
            code;                                  \
            t = now() - t;                         \
            if (t < bst) bst = t;                  \
        }                                          \
        printf("%-44s %6.2f ns\n", name, bst / N); \
    }
#define T(name, body) TT(name, for (int i = 0; i < N; i++) { body; })
#define V(name, call)                          \
    TT(                                        \
        name, for (int i = 0; i < N; i += B) { \
            int m = N - i < B ? N - i : B;     \
            call;                              \
        })
int main(int argc, char **argv) {
    for (int i = 0; i < N; i++) {
        lon[i] = 360 * u();
        z[i] = 2 * u() - 1;
        lat[i] = 90 - acos(z[i]) * 180 / M_PI;
        hpgeom_lonlat_to_thetaphi(lon[i], lat[i], &th[i], &ph[i], true, err);
    }
    if (argc < 2) {
        int64_t ns = 4096;
        healpix_info h = healpix_info_from_nside(ns, NEST),
                     hr = healpix_info_from_nside(ns, RING);
        T("lonlat->nest scalar", double t; double f;
          if (!hpgeom_lonlat_to_thetaphi(lon[i], lat[i], &t, &f, true, err)) return 1;
          p[i] = ang2pix(&h, t, f));
        V("  whole kernel vectorized", vec_lonlat_to_nest(ns, 12, lon + i, lat + i, q + i, m));
        T("lonlat->ring scalar", double t; double f;
          if (!hpgeom_lonlat_to_thetaphi(lon[i], lat[i], &t, &f, true, err)) return 1;
          q[i] = ang2pix(&hr, t, f));
        V("  whole kernel vectorized", vec_lonlat_to_ring(ns, lon + i, lat + i, q + i, m));
        T("nest->lonlat scalar", double t; double f; pix2ang(&h, p[i], &t, &f);
          hpgeom_thetaphi_to_lonlat(t, f, a + i, b + i, true, false, err));
        V("  whole kernel vectorized", vec_nest_to_lonlat(ns, 12, p + i, a + i, b + i, m));
        T("nest->vector scalar", vec3 v = pix2vec(&h, p[i]); x[i] = v.x; y[i] = v.y;
          z[i] = v.z);
        V("  whole kernel vectorized",
          vec_nest_to_vector(ns, 12, p + i, x + i, y + i, z + i, m));
        for (int i = 0; i < N; i++) {
            double s = sin(th[i]);
            x[i] = s * cos(ph[i]);
            y[i] = s * sin(ph[i]);
            z[i] = cos(th[i]);
        }
        T("vector->nest scalar", vec3 v; v.x = x[i]; v.y = y[i]; v.z = z[i];
          q[i] = vec2pix(&h, &v));
        V("  whole kernel vectorized",
          vec_vector_to_nest(ns, 12, x + i, y + i, z + i, q + i, m));
        return 0;
    }
    for (int cap = 0; cap < 2; cap++) {
        if (cap)
            for (int i = 0; i < N; i++) lat[i] = (i & 1 ? 1 : -1) * (90 - pow(10, -7 * u()));
        printf(
            "%s\n order  nest!=scalar ring!=scalar vec!=scalar roundtrip-fail  max diff lat, "
            "lon*cos(lat) (arcsec)  max diff vector\n",
            cap ? "near poles" : "whole sky");
        for (int o = 0; o <= 29; o += (o < 12 ? 4 : o < 28 ? 4 : 1)) {
            int64_t ns = 1LL << o;
            healpix_info h = healpix_info_from_nside(ns, NEST),
                         hr = healpix_info_from_nside(ns, RING);
            long n1 = 0, n2 = 0, n3 = 0, n4 = 0;
            double m1 = 0, m2 = 0, m3 = 0;
            for (int i = 0; i < N; i += B) {
                int m = N - i < B ? N - i : B;
                vec_lonlat_to_nest(ns, o, lon + i, lat + i, q + i, m);
            }
            for (int i = 0; i < N; i++) {
                double t, f;
                hpgeom_lonlat_to_thetaphi(lon[i], lat[i], &t, &f, true, err);
                p[i] = ang2pix(&h, t, f);
                n1 += p[i] != q[i];
            }
            for (int i = 0; i < N; i += B) {
                int m = N - i < B ? N - i : B;
                vec_lonlat_to_ring(ns, lon + i, lat + i, q + i, m);
            }
            for (int i = 0; i < N; i++) {
                double t, f;
                hpgeom_lonlat_to_thetaphi(lon[i], lat[i], &t, &f, true, err);
                n2 += ang2pix(&hr, t, f) != q[i];
            }
            for (int i = 0; i < N; i += B) {
                int m = N - i < B ? N - i : B;
                vec_nest_to_lonlat(ns, o, p + i, a + i, b + i, m);
                vec_nest_to_vector(ns, o, p + i, x + i, y + i, z + i, m);
                vec_lonlat_to_nest(ns, o, a + i, b + i, q + i, m);
            }
            for (int i = 0; i < N; i++) {
                double t, f, l1, b1;
                pix2ang(&h, p[i], &t, &f);
                hpgeom_thetaphi_to_lonlat(t, f, &l1, &b1, true, false, err);
                n4 += q[i] != p[i];
                double e = fabs(b1 - b[i]) * 3600;
                if (e > m1) m1 = e;
                e = fabs(l1 - a[i]) * 3600 * sin(t);
                if (e > m2) m2 = e;
                vec3 v = pix2vec(&h, p[i]);
                e = fabs(v.x - x[i]) + fabs(v.y - y[i]) + fabs(v.z - z[i]);
                if (e > m3) m3 = e;
            }
            for (int i = 0; i < N; i += B) {
                int m = N - i < B ? N - i : B;
                vec_vector_to_nest(ns, o, x + i, y + i, z + i, q + i, m);
            }
            for (int i = 0; i < N; i++) {
                vec3 v = {x[i], y[i], z[i]};
                n3 += vec2pix(&h, &v) != q[i];
            }
            printf("%4d %12ld %12ld %12ld %12ld    %.1e %.1e  %.1e\n", o, n1, n2, n3, n4, m1,
                   m2, m3);
        }
    }
    return 0;
}
