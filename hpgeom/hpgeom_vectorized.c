/*
 *  Copyright (C) 2022 LSST DESC
 *  Author: Eli Rykoff
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program; if not, write to the Free Software
 *  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 */

/*
 * The polynomials for sin, cos and atan are from fdlibm:
 *
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

/*
 * These are written as branch-free loops in plain C, so that the compiler can vectorize them
 * for whichever instruction set is enabled. Both sides of each branch of the scalar code in
 * healpix_geom.c are computed, and the right one is selected. This file must be compiled with
 * the flags in setup.py: contracting a * b + c elsewhere would change the rounding, and errno
 * handling prevents sqrt() from being vectorized.
 */

#include "hpgeom_vectorized.h"

#if HPG_VECTORIZED

#include <float.h>
#include <math.h>
#include <string.h>

#include "healpix_geom.h"

#define FMA __builtin_fma
/* always inline, so that the loops below can be vectorized */
#define AI static inline __attribute__((always_inline))
#define SEL(c, a, b) ((c) ? (a) : (b))
AI double b2d(uint64_t i) {
    double d;
    memcpy(&d, &i, 8);
    return d;
}

AI uint64_t d2b(double d) {
    uint64_t i;
    memcpy(&i, &d, 8);
    return i;
}

/* int64<->double for |values| < 2^51: works on AVX2, which has no such instructions */
#if defined(__x86_64__) && !defined(__AVX512DQ__)
AI int64_t ftoi(double x) { return (int64_t)(d2b(floor(x) + 0x1.8p52) - d2b(0x1.8p52)); }
AI double itof(int64_t i) { return b2d((uint64_t)i + d2b(0x1.8p52)) - 0x1.8p52; }
#else
AI int64_t ftoi(double x) { return (int64_t)x; }
AI double itof(int64_t i) { return (double)i; }
#endif

/* sin and cos for |x| < ~100 (fdlibm polynomials) */
AI void vsincos(double x, double *s, double *c) {
    double t = x * 0x1.45f306dc9c883p-1 + 0x1.8p52, n = t - 0x1.8p52;
    uint64_t q = d2b(t);
    double r = FMA(-n, 0x1.921fb54442d18p0, x), w0 = -n * 0x1.1a62633145c07p-54, y = r + w0,
           e = (r - y) + w0;
    double z = y * y;
    double ps = FMA(z,
                    FMA(z,
                        FMA(z, FMA(z, 1.58969099521155010221e-10, -2.50507602534068634195e-08),
                            2.75573137070700676789e-06),
                        -1.98412698298579493134e-04),
                    8.33333333332248946124e-03);
    double v = z * y,
           sn = y - ((z * (0.5 * e - v * ps) - e) - v * -1.66666666666666324348e-01);
    double pc =
        z * FMA(z,
                FMA(z,
                    FMA(z,
                        FMA(z, FMA(z, -1.13596475577881948265e-11, 2.08757232129817482790e-09),
                            -2.75573143513906633035e-07),
                        2.48015872894767294178e-05),
                    -1.38888888888741095749e-03),
                4.16666666666666019037e-02);
    double hz = 0.5 * z, w = 1.0 - hz, cs = w + (((1.0 - w) - hz) + (z * pc - y * e));
    double a = SEL(q & 1, cs, sn), b = SEL(q & 1, sn, cs);
    *s = b2d(d2b(a) ^ ((q & 2) << 62));
    *c = b2d(d2b(b) ^ (((q + 1) & 2) << 62));
}

/* atan2 for y >= 0 (fdlibm atan polynomial, one division); not both zero */
AI double vatan2p(double y, double x) {
    double ax = fabs(x), mx = SEL(ax > y, ax, y), mn = SEL(ax > y, y, ax);
    int big = mn > 0.4142135623730950488 * mx;
    double num = SEL(big, mn - mx, mn), den = SEL(big, mx + mn, mx), t = num / den, z = t * t,
           w = z * z;
    double s1 =
        z * FMA(w,
                FMA(w,
                    FMA(w,
                        FMA(w, FMA(w, 1.62858201153657823623e-02, 4.97687799461593236017e-02),
                            6.66107313738753120669e-02),
                        9.09088713343650656196e-02),
                    1.42857142725034663711e-01),
                3.33333333333329318027e-01);
    double s2 =
        w * FMA(w,
                FMA(w,
                    FMA(w, FMA(w, -3.65315727442169155270e-02, -5.83357013379057348645e-02),
                        -7.69187620504482999495e-02),
                    -1.11111104054623557880e-01),
                -1.99999999998764832476e-01);
    /* result = base +- (t - t*(s1+s2)) with base a multiple of pi/4 */
    double c = t * (s1 + s2);
    int swap = !(ax > y), neg = x < 0;
    double k = SEL(big, 1.0, 0.0);
    double sg = 1.0;
    /* angle a = k*pi/4 + atan(t); swap: pi/2 - a; neg: pi - a */
    k = SEL(swap, 2.0 - k, k);
    sg = SEL(swap, -sg, sg);
    k = SEL(neg, 4.0 - k, k);
    sg = SEL(neg, -sg, sg);
    double hi = k * 0x1.921fb54442d18p-1, lo = k * 0x1.1a62633145c07p-55;
    t *= sg;
    c *= sg;
    return hi - ((c - lo) - t);
}

AI uint64_t vspread(uint64_t v) {
    v = (v ^ (v << 16)) & 0x0000ffff0000ffffull;
    v = (v ^ (v << 8)) & 0x00ff00ff00ff00ffull;
    v = (v ^ (v << 4)) & 0x0f0f0f0f0f0f0f0full;
    v = (v ^ (v << 2)) & 0x3333333333333333ull;
    return (v ^ (v << 1)) & 0x5555555555555555ull;
}

AI uint64_t vcompress(uint64_t v) {
    v &= 0x5555555555555555ull;
    v = (v ^ (v >> 1)) & 0x3333333333333333ull;
    v = (v ^ (v >> 2)) & 0x0f0f0f0f0f0f0f0full;
    v = (v ^ (v >> 4)) & 0x00ff00ff00ff00ffull;
    v = (v ^ (v >> 8)) & 0x0000ffff0000ffffull;
    return (v ^ (v >> 16)) & 0xffffffffull;
}

/* pixel from z, sin(theta) and tt = phi/(pi/2) in [0,4] */
AI int64_t vloc2nest(double ns, int64_t nside, int64_t order, double z, double sth,
                     double tt) {
    tt = SEL(tt >= 4.0, tt - 4.0, tt);
    double za = fabs(z);
    int64_t eq = za <= HPG_TWOTHIRD, north = z >= 0;
    double t1 = ns * (0.5 + tt), t2 = ns * (z * 0.75);
    double ft = floor(tt), tp = tt - ft, tmp = ns * sth * sqrt(3.0 / (1.0 + za));
    int64_t jp = ftoi(SEL(eq, t1 - t2, tp * tmp)),
            jm = ftoi(SEL(eq, t1 + t2, (1.0 - tp) * tmp)), m = nside - 1;
    int64_t ifp = jp >> order, ifm = jm >> order, fix = (ifp > 4) | (ifm > 4);
    ifp -= 4 * fix;
    ifm -= 4 * fix;
    int64_t fe = SEL(ifp == ifm, ifp | 4, SEL(ifp < ifm, ifp, ifm + 8));
    int64_t pp = SEL(jp > m, m, jp), pm = SEL(jm > m, m, jm), nt = ftoi(ft);
    int64_t ix = SEL(eq, jm & m, SEL(north, m - pm, pp)),
            iy = SEL(eq, m - (jp & m), SEL(north, m - pp, pm));
    int64_t f = SEL(eq, fe, SEL(north, nt, nt + 8));
    return (int64_t)(((uint64_t)f << (2 * order)) + vspread(ix) + (vspread(iy) << 1));
}

AI int64_t vloc2ring(double ns, int64_t nside, double z, double sth,
                     double tt) { /* power of 2 nside */
    tt = SEL(tt >= 4.0, tt - 4.0, tt);
    double za = fabs(z);
    int64_t eq = za <= HPG_TWOTHIRD, north = z > 0;
    double t1 = ns * (0.5 + tt), t2 = ns * z * 0.75, tp = tt - floor(tt),
           tmp = ns * sth * sqrt(3.0 / (1.0 + za));
    int64_t jp = ftoi(SEL(eq, t1 - t2, tp * tmp)),
            jm = ftoi(SEL(eq, t1 + t2, (1.0 - tp) * tmp));
    int64_t nl4 = 4 * nside, ir = nside + 1 + jp - jm, ks = 1 - (ir & 1);
    int64_t ip = ((jp + jm - nside + ks + 1 + 2 * nl4) >> 1) & (nl4 - 1);
/* 64-bit multiplies are slow or missing in SIMD: ring < 2^30, so use 32x32 */
#define M32(a, b) ((int64_t)((uint64_t)(uint32_t)(a) * (uint32_t)(b)))
    int64_t e = 2 * nside * (nside - 1) + M32(ir - 1, nl4) + ip;
    int64_t r = jp + jm + 1, ip2 = ftoi(tt * itof(r));
    int64_t pol =
        SEL(north, 2 * M32(r, r - 1) + ip2, 12 * nside * nside - 2 * M32(r, r + 1) + ip2);
    return SEL(eq, e, pol);
}

AI void vnest2loc(double ns, int64_t nside, int64_t order, double f1, double f2, int64_t pix,
                  double *z, double *sth, double *phi) {
    int64_t f = pix >> (2 * order), p = pix & (nside * nside - 1), ix = vcompress(p),
            iy = vcompress((uint64_t)p >> 1);
    int64_t g = f >> 2, jr = ((2 + g) << order) - ix - iy - 1, jpll = 2 * (f & 3) + (g != 1);
    int64_t n = jr < nside, s = jr > 3 * nside, nr = SEL(n, jr, SEL(s, 4 * nside - jr, nside));
    double dn = itof(nr), tmp = dn * dn * f2, ze = itof(2 * nside - jr) * f1;
    *z = SEL(n, 1.0 - tmp, SEL(s, tmp - 1.0, ze));
    *sth = sqrt(SEL(n | s, tmp * (2.0 - tmp), (1.0 - ze) * (1.0 + ze)));
    int64_t t = M32(jpll, nr) + ix - iy;
    t += SEL(t < 0, 8 * nr, 0);
    *phi = (0.5 * HPG_HALFPI * itof(t)) / dn;
}

int vec_check_lonlat(const double *l, const double *b, int n) {
    int64_t bad = 0;
    for (int i = 0; i < n; i++) {
        double t = b[i] * HPG_D2R;
        bad |= !((fabs(l[i]) <= 720.0) & (t >= -HPG_HALFPI) & (t <= HPG_HALFPI));
    }
    return !bad;
}

int vec_check_pixels(const int64_t *p, int64_t np, int n) {
    int64_t bad = 0;
    for (int i = 0; i < n; i++) bad |= ((uint64_t)p[i] >= (uint64_t)np);
    return !bad;
}

int vec_check_vectors(const double *x, const double *y, const double *z, int n) {
    int64_t bad = 0;
    for (int i = 0; i < n; i++) {
        double r = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        bad |= !((r >= DBL_MIN) & (r <= DBL_MAX));
    }
    return !bad;
}

#define R restrict
void vec_lonlat_to_nest(int64_t nside, int64_t o, const double *R lon, const double *R lat,
                        int64_t *R p, int n) {
    double ns = nside;
    for (int i = 0; i < n; i++) {
        double s, c;
        vsincos(HPG_HALFPI - lat[i] * HPG_D2R, &s, &c);
        double x = lon[i] * HPG_D2R * HPG_INV_HALFPI;
        x -= 4.0 * floor(0.25 * x);
        p[i] = vloc2nest(ns, nside, o, c, s, x);
    }
}

void vec_lonlat_to_ring(int64_t nside, const double *R lon, const double *R lat, int64_t *R p,
                        int n) {
    double ns = nside;
    for (int i = 0; i < n; i++) {
        double s, c;
        vsincos(HPG_HALFPI - lat[i] * HPG_D2R, &s, &c);
        double x = lon[i] * HPG_D2R * HPG_INV_HALFPI;
        x -= 4.0 * floor(0.25 * x);
        p[i] = vloc2ring(ns, nside, c, s, x);
    }
}

void vec_nest_to_lonlat(int64_t nside, int64_t o, const int64_t *R p, double *R lon,
                        double *R lat, int n) {
    double ns = nside, f2 = 4. / (12. * ns * ns), f1 = 2 * ns * f2;
    for (int i = 0; i < n; i++) {
        double z, s, ph;
        vnest2loc(ns, nside, o, f1, f2, p[i], &z, &s, &ph);
        lon[i] = ph * HPG_R2D;
        lat[i] = (HPG_HALFPI - vatan2p(s, z)) * HPG_R2D;
    }
}

void vec_nest_to_vector(int64_t nside, int64_t o, const int64_t *R p, double *R x, double *R y,
                        double *R zz, int n) {
    double ns = nside, f2 = 4. / (12. * ns * ns), f1 = 2 * ns * f2;
    for (int i = 0; i < n; i++) {
        double z, s, ph, sp, cp;
        vnest2loc(ns, nside, o, f1, f2, p[i], &z, &s, &ph);
        vsincos(ph, &sp, &cp);
        x[i] = s * cp;
        y[i] = s * sp;
        zz[i] = z;
    }
}

void vec_vector_to_nest(int64_t nside, int64_t o, const double *R x, const double *R y,
                        const double *R z, int64_t *R p, int n) {
    double ns = nside;
    for (int i = 0; i < n; i++) {
        double r2 = x[i] * x[i] + y[i] * y[i], xl = 1.0 / sqrt(r2 + z[i] * z[i]),
               ph = vatan2p(fabs(y[i]), x[i]);
        ph = SEL(r2 == 0, 0.0, ph);
        double t = ph * HPG_INV_HALFPI;
        t = SEL(y[i] < 0, 4.0 - t, t);
        p[i] = vloc2nest(ns, nside, o, z[i] * xl, sqrt(r2) * xl, t);
    }
}

#endif /* HPG_VECTORIZED */
