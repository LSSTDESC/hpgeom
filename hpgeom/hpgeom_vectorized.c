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
 * These are written as branch-free loops in plain C, so that the compiler can vectorize them
 * for whichever instruction set is enabled. Both sides of each branch of the scalar code in
 * healpix_geom.c are computed, and the right one is selected. See hpgeom_vectorized.h for what
 * is allowed here, so that the results do not depend on the compiler or the cpu.
 */

#include "hpgeom_vectorized.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

#include "healpix_geom.h"
#include "hpgeom_math.h"

#ifndef HPG_KERNELS
#define HPG_KERNELS baseline
#endif
#define HPG_CONCAT_(a, b) a##b
#define HPG_CONCAT(a, b) HPG_CONCAT_(a, b)
#define HPG_STRING_(a) #a
#define HPG_STRING(a) HPG_STRING_(a)

#define AI HPG_INLINE
#define SEL HPG_SELECT
#ifdef _MSC_VER
#define R __restrict
#else
#define R restrict
#endif

/* The product of two integers in [0, 2^32); 64-bit multiplies are slow or missing in SIMD. */
#define M32(a, b) ((int64_t)((uint64_t)(uint32_t)(a) * (uint32_t)(b)))

/* int64<->double for |values| < 2^51; x86 only has instructions for these with AVX512DQ */
#if (defined(__x86_64__) && !defined(__AVX512DQ__)) || \
    (defined(_MSC_VER) && !defined(__clang__))
AI int64_t ftoi(double x) { return (int64_t)(d2b(vfloor(x) + HPG_MAGIC) - d2b(HPG_MAGIC)); }
AI double itof(int64_t i) { return b2d((uint64_t)i + d2b(HPG_MAGIC)) - HPG_MAGIC; }
/* and for any value in [0, 2^63): only the last addition is rounded */
AI double itof_big(int64_t i) {
    return itof((int64_t)((uint64_t)i >> 32)) * 4294967296.0 + itof(i & 0xffffffffll);
}
#else
AI int64_t ftoi(double x) { return (int64_t)x; }
AI double itof(int64_t i) { return (double)i; }
AI double itof_big(int64_t i) { return (double)i; }
#endif

/* The integer square root. */
AI int64_t visqrt(int64_t i) {
    int64_t s = ftoi(sqrt(itof_big(i) + 0.5));
    s -= SEL(M32(s, s) > i, 1, 0);
    return s + SEL(M32(s + 1, s + 1) <= i, 1, 0);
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

/* Shift of a non-negative integer; AVX2 does not have arithmetic shifts of int64. */
AI int64_t shr(int64_t v, int s) { return (int64_t)((uint64_t)v >> s); }

AI int64_t xyf_to_nest(int order, int64_t ix, int64_t iy, int64_t f) {
    return (int64_t)(((uint64_t)f << (2 * order)) + vspread(ix) + (vspread(iy) << 1));
}

/* Nest pixel from z, sin(theta) and tt = phi/(pi/2) in [0,4] */
AI int64_t loc_to_nest(double ns, int64_t nside, int order, double z, double sth, double tt) {
    tt = SEL(tt >= 4.0, tt - 4.0, tt);
    double za = fabs(z);
    int64_t eq = za <= HPG_TWOTHIRD, north = z >= 0;
    double t1 = ns * (0.5 + tt), t2 = ns * (z * 0.75);
    double ft = vfloor(tt), tp = tt - ft, tmp = ns * sth * sqrt(3.0 / (1.0 + za));
    int64_t jp = ftoi(SEL(eq, t1 - t2, tp * tmp)),
            jm = ftoi(SEL(eq, t1 + t2, (1.0 - tp) * tmp)), m = nside - 1;
    int64_t ifp = shr(jp, order), ifm = shr(jm, order), fix = (ifp > 4) | (ifm > 4);
    ifp -= 4 * fix;
    ifm -= 4 * fix;
    int64_t fe = SEL(ifp == ifm, ifp | 4, SEL(ifp < ifm, ifp, ifm + 8));
    int64_t pp = SEL(jp > m, m, jp), pm = SEL(jm > m, m, jm), nt = ftoi(ft);
    int64_t ix = SEL(eq, jm & m, SEL(north, m - pm, pp)),
            iy = SEL(eq, m - (jp & m), SEL(north, m - pp, pm));
    int64_t f = SEL(eq, fe, SEL(north, nt, nt + 8));
    return xyf_to_nest(order, ix, iy, f);
}

/* As above, for the ring pixel, for any nside */
AI int64_t loc_to_ring(double ns, int64_t nside, double z, double sth, double tt) {
    tt = SEL(tt >= 4.0, tt - 4.0, tt);
    double za = fabs(z);
    int64_t eq = za <= HPG_TWOTHIRD, north = z > 0;
    double t1 = ns * (0.5 + tt), t2 = ns * z * 0.75, tp = tt - vfloor(tt),
           tmp = ns * sth * sqrt(3.0 / (1.0 + za));
    int64_t jp = ftoi(SEL(eq, t1 - t2, tp * tmp)),
            jm = ftoi(SEL(eq, t1 + t2, (1.0 - tp) * tmp));
    int64_t nl4 = 4 * nside, ir = nside + 1 + jp - jm, ks = 1 - (ir & 1);
    int64_t ip = shr(jp + jm - nside + ks + 1 + 2 * nl4, 1);
    ip -= nl4;
    ip += SEL(ip < 0, nl4, 0);
    ip -= SEL(ip >= nl4, nl4, 0);
    int64_t e = 2 * nside * (nside - 1) + M32(ir - 1, nl4) + ip;
    int64_t r = jp + jm + 1, ip2 = ftoi(tt * itof(r));
    int64_t pol =
        SEL(north, 2 * M32(r, r - 1) + ip2, 12 * nside * nside - 2 * M32(r, r + 1) + ip2);
    return SEL(eq, e, pol);
}

/*
 * The position of a pixel on its ring.  The center of the pixel is at phi = t * (pi/4) / nr.
 * These integers are the same for the nest and ring pixel numbers of any given pixel, and so
 * are its coordinates.
 */
typedef struct ring_loc {
    int64_t north, south; /* in one of the polar caps? */
    int64_t ring;         /* number of the ring, counted from the north pole */
    int64_t nr;           /* a quarter of the pixels in the ring */
    int64_t t;
} ring_loc;

AI ring_loc nest_to_loc(int64_t nside, int order, int64_t pix) {
    int64_t f = shr(pix, 2 * order), p = pix & (nside * nside - 1), ix = vcompress(p),
            iy = vcompress((uint64_t)p >> 1);
    int64_t g = f >> 2, jr = ((2 + g) << order) - ix - iy - 1, jpll = 2 * (f & 3) + (g != 1);
    int64_t n = jr < nside, s = jr > 3 * nside;
    int64_t nr = SEL(n, jr, SEL(s, 4 * nside - jr, nside));
    int64_t t = M32(jpll, nr) + ix - iy;
    t += SEL(t < 0, 8 * nr, 0);
    ring_loc loc = {n, s, jr, nr, t};
    return loc;
}

AI ring_loc ring_to_loc(int64_t nside, int order, int pow2, int64_t pix) {
    int64_t npix = 12 * nside * nside, ncap = 2 * nside * (nside - 1), nl4 = 4 * nside;
    int64_t n = pix < ncap, s = pix >= npix - ncap;
    /* polar caps, counting pixels from the closest pole */
    int64_t ic = SEL(s, npix - pix, pix + 1), r = shr(1 + visqrt(2 * ic - 1), 1);
    int64_t pos = ic - 2 * M32(r, r - 1), iphi = SEL(s, 4 * r + 1 - pos, pos);
    /* equatorial region */
    int64_t ip = pix - ncap, q, rem;
    if (pow2) {
        q = shr(ip, order + 2);
        rem = ip & (nl4 - 1);
    } else {
        ip = SEL(n | s, 0, ip);
        q = ftoi(itof_big(ip) / itof(nl4));
        rem = ip - M32(q, nl4);
        int64_t lo = SEL(rem < 0, 1, 0), hi = SEL(rem >= nl4, 1, 0);
        q += hi - lo;
        rem += SEL(rem < 0, nl4, 0) - SEL(rem >= nl4, nl4, 0);
    }
    int64_t ring = q + nside, te = 2 * rem + 1 - ((ring + nside) & 1);
    ring_loc loc = {n, s, SEL(n, r, SEL(s, nl4 - r, ring)), SEL(n | s, r, nside),
                    SEL(n | s, 2 * iphi - 1, te)};
    return loc;
}

/* f1 and f2 are as in healpix_info */
AI void loc_to_zsphi(int64_t nside, double f1, double f2, const ring_loc *loc, double *z,
                     double *sth, double *phi) {
    int64_t cap = loc->north | loc->south;
    double dn = itof(loc->nr), tmp = dn * dn * f2, ze = itof(2 * nside - loc->ring) * f1;
    *z = SEL(loc->north, 1.0 - tmp, SEL(loc->south, tmp - 1.0, ze));
    *sth = sqrt(SEL(cap, tmp * (2.0 - tmp), (1.0 - ze) * (1.0 + ze)));
    *phi = (0.5 * HPG_HALFPI * itof(loc->t)) / dn;
}

AI int64_t loc_to_ring_pixel(int64_t nside, const ring_loc *loc) {
    int64_t nr = loc->nr, cap = loc->north | loc->south;
    int64_t ks = SEL(cap, 0, (loc->ring - nside) & 1);
    int64_t before = SEL(loc->north, 2 * M32(nr, nr - 1),
                         SEL(loc->south, 12 * nside * nside - 2 * M32(nr, nr + 1),
                             2 * nside * (nside - 1) + M32(loc->ring - nside, 4 * nside)));
    return before + shr(loc->t + 1 + ks, 1) - 1;
}

#ifdef __AVX2__
AI int64_t loc_to_nest_pixel(int64_t nside, int order, const ring_loc *loc) {
    int64_t nr = loc->nr, cap = loc->north | loc->south;
    int64_t ks = SEL(cap, 0, (loc->ring - nside) & 1);
    int64_t i = shr(loc->t + 1 + ks, 1) - 1; /* position in the ring, from 0 */
    /* the face */
    int64_t fc = SEL(i >= nr, 1, 0) + SEL(i >= 2 * nr, 1, 0) + SEL(i >= 3 * nr, 1, 0);
    int64_t j = loc->ring - nside;
    int64_t ifm = shr(SEL(cap, 0, i - shr(j + 1, 1) + nside), order),
            ifp = shr(SEL(cap, 0, i - shr(2 * nside + 1 - j, 1) + nside), order);
    int64_t fe = SEL(ifp == ifm, ifp | 4, SEL(ifp < ifm, ifp, ifm + 8));
    int64_t f = SEL(loc->north, fc, SEL(loc->south, fc + 8, fe));
    int64_t g = f >> 2, jpll = 2 * (f & 3) + (g != 1);
    /* the position in the face */
    int64_t irt = loc->ring - ((2 + g) << order) + 1;
    int64_t ipt = loc->t - M32(jpll, nr);
    ipt -= SEL(ipt >= 2 * nside, 8 * nside, 0);
    return xyf_to_nest(order, shr(ipt - irt, 1), shr(-ipt - irt, 1), f);
}
#endif

static int check_angles(int units, const double *a, const double *b, int n) {
    int64_t bad = 0, wrap = 0;
    if (units == ANGLE_THETAPHI) {
        for (int i = 0; i < n; i++) {
            bad |= !((fabs(b[i]) <= DBL_MAX) & (a[i] >= 0.0) & (a[i] <= HPG_PI));
            wrap |= !(fabs(b[i]) <= 4.0 * HPG_PI);
        }
    } else {
        double scale = (units == ANGLE_LONLAT_DEG) ? HPG_D2R : 1.0;
        double limit = (units == ANGLE_LONLAT_DEG) ? 720.0 : 4.0 * HPG_PI;
        for (int i = 0; i < n; i++) {
            double t = b[i] * scale;
            bad |= !((fabs(a[i]) <= DBL_MAX) & (t >= -HPG_HALFPI) & (t <= HPG_HALFPI));
            wrap |= !(fabs(a[i]) <= limit);
        }
    }
    return (bad ? ANGLE_BAD : 0) | (wrap ? ANGLE_WRAP : 0);
}

static int check_pixels(const int64_t *p, int64_t np, int n) {
    int64_t bad = 0;
    for (int i = 0; i < n; i++) bad |= ((uint64_t)p[i] >= (uint64_t)np);
    return !bad;
}

static int check_vectors(const double *x, const double *y, const double *z, int n) {
    int64_t bad = 0;
    for (int i = 0; i < n; i++) {
        double r = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        bad |= !((r >= DBL_MIN) & (r <= DBL_MAX));
    }
    return !bad;
}

/* In the loops below the flags are constants, so there is one loop for each combination. */

AI void angle_to_pixel_loop(int64_t nside, int order, const int nest, const int units,
                            const double *R a, const double *R b, int64_t *R p, int n) {
    double ns = (double)nside;
    for (int i = 0; i < n; i++) {
        double s, c, theta, x;
        if (units == ANGLE_LONLAT_DEG) {
            theta = HPG_HALFPI - b[i] * HPG_D2R;
            x = a[i] * HPG_D2R * HPG_INV_HALFPI;
        } else if (units == ANGLE_LONLAT_RAD) {
            theta = HPG_HALFPI - b[i];
            x = a[i] * HPG_INV_HALFPI;
        } else {
            theta = a[i];
            x = b[i] * HPG_INV_HALFPI;
        }
        vsincos(theta, &s, &c);
        x -= 4.0 * vfloor(0.25 * x);
        p[i] = nest ? loc_to_nest(ns, nside, order, c, s, x) : loc_to_ring(ns, nside, c, s, x);
    }
}

static void angle_to_pixel(int64_t nside, int order, int nest, int units, const double *a,
                           const double *b, int64_t *p, int n) {
#define CASE(u)                                              \
    if (nest)                                                \
        angle_to_pixel_loop(nside, order, 1, u, a, b, p, n); \
    else                                                     \
        angle_to_pixel_loop(nside, order, 0, u, a, b, p, n);
    if (units == ANGLE_LONLAT_DEG) {
        CASE(ANGLE_LONLAT_DEG)
    } else if (units == ANGLE_LONLAT_RAD) {
        CASE(ANGLE_LONLAT_RAD)
    } else {
        CASE(ANGLE_THETAPHI)
    }
#undef CASE
}

/* kind is 0 for nest; for ring it is 1 if nside is a power of 2 and otherwise 2 */
AI ring_loc pixel_to_loc(int64_t nside, int order, const int kind, int64_t pix) {
    return (kind == 0) ? nest_to_loc(nside, order, pix)
                       : ring_to_loc(nside, order, kind == 1, pix);
}

AI void pixel_to_angle_loop(int64_t nside, int order, const int kind, const int units,
                            const int64_t *R p, double *R a, double *R b, int n) {
    double ns = (double)nside, f2 = 4. / (12. * ns * ns), f1 = 2 * ns * f2;
    for (int i = 0; i < n; i++) {
        double z, s, phi;
        ring_loc loc = pixel_to_loc(nside, order, kind, p[i]);
        loc_to_zsphi(nside, f1, f2, &loc, &z, &s, &phi);
        double theta = vatan2p(s, z);
        if (units == ANGLE_LONLAT_DEG) {
            a[i] = phi * HPG_R2D;
            b[i] = (HPG_HALFPI - theta) * HPG_R2D;
        } else if (units == ANGLE_LONLAT_RAD) {
            a[i] = phi;
            b[i] = HPG_HALFPI - theta;
        } else {
            a[i] = theta;
            b[i] = phi;
        }
    }
}

static void pixel_to_angle(int64_t nside, int order, int nest, int units, const int64_t *p,
                           double *a, double *b, int n) {
#define CASE(u)                                              \
    if (nest)                                                \
        pixel_to_angle_loop(nside, order, 0, u, p, a, b, n); \
    else if (order >= 0)                                     \
        pixel_to_angle_loop(nside, order, 1, u, p, a, b, n); \
    else                                                     \
        pixel_to_angle_loop(nside, order, 2, u, p, a, b, n);
    if (units == ANGLE_LONLAT_DEG) {
        CASE(ANGLE_LONLAT_DEG)
    } else if (units == ANGLE_LONLAT_RAD) {
        CASE(ANGLE_LONLAT_RAD)
    } else {
        CASE(ANGLE_THETAPHI)
    }
#undef CASE
}

AI void vector_to_pixel_loop(int64_t nside, int order, const int nest, const double *R x,
                             const double *R y, const double *R z, int64_t *R p, int n) {
    double ns = (double)nside;
    for (int i = 0; i < n; i++) {
        double r2 = x[i] * x[i] + y[i] * y[i], xl = 1.0 / sqrt(r2 + z[i] * z[i]),
               phi = vatan2p(fabs(y[i]), x[i]);
        phi = SEL((x[i] == 0) & (y[i] == 0), 0.0, phi);
        double t = phi * HPG_INV_HALFPI;
        t = SEL(y[i] < 0, 4.0 - t, t);
        double nz = z[i] * xl, sth = sqrt(r2) * xl;
        p[i] = nest ? loc_to_nest(ns, nside, order, nz, sth, t)
                    : loc_to_ring(ns, nside, nz, sth, t);
    }
}

static void vector_to_pixel(int64_t nside, int order, int nest, const double *x,
                            const double *y, const double *z, int64_t *p, int n) {
    if (nest)
        vector_to_pixel_loop(nside, order, 1, x, y, z, p, n);
    else
        vector_to_pixel_loop(nside, order, 0, x, y, z, p, n);
}

AI void pixel_to_vector_loop(int64_t nside, int order, const int kind, const int64_t *R p,
                             double *R x, double *R y, double *R zz, int n) {
    double ns = (double)nside, f2 = 4. / (12. * ns * ns), f1 = 2 * ns * f2;
    for (int i = 0; i < n; i++) {
        double z, s, phi, sp, cp;
        ring_loc loc = pixel_to_loc(nside, order, kind, p[i]);
        loc_to_zsphi(nside, f1, f2, &loc, &z, &s, &phi);
        vsincos(phi, &sp, &cp);
        x[i] = s * cp;
        y[i] = s * sp;
        zz[i] = z;
    }
}

static void pixel_to_vector(int64_t nside, int order, int nest, const int64_t *p, double *x,
                            double *y, double *z, int n) {
    if (nest)
        pixel_to_vector_loop(nside, order, 0, p, x, y, z, n);
    else if (order >= 0)
        pixel_to_vector_loop(nside, order, 1, p, x, y, z, n);
    else
        pixel_to_vector_loop(nside, order, 2, p, x, y, z, n);
}

static void angle_to_vector(const double *R theta, const double *R phi, double *R x,
                            double *R y, double *R z, int n) {
    for (int i = 0; i < n; i++) {
        double st, ct, sp, cp;
        vsincos(theta[i], &st, &ct);
        vsincos(phi[i], &sp, &cp);
        x[i] = st * cp;
        y[i] = st * sp;
        z[i] = ct;
    }
}

static void vector_to_angle(const double *R x, const double *R y, const double *R z,
                            double *R theta, double *R phi, int n) {
    for (int i = 0; i < n; i++) {
        double rho = hpg_hypot(x[i], y[i]), p = vatan2p(fabs(y[i]), x[i]);
        int zero = (x[i] == 0) & (y[i] == 0);
        theta[i] = vatan2p(rho, z[i]);
        p = SEL(zero, 0.0, p);
        phi[i] = SEL(y[i] < 0, HPG_TWO_PI - p, p);
    }
}

static void nest_to_ring(int64_t nside, int order, const int64_t *R p, int64_t *R out, int n) {
    for (int i = 0; i < n; i++) {
        ring_loc loc = nest_to_loc(nside, order, p[i]);
        out[i] = loc_to_ring_pixel(nside, &loc);
    }
}

#ifdef __AVX2__
static void ring_to_nest(int64_t nside, int order, const int64_t *R p, int64_t *R out, int n) {
    for (int i = 0; i < n; i++) {
        ring_loc loc = ring_to_loc(nside, order, 1, p[i]);
        out[i] = loc_to_nest_pixel(nside, order, &loc);
    }
}
#else
/* With only 2 values per vector, the scalar code is faster (the results are the same). */
#define ring_to_nest NULL
#endif

/* The zone if the pixel is not outside, its center is inside, and it is completely inside;
   each of these is only used if the previous ones are true. */
AI int64_t get_zone(int some, int center, int all) {
    return SEL(some, SEL(center, SEL(all, 3, 2), 1), 0);
}

static void zone_disks(const zone_disk *disks, int ndisks, const double *R x,
                       const double *R y, const double *R z, int64_t *R zone, int n) {
    /* The smallest differences from the limits for any of the disks. */
    double low[VEC_BLOCK], mid[VEC_BLOCK], high[VEC_BLOCK];
    for (int i = 0; i < n; i++) low[i] = mid[i] = high[i] = 4.0;
    for (int d = 0; d < ndisks; d++) {
        const zone_disk s = disks[d];
        for (int i = 0; i < n; i++) {
            double c = x[i] * s.v[0] + y[i] * s.v[1] + z[i] * s.v[2];
            double a = c - s.outside, b = c - s.center, e = c - s.inside;
            low[i] = SEL(a < low[i], a, low[i]);
            mid[i] = SEL(b < mid[i], b, mid[i]);
            high[i] = SEL(e < high[i], e, high[i]);
        }
    }
    for (int i = 0; i < n; i++) zone[i] = get_zone(low[i] >= 0, mid[i] >= 0, high[i] >= 0);
}

static void zone_small_disk(const zone_disk *disk, const double *R x, const double *R y,
                            const double *R z, int64_t *R zone, int n) {
    const zone_disk s = *disk;
    for (int i = 0; i < n; i++) {
        double dx = x[i] - s.v[0], dy = y[i] - s.v[1], dz = z[i] - s.v[2];
        double c = dx * dx + dy * dy + dz * dz;
        zone[i] = get_zone(c < s.outside, c <= s.center, c < s.inside);
    }
}

/* The angle between unit vectors with this difference, which is accurate for any angle. */
AI double angle_from_chord(double dx, double dy, double dz) {
    double c = dx * dx + dy * dy + dz * dz, d = 4.0 - c;
    return 2.0 * vatan2p(sqrt(c), sqrt(SEL(d > 0, d, 0.0)));
}

static void zone_ellipse_(const zone_ellipse *ellipse, const double *R x, const double *R y,
                          const double *R z, int64_t *R zone, int n) {
    const zone_ellipse s = *ellipse;
    for (int i = 0; i < n; i++) {
        double d = angle_from_chord(x[i] - s.f1[0], y[i] - s.f1[1], z[i] - s.f1[2]) +
                   angle_from_chord(x[i] - s.f2[0], y[i] - s.f2[1], z[i] - s.f2[2]);
        zone[i] = get_zone(d <= s.outside, d < s.center, d <= s.inside);
    }
}

static void zone_box_(const zone_box *box, const double *R x, const double *R y,
                      const double *R z, int64_t *R zone, int n) {
    const zone_box s = *box;
    const double theta0 = s.theta0 - s.epsilon, theta1 = s.theta1 + s.epsilon;
    for (int i = 0; i < n; i++) {
        double cx = s.p[1] * z[i] - s.p[2] * y[i];
        double cy = s.p[2] * x[i] - s.p[0] * z[i];
        double cz = s.p[0] * y[i] - s.p[1] * x[i];
        double theta = vatan2p(sqrt(cx * cx + cy * cy + cz * cz),
                               s.p[0] * x[i] + s.p[1] * y[i] + s.p[2] * z[i]);
        double lo = theta - s.dr, hi = theta + s.dr;
        zone[i] =
            get_zone((hi >= theta0) & (lo <= theta1), (theta >= theta0) & (theta <= theta1),
                     (lo >= theta0) & (hi <= theta1));
    }
    if (s.full_lon) return;

    const double all = s.sindr - s.epsilon, some = -s.sindr - s.epsilon, center = -s.epsilon;
    for (int i = 0; i < n; i++) {
        /* These are the sines of the distances to the meridians, positive on the inner side.
         */
        double a = s.n0[0] * x[i] + s.n0[1] * y[i] + s.n0[2] * z[i];
        double b = -(s.n1[0] * x[i] + s.n1[1] * y[i] + s.n1[2] * z[i]);
        double c = s.m[0] * x[i] + s.m[1] * y[i] + s.m[2] * z[i];
        /* The box is the intersection or the union of two hemispheres. */
        double lower = SEL(a < b, a, b), upper = SEL(a < b, b, a);
        double side = SEL(s.lune_union, upper, lower);
        int close = s.lune_union | (c >= some);
        int64_t zone_phi = get_zone((side >= some) & close, side >= center, side >= all);
        zone[i] = SEL(zone_phi < zone[i], zone_phi, zone[i]);
    }
}

extern const hpg_kernels HPG_CONCAT(hpg_kernels_, HPG_KERNELS);
const hpg_kernels HPG_CONCAT(hpg_kernels_, HPG_KERNELS) = {
    HPG_STRING(HPG_KERNELS),
    check_angles,
    check_pixels,
    check_vectors,
    angle_to_pixel,
    pixel_to_angle,
    vector_to_pixel,
    pixel_to_vector,
    angle_to_vector,
    vector_to_angle,
    nest_to_ring,
    ring_to_nest,
    zone_disks,
    zone_small_disk,
    zone_ellipse_,
    zone_box_,
};
