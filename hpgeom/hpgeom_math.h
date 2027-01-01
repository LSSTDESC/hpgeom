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

#ifndef _HPGEOM_MATH_H
#define _HPGEOM_MATH_H

/*
 * Trigonometric functions that give identical results on all platforms.
 *
 * The functions in libm are different on each system, so they must not be used anywhere in
 * hpgeom, except for the ones that are always exact or correctly rounded: sqrt, fabs, floor,
 * and fmod. The functions here only use those, and +, -, *, and /. They are accurate to
 * about 1-2 units in the last place. See also hpgeom_vectorized.h.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

/* always inline, so that the loops below can be vectorized */
#if defined(_MSC_VER)
#define HPG_INLINE static __forceinline
#else
#define HPG_INLINE static inline __attribute__((always_inline))
#endif

#define HPG_SELECT(c, a, b) ((c) ? (a) : (b))

HPG_INLINE double b2d(uint64_t i) {
    double d;
    memcpy(&d, &i, 8);
    return d;
}

HPG_INLINE uint64_t d2b(double d) {
    uint64_t i;
    memcpy(&i, &d, 8);
    return i;
}

/* Adding this (1.5 * 2^52) leaves the integer part of a double in its lowest bits. */
#define HPG_MAGIC 6755399441055744.0

/* floor(x) for |x| < 2^51; there is no instruction for this before SSE4.1 */
HPG_INLINE double vfloor(double x) {
#if (defined(__x86_64__) && !defined(__SSE4_1__)) || (defined(_MSC_VER) && !defined(__clang__))
    double t = (x + HPG_MAGIC) - HPG_MAGIC;
    return t - HPG_SELECT(t > x, 1.0, 0.0);
#else
    return floor(x);
#endif
}

/*
 * The polynomials are split into parts that can be evaluated at the same time, as that is
 * faster than nesting them. This also determines the rounding.
 */

/* sin and cos of y + e, for |y| <= pi/4 and a small correction e */
HPG_INLINE double sin_poly(double y, double e) {
    double z = y * y, z2 = z * z, v = z * y;
    double p = (8.33333333332248946124e-03 + z * -1.98412698298579493134e-04) +
               z2 * ((2.75573137070700676789e-06 + z * -2.50507602534068634195e-08) +
                     z2 * 1.58969099521155010221e-10);
    return y - ((z * (0.5 * e - v * p) - e) - v * -1.66666666666666324348e-01);
}

HPG_INLINE double cos_poly(double y, double e) {
    double z = y * y, z2 = z * z;
    double p = (4.16666666666666019037e-02 + z * -1.38888888888741095749e-03) +
               z2 * ((2.48015872894767294178e-05 + z * -2.75573143513906633035e-07) +
                     z2 * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11));
    double hz = 0.5 * z, w = 1.0 - hz;
    return w + (((1.0 - w) - hz) + (z2 * p - y * e));
}

/* sin and cos for |x| <= 100 (fdlibm polynomials) */
HPG_INLINE void vsincos(double x, double *s, double *c) {
    /* subtract a multiple of pi/2, in two parts; the first has 33 bits so that n * part is
       exact */
    double t = x * 6.36619772367581382433e-01 + HPG_MAGIC, n = t - HPG_MAGIC;
    uint64_t q = d2b(t);
    double r = x - n * 1.57079632673412561417e+00, w = -n * 6.07710050650619224932e-11,
           y = r + w, e = (r - y) + w;
    double sn = sin_poly(y, e), cs = cos_poly(y, e);
    double a = HPG_SELECT(q & 1, cs, sn), b = HPG_SELECT(q & 1, sn, cs);
    *s = b2d(d2b(a) ^ ((q & 2) << 62));
    *c = b2d(d2b(b) ^ (((q + 1) & 2) << 62));
}

/* atan2 for y >= 0 (fdlibm atan polynomial, one division); not both zero */
HPG_INLINE double vatan2p(double y, double x) {
    double ax = fabs(x), mx = HPG_SELECT(ax > y, ax, y), mn = HPG_SELECT(ax > y, y, ax);
    int big = mn > 0.4142135623730950488 * mx;
    double num = HPG_SELECT(big, mn - mx, mn), den = HPG_SELECT(big, mx + mn, mx),
           t = num / den, z = t * t, w = z * z;
    double w2 = w * w;
    double s1 = (3.33333333333329318027e-01 + w * 1.42857142725034663711e-01) +
                w2 * ((9.09088713343650656196e-02 + w * 6.66107313738753120669e-02) +
                      w2 * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02));
    double s2 = (-1.99999999998764832476e-01 + w * -1.11111104054623557880e-01) +
                w2 * ((-7.69187620504482999495e-02 + w * -5.83357013379057348645e-02) +
                      w2 * -3.65315727442169155270e-02);
    /* result = base +- (t - t*(s1+s2)) with base a multiple of pi/4 */
    double c = t * (z * s1 + w * s2);
    int swap = !(ax > y), neg = x < 0;
    double k = HPG_SELECT(big, 1.0, 0.0);
    double sg = 1.0;
    /* angle a = k*pi/4 + atan(t); swap: pi/2 - a; neg: pi - a */
    k = HPG_SELECT(swap, 2.0 - k, k);
    sg = HPG_SELECT(swap, -sg, sg);
    k = HPG_SELECT(neg, 4.0 - k, k);
    sg = HPG_SELECT(neg, -sg, sg);
    double hi = k * 7.85398163397448278999e-01, lo = k * 3.06161699786838301793e-17;
    t *= sg;
    c *= sg;
    return hi - ((c - lo) - t);
}

/* sqrt(x*x + y*y), without overflow or underflow */
HPG_INLINE double hpg_hypot(double x, double y) {
    double ax = fabs(x), ay = fabs(y), mx = HPG_SELECT(ax > ay, ax, ay);
    /* multiply by a power of 2, which is exact, to bring the larger value close to 1 */
    uint64_t e = d2b(mx) >> 52;
    e = HPG_SELECT(e < 1, 1, e);
    e = HPG_SELECT(e > 2045, 2045, e);
    double scale = b2d((2046 - e) << 52);
    x *= scale;
    y *= scale;
    return sqrt(x * x + y * y) * b2d(e << 52);
}

/* The scalar versions of the libm functions. */

/* The remainder is rarely needed, and some compilers always calculate it if it is inlined. */
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline, unused))
#endif
static double hpg_reduce(double x) {
    return fmod(x, 6.283185307179586476925286766559005768394);
}

static inline void hpg_sincos(double x, double *s, double *c) {
    if (!(fabs(x) <= 100.0)) x = hpg_reduce(x);
    vsincos(x, s, c);
}

/* These are faster than hpg_sincos(), but give identical results: the argument does not have
   to be reduced if it is less than pi/4. */
static inline double hpg_sin(double x) {
    if (fabs(x) < 0.785) return sin_poly(x, 0.0);
    double s, c;
    hpg_sincos(x, &s, &c);
    return s;
}

HPG_INLINE double hpg_cos(double x) {
    if (fabs(x) < 0.785) return cos_poly(x, 0.0);
    double s, c;
    hpg_sincos(x, &s, &c);
    return c;
}

/* This returns 0 if both are zero. */
static inline double hpg_atan2(double y, double x) {
    if (x == 0.0 && y == 0.0) return 0.0;
    double a = vatan2p(fabs(y), x);
    return (y < 0.0) ? -a : a;
}

static inline double hpg_acos(double x) { return vatan2p(sqrt((1.0 - x) * (1.0 + x)), x); }

static inline double hpg_asin(double x) {
    double a = vatan2p(fabs(x), sqrt((1.0 - x) * (1.0 + x)));
    return (x < 0.0) ? -a : a;
}

#endif
