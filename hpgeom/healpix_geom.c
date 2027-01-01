/*
 * This file is modified from Healpix_cxx/healpix_base.cc by
 * Eli Rykoff, Matt Becker, Erin Sheldon.
 * Copyright (C) 2022 LSST DESC
 *
 * This product includes software developed by the
 * LSST DESC (https://www.lsstdesc.org/).
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the LSST License Statement and
 * the GNU General Public License along with this program.  If not,
 * see <http://www.lsstcorp.org/LegalNotices/>.
 */

/*
 *  Original healpix_cxx code:
 *  Copyright (C) 2003-2016 Max-Planck-Society
 *  Author: Martin Reinecke
 */

#include <stdio.h>
#include <stdlib.h>

#include "healpix_geom.h"
#include "hpgeom_math.h"
#include "hpgeom_stack.h"
#include "hpgeom_utils.h"
#include "hpgeom_vectorized.h"

static const uint16_t utab[] = {
#define Z(a) 0x##a##0, 0x##a##1, 0x##a##4, 0x##a##5
#define Y(a) Z(a##0), Z(a##1), Z(a##4), Z(a##5)
#define X(a) Y(a##0), Y(a##1), Y(a##4), Y(a##5)
    X(0), X(1), X(4), X(5)
#undef X
#undef Y
#undef Z
};

static const uint16_t ctab[] = {
#define Z(a) a, a + 1, a + 256, a + 257
#define Y(a) Z(a), Z(a + 2), Z(a + 512), Z(a + 514)
#define X(a) Y(a), Y(a + 4), Y(a + 1024), Y(a + 1028)
    X(0), X(8), X(2048), X(2056)
#undef X
#undef Y
#undef Z
};

static const int jrll[] = {2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
static const int jpll[] = {1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7};

static inline int64_t isqrt(int64_t i) {
    int64_t res = (int64_t)sqrt(((double)(i)) + 0.5);
    if (i < ((int64_t)(1) << 50)) return res;
    // Large integers are not exactly represented as doubles, so correct the rounding.
    if (res * res > i)
        --res;
    else if ((res + 1) * (res + 1) <= i)
        ++res;
    return res;
}

static inline int ilog2(int64_t arg) {
    int res = 0;
    while (arg > 0x0000FFFF) {
        res += 16;
        arg >>= 16;
    }

    if (arg > 0x000000FF) {
        res |= 8;
        arg >>= 8;
    }
    if (arg > 0x0000000F) {
        res |= 4;
        arg >>= 4;
    }
    if (arg > 0x00000003) {
        res |= 2;
        arg >>= 2;
    }
    if (arg > 0x00000001) {
        res |= 1;
    }
    return res;
}

static inline int64_t imodulo(int64_t v1, int64_t v2) {
    return (v1 >= 0) ? ((v1 < v2) ? v1 : (v1 % v2)) : ((v1 % v2) + v2);
}

static inline int64_t i64max(int64_t v1, int64_t v2) { return v1 > v2 ? v1 : v2; }
static inline int64_t i64min(int64_t v1, int64_t v2) { return v1 < v2 ? v1 : v2; }
static inline int intmin(int v1, int v2) { return v1 < v2 ? v1 : v2; }

/*
static inline double dblmax(double v1, double v2) {
  return v1 > v2 ? v1 : v2;
}
*/
static inline double dblmin(double v1, double v2) { return v1 < v2 ? v1 : v2; }

static inline int64_t special_div(int64_t a, int64_t b) {
    int64_t t = (a >= (b << 1));
    a -= t * (b << 1);
    return (t << 1) + (a >= b);
}

static inline double safe_atan2(double y, double x) {
    return ((x == 0.) && (y == 0.)) ? 0.0 : hpg_atan2(y, x);
}

static inline void vec3_crossprod(const vec3 *v1, const vec3 *v2, vec3 *prod) {
    prod->x = v1->y * v2->z - v1->z * v2->y;
    prod->y = v1->z * v2->x - v1->x * v2->z;
    prod->z = v1->x * v2->y - v1->y * v2->x;
}

/*
 * Cross product of two unit vectors, which stays accurate when they are close together.
 * a x b = (a - b) x (a + b) / 2, and there is no cancellation because a - b is exact.
 */
static inline void vec3_crossprod_near(const vec3 *v1, const vec3 *v2, vec3 *prod) {
    vec3 d = {v1->x - v2->x, v1->y - v2->y, v1->z - v2->z};
    if (d.x * d.x + d.y * d.y + d.z * d.z > 1e-6) {
        vec3_crossprod(v1, v2, prod);
        return;
    }
    vec3 m = {0.5 * (v1->x + v2->x), 0.5 * (v1->y + v2->y), 0.5 * (v1->z + v2->z)};
    vec3_crossprod(&d, &m, prod);
}

static inline double vec3_dotprod(const vec3 *v1, const vec3 *v2) {
    return v1->x * v2->x + v1->y * v2->y + v1->z * v2->z;
}

static inline double vec3_length(const vec3 *v) { return sqrt(vec3_dotprod(v, v)); }

static inline void vec3_scale(const vec3 *a, double s, vec3 *scaled) {
    scaled->x = a->x * s;
    scaled->y = a->y * s;
    scaled->z = a->z * s;
}

static inline double vec3_angle(const vec3 *a, const vec3 *b) {
    vec3 c;
    vec3_crossprod(a, b, &c);
    return hpg_atan2(vec3_length(&c), vec3_dotprod(a, b));
}

static inline void vec3_add(const vec3 *v1, const vec3 *v2, vec3 *sum) {
    sum->x = v1->x + v2->x;
    sum->y = v1->y + v2->y;
    sum->z = v1->z + v2->z;
}

static inline void vec3_subtract(const vec3 *v1, const vec3 *v2, vec3 *sub) {
    sub->x = v1->x - v2->x;
    sub->y = v1->y - v2->y;
    sub->z = v1->z - v2->z;
}

static inline void vec3_normalize(vec3 *v) {
    double norm = 1.0 / vec3_length(v);
    v->x *= norm;
    v->y *= norm;
    v->z *= norm;
}

static inline void vec3_flip(vec3 *v) {
    v->x *= -1;
    v->y *= -1;
    v->z *= -1;
}

healpix_info healpix_info_from_order(int order, enum Scheme scheme) {
    healpix_info hpx;

    hpx.order = order;
    hpx.nside = (int64_t)(1) << order;
    hpx.npface = hpx.nside << order;
    hpx.ncap = (hpx.npface - hpx.nside) << 1;
    hpx.npix = 12 * hpx.npface;
    hpx.fact2 = 4. / hpx.npix;
    hpx.fact1 = (hpx.nside << 1) * hpx.fact2;
    hpx.scheme = scheme;

    return hpx;
}

healpix_info healpix_info_from_nside(int64_t nside, enum Scheme scheme) {
    healpix_info hpx;

    if ((nside) & (nside - 1)) {
        hpx.order = -1;
    } else {
        hpx.order = ilog2(nside);
    }
    hpx.nside = nside;
    hpx.npface = nside * nside;
    hpx.ncap = (hpx.npface - nside) << 1;
    hpx.npix = 12 * hpx.npface;
    hpx.fact2 = 4. / hpx.npix;
    hpx.fact1 = (nside << 1) * hpx.fact2;
    hpx.scheme = scheme;

    return hpx;
}

int64_t ang2pix(healpix_info *hpx, double theta, double phi) {
    if ((theta < 0.01) || (theta > 3.14159 - 0.01)) {
        // cos(theta) loses precision near the poles, so sin(theta) is used as well.
        double sth, cth;
        hpg_sincos(theta, &sth, &cth);
        return loc2pix(hpx, cth, phi, sth, true);
    } else {
        return loc2pix(hpx, hpg_cos(theta), phi, 0.0, false);
    }
}

int64_t vec2pix(healpix_info *hpx, vec3 *vec) {
    double xl = 1.0 / vec3_length(vec);
    double phi = safe_atan2(vec->y, vec->x);
    double nz = vec->z * xl;
    if (fabs(nz) > 0.99) {
        return loc2pix(hpx, nz, phi, sqrt(vec->x * vec->x + vec->y * vec->y) * xl, true);
    } else {
        return loc2pix(hpx, nz, phi, 0, false);
    }
}

void pix2ang(healpix_info *hpx, int64_t pix, double *theta, double *phi) {
    double z, sth;
    bool have_sth;
    pix2loc(hpx, pix, &z, phi, &sth, &have_sth);
    if (have_sth) {
        *theta = hpg_atan2(sth, z);
    } else {
        *theta = hpg_acos(z);
    }
}

/* The sin(theta) which was not calculated by pix2loc() or xyf2loc(). */
static inline double get_sth(double z, double sth, bool have_sth) {
    return have_sth ? sth : sqrt((1.0 - z) * (1.0 + z));
}

/* This is always inlined because it is used for each pixel in some of the queries. */
HPG_INLINE vec3 pix2vec_inline(healpix_info *hpx, int64_t pix) {
    double z, phi, sth = 0.0, sp, cp;
    bool have_sth = false;
    pix2loc(hpx, pix, &z, &phi, &sth, &have_sth);
    sth = get_sth(z, sth, have_sth);
    vsincos(phi, &sp, &cp);
    vec3 res = {sth * cp, sth * sp, z};
    return res;
}

vec3 pix2vec(healpix_info *hpx, int64_t pix) { return pix2vec_inline(hpx, pix); }

void pix2zphi(healpix_info *hpx, int64_t pix, double *z, double *phi) {
    bool dum_b;
    double dum_d;
    pix2loc(hpx, pix, z, phi, &dum_d, &dum_b);
}

void pix2xyf(healpix_info *hpx, int64_t pix, int *ix, int *iy, int *face_num) {
    (hpx->scheme == RING) ? ring2xyf(hpx, pix, ix, iy, face_num)
                          : nest2xyf(hpx, pix, ix, iy, face_num);
}

int64_t xyf2pix(healpix_info *hpx, int ix, int iy, int face_num) {
    return (hpx->scheme == RING) ? xyf2ring(hpx, ix, iy, face_num)
                                 : xyf2nest(hpx, ix, iy, face_num);
}

int64_t nest2ring(healpix_info *hpx, int64_t pix) {
    int ix, iy, face_num;
    nest2xyf(hpx, pix, &ix, &iy, &face_num);
    return xyf2ring(hpx, ix, iy, face_num);
}

int64_t ring2nest(healpix_info *hpx, int64_t pix) {
    int ix, iy, face_num;
    ring2xyf(hpx, pix, &ix, &iy, &face_num);
    return xyf2nest(hpx, ix, iy, face_num);
}

int64_t loc2pix(healpix_info *hpx, double z, double phi, double sth, bool have_sth) {
    double za = fabs(z);
    double tt = fmodulo(phi * HPG_INV_HALFPI, 4.0);  // in [0,4)

    if (hpx->scheme == RING) {
        if (za <= HPG_TWOTHIRD)  // Equatorial region
        {
            int64_t nl4 = 4 * hpx->nside;
            double temp1 = hpx->nside * (0.5 + tt);
            double temp2 = hpx->nside * z * 0.75;
            int64_t jp = (int64_t)(temp1 - temp2);  // index of  ascending edge line
            int64_t jm = (int64_t)(temp1 + temp2);  // index of descending edge line

            // ring number counted from z=2/3
            int64_t ir = hpx->nside + 1 + jp - jm;  // in {1,2n+1}
            int64_t kshift = 1 - (ir & 1);          // kshift=1 if ir even, 0 otherwise

            int64_t t1 = jp + jm - hpx->nside + kshift + 1 + nl4 + nl4;
            int64_t ip =
                (hpx->order > 0) ? (t1 >> 1) & (nl4 - 1) : ((t1 >> 1) % nl4);  // in {0,4n-1}

            return hpx->ncap + (ir - 1) * nl4 + ip;
        } else  // North & South polar caps
        {
            double tp = tt - (int64_t)(tt);
            double tmp = ((za < 0.99) || (!have_sth))
                             ? hpx->nside * sqrt(3 * (1 - za))
                             : hpx->nside * sth / sqrt((1.0 + za) / 3.);

            int64_t jp = (int64_t)(tp * tmp);          // increasing edge line index
            int64_t jm = (int64_t)((1.0 - tp) * tmp);  // decreasing edge line index

            int64_t ir = jp + jm + 1;         // ring number counted from the closest pole
            int64_t ip = (int64_t)(tt * ir);  // in {0,4*ir-1}

            if (z > 0.) {
                return 2 * ir * (ir - 1) + ip;
            } else {
                return hpx->npix - 2 * ir * (ir + 1) + ip;
            }
        }
    } else  // is_nest
    {
        if (za <= HPG_TWOTHIRD)  // Equatorial region
        {
            double temp1 = hpx->nside * (0.5 + tt);
            double temp2 = hpx->nside * (z * 0.75);
            int64_t jp = (int64_t)(temp1 - temp2);  // index of  ascending edge line
            int64_t jm = (int64_t)(temp1 + temp2);  // index of descending edge line
            int64_t ifp = jp >> hpx->order;         // in {0,4}
            int64_t ifm = jm >> hpx->order;
            if (ifp > 4 || ifm > 4) {  // rounding for phi just below 2*pi with |z| = 2/3
                ifp -= 4;
                ifm -= 4;
            }

            int face_num = (ifp == ifm) ? (ifp | 4) : ((ifp < ifm) ? ifp : (ifm + 8));

            int ix = jm & (hpx->nside - 1), iy = hpx->nside - (jp & (hpx->nside - 1)) - 1;
            return xyf2nest(hpx, ix, iy, face_num);
        } else  // polar region, za > 2/3
        {
            int ntt = (int)tt;
            if (ntt >= 4) ntt = 3;
            double tp = tt - ntt;
            double tmp = ((za < 0.99) || (!have_sth))
                             ? hpx->nside * sqrt(3 * (1 - za))
                             : hpx->nside * sth / sqrt((1.0 + za) / 3.);

            int64_t jp = (int64_t)(tp * tmp);           // increasing edge line index
            int64_t jm = (int64_t)((1.0 - tp) * tmp);   // decreasing edge line index
            if (jp >= hpx->nside) jp = hpx->nside - 1;  // for points too close to the boundary
            if (jm >= hpx->nside) jm = hpx->nside - 1;
            return (z >= 0) ? xyf2nest(hpx, hpx->nside - jm - 1, hpx->nside - jp - 1, ntt)
                            : xyf2nest(hpx, jp, jm, ntt + 8);
        }
    }
}

void pix2loc(healpix_info *hpx, int64_t pix, double *z, double *phi, double *sth,
             bool *have_sth) {
    *have_sth = false;
    if (hpx->scheme == RING) {
        if (pix < hpx->ncap)  // North Polar cap
        {
            int64_t iring =
                (1 + (int64_t)(isqrt(1 + 2 * pix))) >> 1;  // counted from North pole
            int64_t iphi = (pix + 1) - 2 * iring * (iring - 1);

            double tmp = (iring * iring) * hpx->fact2;
            *z = 1.0 - tmp;
            if (*z > 0.99) {
                *sth = sqrt(tmp * (2. - tmp));
                *have_sth = true;
            }
            *phi = (iphi - 0.5) * HPG_HALFPI / iring;
        } else if (pix < (hpx->npix - hpx->ncap))  // Equatorial region
        {
            int64_t nl4 = 4 * hpx->nside;
            int64_t ip = pix - hpx->ncap;
            int64_t tmp = (hpx->order >= 0) ? ip >> (hpx->order + 2) : ip / nl4;
            int64_t iring = tmp + hpx->nside, iphi = ip - nl4 * tmp + 1;
            // 1 if iring+nside is odd, 1/2 otherwise
            double fodd = ((iring + hpx->nside) & 1) ? 1 : 0.5;

            *z = (2 * hpx->nside - iring) * hpx->fact1;
            *phi = (iphi - fodd) * HPG_PI * 0.75 * hpx->fact1;
        } else  // South Polar cap
        {
            int64_t ip = hpx->npix - pix;
            int64_t iring =
                (1 + (int64_t)(isqrt(2 * ip - 1))) >> 1;  // counted from South pole
            int64_t iphi = 4 * iring + 1 - (ip - 2 * iring * (iring - 1));

            double tmp = (iring * iring) * hpx->fact2;
            *z = tmp - 1.0;
            if (*z < -0.99) {
                *sth = sqrt(tmp * (2. - tmp));
                *have_sth = true;
            }
            *phi = (iphi - 0.5) * HPG_HALFPI / iring;
        }
    } else {
        int face_num, ix, iy;
        nest2xyf(hpx, pix, &ix, &iy, &face_num);

        int64_t jr = ((int64_t)(jrll[face_num]) << hpx->order) - ix - iy - 1;

        int64_t nr;
        if (jr < hpx->nside) {
            nr = jr;
            double tmp = (nr * nr) * hpx->fact2;
            *z = 1 - tmp;
            if (*z > 0.99) {
                *sth = sqrt(tmp * (2. - tmp));
                *have_sth = true;
            }
        } else if (jr > 3 * hpx->nside) {
            nr = hpx->nside * 4 - jr;
            double tmp = (nr * nr) * hpx->fact2;
            *z = tmp - 1;
            if (*z < -0.99) {
                *sth = sqrt(tmp * (2. - tmp));
                *have_sth = true;
            }
        } else {
            nr = hpx->nside;
            *z = (2 * hpx->nside - jr) * hpx->fact1;
        }

        int64_t tmp = (int64_t)(jpll[face_num]) * nr + ix - iy;
        if (tmp < 0) tmp += 8 * nr;
        *phi = (nr == hpx->nside) ? 0.75 * HPG_HALFPI * tmp * hpx->fact1
                                  : (0.5 * HPG_HALFPI * tmp) / nr;
    }
}

int64_t xyf2nest(healpix_info *hpx, int ix, int iy, int face_num) {
    return ((int64_t)face_num << (2 * hpx->order)) + spread_bits64(ix) +
           (spread_bits64(iy) << 1);
}

void nest2xyf(healpix_info *hpx, int64_t pix, int *ix, int *iy, int *face_num) {
    *face_num = pix >> (2 * hpx->order);
    pix &= (hpx->npface - 1);
    *ix = compress_bits64(pix);
    *iy = compress_bits64(pix >> 1);
}

int64_t xyf2ring(healpix_info *hpx, int ix, int iy, int face_num) {
    int64_t nl4 = 4 * hpx->nside;
    int64_t jr = (jrll[face_num] * hpx->nside) - ix - iy - 1;

    int64_t nr, kshift, n_before;

    bool shifted;
    get_ring_info_small(hpx, jr, &n_before, &nr, &shifted);
    nr >>= 2;
    kshift = 1 - shifted;
    int64_t jp = (jpll[face_num] * nr + ix - iy + 1 + kshift) / 2;
    if (jp < 1) jp += nl4;

    return n_before + jp - 1;
}

/* The order of the largest block of 4**k nested pixels which starts at lo and ends by hi. */
static inline int block_order(healpix_info *hpx, int64_t lo, int64_t hi) {
    int k = 0;
    while (k < hpx->order && !(lo & (((int64_t)4 << (2 * k)) - 1)) &&
           hi - lo >= ((int64_t)4 << (2 * k)))
        k++;
    return k;
}

/* The maximum number of runs which will be made by nest_ranges_to_ring_runs. */
size_t nest_ranges_count_runs(healpix_info *hpx, const int64_t *ranges, size_t n_range) {
    size_t n = 0;
    for (size_t j = 0; j < 2 * n_range; j += 2) {
        for (int64_t lo = ranges[j]; lo < ranges[j + 1];) {
            int k = block_order(hpx, lo, ranges[j + 1]);
            // Each of the 2 * 2**k - 1 rows is one run; a row across phi = 0 is two.
            n += ((size_t)2 << k) - 1;
            int face_num = lo >> (2 * hpx->order);
            if (face_num == 4) n += ((size_t)2 << k) - 1;
            lo += (int64_t)1 << (2 * k);
        }
    }
    return n;
}

/*
 * Convert ranges of nested pixels to runs of consecutive ring pixels (not sorted).
 *
 * A block of 4**k nested pixels is a diamond, and each of its rows is part of one ring. This
 * takes time proportional to the number of rows, not to the number of pixels.
 */
size_t nest_ranges_to_ring_runs(healpix_info *hpx, const int64_t *ranges, size_t n_range,
                                ring_run *runs) {
    size_t n = 0;
    int64_t nl4 = 4 * hpx->nside;
    for (size_t j = 0; j < 2 * n_range; j += 2) {
        for (int64_t lo = ranges[j]; lo < ranges[j + 1];) {
            int k = block_order(hpx, lo, ranges[j + 1]);
            int64_t width = (int64_t)1 << k;
            int ix, iy, face_num;
            nest2xyf(hpx, lo, &ix, &iy, &face_num);
            int64_t jr = (jrll[face_num] * hpx->nside) - ix - iy - 1;
            for (int64_t s = 0; s <= 2 * (width - 1); s++) {
                int64_t dx = (s < width) ? 0 : s - (width - 1);
                int64_t size = (s < width) ? s + 1 : 2 * width - 1 - s;
                int64_t nr, n_before;
                bool shifted;
                get_ring_info_small(hpx, jr - s, &n_before, &nr, &shifted);
                nr >>= 2;
                int64_t kshift = 1 - shifted;
                int64_t jp =
                    (jpll[face_num] * nr + (ix + dx) - (iy + s - dx) + 1 + kshift) / 2;
                if (jp < 1) {
                    int64_t n_wrap = i64min(size, 1 - jp);
                    runs[n].start = n_before + jp + nl4 - 1;
                    runs[n++].size = n_wrap;
                    if (n_wrap == size) continue;
                    jp = 1;
                    size -= n_wrap;
                }
                runs[n].start = n_before + jp - 1;
                runs[n++].size = size;
            }
            lo += (int64_t)1 << (2 * k);
        }
    }
    return n;
}

void ring2xyf(healpix_info *hpx, int64_t pix, int *ix, int *iy, int *face_num) {
    int64_t iring, iphi, kshift, nr;
    int64_t nl2 = 2 * hpx->nside;

    if (pix < hpx->ncap) {                      // North Polar cap
        iring = (1 + isqrt(1 + 2 * pix)) >> 1;  // counted from North pole
        iphi = (pix + 1) - 2 * iring * (iring - 1);
        kshift = 0;
        nr = iring;
        *face_num = special_div(iphi - 1, nr);
    } else if (pix < (hpx->npix - hpx->ncap)) {  // Equatorial region
        int64_t ip = pix - hpx->ncap;
        int64_t tmp = (hpx->order >= 0) ? ip >> (hpx->order + 2) : ip / (4 * hpx->nside);
        iring = tmp + hpx->nside;
        iphi = ip - tmp * 4 * hpx->nside + 1;
        kshift = (iring + hpx->nside) & 1;
        nr = hpx->nside;
        int64_t ire = tmp + 1, irm = nl2 + 1 - tmp;
        int64_t ifm = iphi - (ire >> 1) + hpx->nside - 1,
                ifp = iphi - (irm >> 1) + hpx->nside - 1;
        if (hpx->order >= 0) {
            ifm >>= hpx->order;
            ifp >>= hpx->order;
        } else {
            ifm /= hpx->nside;
            ifp /= hpx->nside;
        }
        *face_num = (ifp == ifm) ? (ifp | 4) : ((ifp < ifm) ? ifp : (ifm + 8));
    } else {  // South Polar cap
        int64_t ip = hpx->npix - pix;
        iring = (1 + isqrt(2 * ip - 1)) >> 1;  // counted from South pole
        iphi = 4 * iring + 1 - (ip - 2 * iring * (iring - 1));
        kshift = 0;
        nr = iring;
        iring = 2 * nl2 - iring;
        *face_num = special_div(iphi - 1, nr) + 8;
    }

    int64_t irt = iring - ((2 + (*face_num >> 2)) * hpx->nside) + 1;
    int64_t ipt = 2 * iphi - jpll[*face_num] * nr - kshift - 1;
    if (ipt >= nl2) ipt -= 8 * hpx->nside;

    *ix = (ipt - irt) >> 1;
    *iy = (-ipt - irt) >> 1;
}

double ring2z(healpix_info *hpx, int64_t ring) {
    if (ring < hpx->nside) {
        return 1 - ring * ring * hpx->fact2;
    }
    if (ring <= 3 * hpx->nside) {
        return (2 * hpx->nside - ring) * hpx->fact1;
    }
    ring = 4 * hpx->nside - ring;
    return ring * ring * hpx->fact2 - 1;
}

/* The sine of the colatitude of a ring. */
static double ring2sth(healpix_info *hpx, int64_t ring) {
    if (ring > 2 * hpx->nside) ring = 4 * hpx->nside - ring;
    if (ring < hpx->nside) {
        double tmp = ring * ring * hpx->fact2;
        return sqrt(tmp * (2. - tmp));
    }
    double z = (2 * hpx->nside - ring) * hpx->fact1;
    return sqrt((1. - z) * (1. + z));
}

int64_t spread_bits64(int v) {
    return (int64_t)(utab[v & 0xff]) | ((int64_t)(utab[(v >> 8) & 0xff]) << 16) |
           ((int64_t)(utab[(v >> 16) & 0xff]) << 32) |
           ((int64_t)(utab[(v >> 24) & 0xff]) << 48);
}

int compress_bits64(int64_t v) {
    int64_t raw = v & 0x5555555555555555ull;
    raw |= raw >> 15;
    return ctab[raw & 0xff] | (ctab[(raw >> 8) & 0xff] << 4) |
           (ctab[(raw >> 32) & 0xff] << 16) | (ctab[(raw >> 40) & 0xff] << 20);
}

double max_pixrad(healpix_info *hpx) {
    vec3 va, vb;

    va.z = 2. / 3.;
    double phi_a = HPG_PI / (4. * hpx->nside);
    double sintheta = sqrt((1.0 - va.z) * (1.0 + va.z));
    double sp, cp;
    hpg_sincos(phi_a, &sp, &cp);
    va.x = sintheta * cp;
    va.y = sintheta * sp;

    double t1 = 1.0 - 1.0 / hpx->nside;
    t1 *= t1;

    vb.z = 1.0 - t1 / 3.;
    sintheta = sqrt((1.0 - vb.z) * (1.0 + vb.z));
    // we set phi_b = 0.0, so cos(phi_b) = 1.0 and sin(phi_b) = 0.0
    vb.x = sintheta;
    vb.y = 0.0;

    vec3 vcross;
    vec3_crossprod(&va, &vb, &vcross);
    double vdot = vec3_dotprod(&va, &vb);
    return hpg_atan2(vec3_length(&vcross), vdot);
}

int64_t ring_above(healpix_info *hpx, double z) {
    double az = fabs(z);
    if (az <= HPG_TWOTHIRD)  // equatorial region
        return (int64_t)(hpx->nside * (2 - 1.5 * z));
    int64_t iring = (int64_t)(hpx->nside * sqrt(3 * (1 - az)));
    return (z > 0) ? iring : 4 * hpx->nside - iring - 1;
}

/* As ring_above(), but also accurate near the poles, where cos(theta) loses precision. */
static int64_t ring_above_theta(healpix_info *hpx, double theta) {
    double z = hpg_cos(theta);
    if (fabs(z) <= 0.99) return ring_above(hpx, z);
    double sth = fabs(hpg_sin(theta));
    int64_t iring = (int64_t)(hpx->nside * sth / sqrt((1.0 + fabs(z)) / 3.));
    return (z > 0) ? iring : 4 * hpx->nside - iring - 1;
}

void get_ring_info_small(healpix_info *hpx, int64_t ring, int64_t *startpix, int64_t *ringpix,
                         bool *shifted) {
    if (ring < hpx->nside) {
        *shifted = true;
        *ringpix = 4 * ring;
        *startpix = 2 * ring * (ring - 1);
    } else if (ring < 3 * hpx->nside) {
        *shifted = ((ring - hpx->nside) & 1) == 0;
        *ringpix = 4 * hpx->nside;
        *startpix = hpx->ncap + (ring - hpx->nside) * (*ringpix);
    } else {
        *shifted = true;
        int64_t nr = 4 * hpx->nside - ring;
        *ringpix = 4 * nr;
        *startpix = hpx->npix - 2 * nr * (nr + 1);
    }
}

HPG_INLINE double cosdist_zphi(double z1, double phi1, double z2, double phi2) {
    return z1 * z2 + hpg_cos(phi1 - phi2) * sqrt((1.0 - z1 * z1) * (1.0 - z2 * z2));
}

/*
 * The cosine of small distances rounds to 1 (or close to it), and so (squared) chord lengths
 * are used instead for shapes that are smaller than SMALL_RADIUS.
 */
#define SMALL_RADIUS 1e-3

static inline double chord2_from_angle(double angle) {
    double s = 2.0 * hpg_sin(0.5 * angle);
    return s * s;
}

static inline double chord2_zsphi(double z1, double sth1, double phi1, double z2, double sth2,
                                  double phi2) {
    double dz = z1 - z2, ds = sth1 - sth2, s = hpg_sin(0.5 * (phi1 - phi2));
    return dz * dz + ds * ds + 4.0 * sth1 * sth2 * s * s;
}

static inline void pix2zsphi(healpix_info *hpx, int64_t pix, double *z, double *sth,
                             double *phi) {
    bool have_sth;
    pix2loc(hpx, pix, z, phi, sth, &have_sth);
    if (!have_sth) *sth = sqrt((1.0 - *z) * (1.0 + *z));
}

/* A disk, to check if it contains pixel centers.  The limit is either on the cosine of the
   distance, or on the squared chord length if small is set. */
typedef struct disk_limit {
    double z, sth, phi;
    double limit;
    bool small;
} disk_limit;

static inline bool disk_contains(const disk_limit *disk, healpix_info *hpx, int64_t pix) {
    double z, phi, sth;
    if (disk->small) {
        pix2zsphi(hpx, pix, &z, &sth, &phi);
        return chord2_zsphi(z, sth, phi, disk->z, disk->sth, disk->phi) < disk->limit;
    }
    pix2zphi(hpx, pix, &z, &phi);
    return cosdist_zphi(z, phi, disk->z, disk->phi) > disk->limit;
}

/* Short note on the "zone":
   zone = 0: pixel lies completely outside the queried shape
          1: pixel may overlap with the shape, pixel center is outside
          2: pixel center is inside the shape, but maybe not the complete pixel
          3: pixel lies completely inside the shape */

void check_pixel_nest(int o, int order_, int omax, int zone, i64rangeset *pixset, int64_t pix,
                      i64stack *stk, bool inclusive, int *stacktop, int *status, char *err) {
    *status = 1;
    if (zone == 0) return;

    if (o < order_) {
        if (zone >= 3) {
            int sdist = 2 * (order_ - o);  // the "bit-shift distance" between map orders
            i64rangeset_append(pixset, pix << sdist, (pix + 1) << sdist, status,
                               err);  // output all subpixels
            if (!*status) return;
        } else {  // (1<=zone<=2)
            for (int i = 0; i < 4; i++) {
                // output all subpixels, a pair of pixel and order
                i64stack_push(stk, 4 * pix + 3 - i, status, err);
                if (!*status) return;
                i64stack_push(stk, o + 1, status, err);
                if (!*status) return;
            }
        }
    } else if (o > order_) {  // this implies that inclusive=true
        if (zone >= 2) {      // pixel center in shape
            i64rangeset_append_single(pixset, pix >> (2 * (o - order_)), status,
                                      err);  // output the parent pixel at order_
            if (!*status) return;
            i64stack_resize(stk, *stacktop, status, err);  // unwind the stack
            if (!*status) return;
        } else {                               // (zone==1): pixel center in safety range
            if (o < omax) {                    // check sublevels
                for (int i = 0; i < 4; i++) {  // add children in reverse order
                    i64stack_push(stk, 4 * pix + 3 - i, status, err);
                    if (!*status) return;
                    i64stack_push(stk, o + 1, status, err);
                    if (!*status) return;
                }
            } else {  // at resolution limit
                i64rangeset_append_single(pixset, pix >> (2 * (o - order_)), status,
                                          err);  // output the parent pixel at order_
                if (!*status) return;
                i64stack_resize(stk, *stacktop, status, err);  // unwind the stack
                if (!*status) return;
            }
        }
    } else {  // o==order_
        if (zone >= 2) {
            i64rangeset_append_single(pixset, pix, status, err);
            if (!*status) return;
        } else if (inclusive) {                // and (zone>=1)
            if (order_ < omax) {               // check sublevels
                *stacktop = stk->size;         // remember current stack position
                for (int i = 0; i < 4; i++) {  // add children in reverse order
                    i64stack_push(stk, 4 * pix + 3 - i, status, err);
                    if (!*status) return;
                    i64stack_push(stk, o + 1, status, err);
                    if (!*status) return;
                }
            } else {                                                  // at resolution limit
                i64rangeset_append_single(pixset, pix, status, err);  // output the pixel
                if (!*status) return;
            }
        }
    }
}

static bool check_pixel_ring(healpix_info *hpx1, healpix_info *hpx2, int64_t pix, int64_t nr,
                             int64_t ipix1, int fct, const disk_limit *disk, int64_t cpix) {
    if (pix >= nr) pix -= nr;
    if (pix < 0) pix += nr;
    pix += ipix1;
    if (pix == cpix) return false;  // disk center in pixel => overlap
    int px, py, pf;
    pix2xyf(hpx1, pix, &px, &py, &pf);
    for (int i = 0; i < fct - 1; i++) {  // go along the 4 edges
        int64_t ox = fct * px, oy = fct * py;
        // overlap if any of these are in the disk
        if (disk_contains(disk, hpx2, xyf2pix(hpx2, ox + i, oy, pf))) return false;
        if (disk_contains(disk, hpx2, xyf2pix(hpx2, ox + fct - 1, oy + i, pf))) return false;
        if (disk_contains(disk, hpx2, xyf2pix(hpx2, ox + fct - 1 - i, oy + fct - 1, pf)))
            return false;
        if (disk_contains(disk, hpx2, xyf2pix(hpx2, ox, oy + fct - 1 - i, pf))) return false;
    }
    return true;
}

/*
 * Fill the (empty) stack with the pixels from which to start a search with nest ordering, and
 * return their order.  The shape, including any safety distance, must be within radius of cen.
 *
 * A pixel and its neighbors cover everything within ~0.69 / nside of any point in the pixel.
 * So the search for a small shape can start from these rather than from the 12 base pixels.
 */
static int push_start_pixels(healpix_info *hpx, const vec3 *cen, double radius, i64stack *stk,
                             int *status, char *err) {
    int64_t pixels[12];
    int npixels = 0;
    int order = hpx->order;
    while (order > 1 && !((radius + 1e-14) * ((int64_t)1 << order) < 0.5)) order--;

    if (order > 1) {
        healpix_info start = healpix_info_from_order(order, NEST);
        int64_t neigh[8];
        i64stack result = {0};
        result.size = result.allocated_size = 8;
        result.data = neigh;
        vec3 v = *cen;
        pixels[npixels++] = vec2pix(&start, &v);
        neighbors(&start, pixels[0], &result, status, err);
        if (!*status) return 0;
        for (int i = 0; i < 8; i++) {
            // Insert in order, skipping missing neighbors.
            if (neigh[i] < 0) continue;
            int j = npixels++;
            for (; j > 0 && pixels[j - 1] > neigh[i]; j--) pixels[j] = pixels[j - 1];
            pixels[j] = neigh[i];
        }
    } else {
        order = 0;
        for (int i = 0; i < 12; i++) pixels[npixels++] = i;
    }
    // The pixels are taken from the end of the stack.
    for (int i = npixels - 1; i >= 0; i--) {
        i64stack_push(stk, pixels[i], status, err);
        if (!*status) return 0;
        i64stack_push(stk, order, status, err);
        if (!*status) return 0;
    }
    return order;
}

/*
 * The largest distance from the center of a pixel to its corners for each order with nest
 * ordering, and its sine.
 */
static double order_pixrad[MAX_ORDER + 1], order_sin_pixrad[MAX_ORDER + 1];

void healpix_geom_init(void) {
    for (int o = 0; o <= MAX_ORDER; o++) {
        healpix_info hpx = healpix_info_from_order(o, NEST);
        order_pixrad[o] = max_pixrad(&hpx);
        order_sin_pixrad[o] = hpg_sin(order_pixrad[o]);
    }
}

/*
 * Search for the pixels in a shape with nest ordering, one order at a time.
 *
 * A depth-first search has to wait for the result of each pixel before it knows which one is
 * next.  Here blocks of pixels are tested together, without branches.  The pixels at each
 * order are sorted, and so are the ranges of pixels that are found at each order.
 *
 * To limit the memory, more than SEARCH_MAX_SIZE pixels are split into pieces, and the search
 * of each piece is finished before the next one starts.
 */
typedef struct search_shape {
    /* Set the limits for the pixels at this order. */
    void (*set_order)(void *shape, int order);
    /* Get the zones (see hpgeom_vectorized.h) of up to VEC_BLOCK pixels from their centers. */
    void (*get_zones)(const void *shape, const double *x, const double *y, const double *z,
                      int64_t *zone, int n);
    void *shape;
} search_shape;

/* This starts with an array on the stack, which is enough for small queries. */
#define SEARCH_LOCAL_SIZE 512
#define SEARCH_MAX_SIZE 32768
#define SEARCH_PIECE_SIZE 8192

typedef struct search_array {
    size_t allocated;
    int64_t *data;
    bool on_heap;
} search_array;

static bool search_reserve(search_array *arr, size_t used, size_t need, int *status,
                           char *err) {
    if (need <= arr->allocated) return true;
    size_t newsize = arr->allocated;
    while (newsize < need) newsize *= 2;
    int64_t *newdata =
        (int64_t *)realloc(arr->on_heap ? arr->data : NULL, newsize * sizeof(int64_t));
    if (newdata == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate array memory.");
        *status = 0;
        return false;
    }
    if (!arr->on_heap) memcpy(newdata, arr->data, used * sizeof(int64_t));
    arr->data = newdata;
    arr->allocated = newsize;
    arr->on_heap = true;
    return true;
}

/* Merge sorted ranges (start, end) into the sorted ranges of the set that start at base; none
   of them overlap. */
static void search_merge(i64stack *set, size_t base, const int64_t *ranges, size_t nranges,
                         int *status, char *err) {
    if (nranges == 0) return;
    size_t i = set->size, j = 2 * nranges, k = i + j;
    i64stack_resize(set, k, status, err);
    if (!*status) return;
    int64_t *data = set->data;
    while (j > 0) {
        const int64_t *from;
        if (i > base && data[i - 2] > ranges[j - 2]) {
            i -= 2;
            from = &data[i];
        } else {
            j -= 2;
            from = &ranges[j];
        }
        k -= 2;
        data[k + 1] = from[1];
        data[k] = from[0];
    }
}

/* Merge the sorted ranges of the set from base to middle with the ones after that, and join
   the ranges which touch. */
static void search_join(i64stack *set, size_t base, size_t middle, int *status, char *err) {
    size_t nfirst = middle - base, i = 0, j = middle, k = base;
    int64_t *data = set->data, *first = NULL;
    if (nfirst > 0 && j < set->size) {
        /* The output never gets past the second ranges, but it does replace the first ones. */
        first = (int64_t *)malloc(nfirst * sizeof(int64_t));
        if (first == NULL) {
            snprintf(err, ERR_SIZE, "Could not allocate array memory.");
            *status = 0;
            return;
        }
        memcpy(first, data + base, nfirst * sizeof(int64_t));
    } else {
        /* There is nothing to merge. */
        i = nfirst;
        j = base;
    }
    while (i < nfirst || j < set->size) {
        const int64_t *from;
        if (i < nfirst && (j == set->size || first[i] < data[j])) {
            from = &first[i];
            i += 2;
        } else {
            from = &data[j];
            j += 2;
        }
        int64_t start = from[0], end = from[1];
        if (k > base && data[k - 1] == start) {
            data[k - 1] = end;
        } else {
            data[k] = start;
            data[k + 1] = end;
            k += 2;
        }
    }
    set->size = k;
    free(first);
}

/*
 * Search n sorted pixels at order o, and append the sorted ranges of pixels at the given order
 * that are in the shape to the set.
 */
static void search_levels(const search_shape *shape, int order, int omax, bool inclusive,
                          int o, const int64_t *pixels, size_t n, i64stack *set, int *status,
                          char *err) {
    const hpg_kernels *kernels = hpg_active_kernels;
    const size_t base = set->size;
    size_t middle = base;
    int64_t local[3][SEARCH_LOCAL_SIZE];
    /* The pixels at this order and the next one, and the ranges which are found. */
    search_array current = {SEARCH_LOCAL_SIZE, local[0], false};
    search_array next = {SEARCH_LOCAL_SIZE, local[1], false};
    search_array found = {SEARCH_LOCAL_SIZE, local[2], false};

    for (; o <= omax && n > 0; o++) {
        size_t nnext = 0, nfound = 0;
        /* The lowest zone for which the pixel is found, and is not divided any more. */
        int zone_found = (o < order) ? 3 : ((inclusive && o == omax) ? 1 : 2);
        bool divide = (o < order) || (o < omax);
        int shift = 2 * abs(order - o);
        /* With o > order, several pixels may be parts of the same one that is wanted: this has
           the last one, and the number of pixels in next before it. */
        int64_t parent = -1, parent_found = -1;
        size_t parent_nnext = 0;

        /* With o > order, the parts of a pixel are kept together, so they can't be split.  If
           there are parts of several pixels then there is always more than one piece. */
        if (n > SEARCH_MAX_SIZE &&
            (o <= order || (pixels[0] >> shift) != (pixels[n - 1] >> shift))) {
            middle = set->size;
            for (size_t i = 0, end; i < n; i = end) {
                end = (n - i < SEARCH_PIECE_SIZE) ? n : i + SEARCH_PIECE_SIZE;
                if (o > order && end < n) {
                    int64_t last = pixels[end] >> shift;
                    while (end > i && (pixels[end - 1] >> shift) == last) end--;
                    if (end == i) {
                        while (end < n && (pixels[end] >> shift) == last) end++;
                    }
                }
                search_levels(shape, order, omax, inclusive, o, pixels + i, end - i, set,
                              status, err);
                if (!*status) goto cleanup;
            }
            break;
        }

        shape->set_order(shape->shape, o);
        for (size_t i = 0; i < n; i += VEC_BLOCK) {
            int m = (n - i < VEC_BLOCK) ? (int)(n - i) : VEC_BLOCK;
            double x[VEC_BLOCK], y[VEC_BLOCK], z[VEC_BLOCK];
            int64_t zone[VEC_BLOCK];
            const int64_t *pix = pixels + i;
            kernels->pixel_to_vector((int64_t)1 << o, o, 1, pix, x, y, z, m);
            shape->get_zones(shape->shape, x, y, z, zone, m);

            if (!search_reserve(&next, nnext, nnext + 4 * m, status, err)) goto cleanup;
            if (!search_reserve(&found, 2 * nfound, 2 * (nfound + m), status, err))
                goto cleanup;
            int64_t *pnext = next.data, *pfound = found.data;
            if (o <= order) {
                /* Everything is written, but it is only kept if it is counted. */
                for (int k = 0; k < m; k++) {
                    bool is_found = (zone[k] >= zone_found);
                    bool is_divided = divide & !is_found & (zone[k] > 0);
                    pfound[2 * nfound] = pix[k] << shift;
                    pfound[2 * nfound + 1] = (pix[k] + 1) << shift;
                    nfound += is_found;
                    for (int c = 0; c < 4; c++) pnext[nnext + c] = 4 * pix[k] + c;
                    nnext += 4 * (size_t)is_divided;
                }
            } else {
                for (int k = 0; k < m; k++) {
                    int64_t p = pix[k] >> shift;
                    if (p == parent_found) continue;
                    if (p != parent) {
                        parent = p;
                        parent_nnext = nnext;
                    }
                    if (zone[k] >= zone_found) {
                        /* The other parts do not have to be checked. */
                        parent_found = p;
                        nnext = parent_nnext;
                        pfound[2 * nfound] = p;
                        pfound[2 * nfound + 1] = p + 1;
                        nfound++;
                    } else if (divide && zone[k] > 0) {
                        for (int c = 0; c < 4; c++) pnext[nnext++] = 4 * pix[k] + c;
                    }
                }
            }
        }
        search_merge(set, base, found.data, nfound, status, err);
        if (!*status) goto cleanup;
        middle = set->size;

        search_array temp = current;
        current = next;
        next = temp;
        pixels = current.data;
        n = nnext;
    }
    search_join(set, base, middle, status, err);

cleanup:
    if (current.on_heap) free(current.data);
    if (next.on_heap) free(next.data);
    if (found.on_heap) free(found.data);
}

/*
 * The shape must be completely within radius of cen, and omax is the highest order that is
 * tested, which is larger than the order of hpx for most inclusive queries.
 */
static void search_nest(healpix_info *hpx, const search_shape *shape, const vec3 *cen,
                        double radius, int omax, bool inclusive, i64rangeset *pixset,
                        int *status, char *err) {
    *status = 1;
    pixset->stack->size = 0;

    int64_t start_data[24], pixels[12];
    i64stack start = {0};
    start.allocated_size = 24;
    start.data = start_data;
    int o = push_start_pixels(hpx, cen, radius, &start, status, err);
    if (!*status) return;
    size_t n = start.size / 2;
    /* These are on the stack in reverse order. */
    for (size_t i = 0; i < n; i++) pixels[i] = start_data[2 * (n - 1 - i)];

    search_levels(shape, hpx->order, omax, inclusive, o, pixels, n, pixset->stack, status,
                  err);
}

/* Limits for the pixels at this order which are in a circle. */
static void disk_set_order(zone_disk *disk, double radius, int order) {
    double dr = order_pixrad[order];
    /* Outside of [-1, 1] these are true or false for every pixel, including the ones at the
       center and at the antipode. */
    disk->outside = (radius + dr >= HPG_PI) ? -2.0 : hpg_cos(radius + dr);
    disk->inside = (radius - dr <= 0.0) ? 2.0 : hpg_cos(radius - dr);
}

typedef struct search_circle {
    zone_disk disk;
    double radius;
    bool small;
} search_circle;

static void circle_set_order(void *shape, int order) {
    search_circle *circle = (search_circle *)shape;
    double radius = circle->radius, dr = order_pixrad[order];
    if (circle->small) {
        circle->disk.outside = chord2_from_angle(radius + dr);
        circle->disk.inside = (radius - dr <= 0.0) ? 0.0 : chord2_from_angle(radius - dr);
    } else {
        disk_set_order(&circle->disk, radius, order);
    }
}

static void circle_get_zones(const void *shape, const double *x, const double *y,
                             const double *z, int64_t *zone, int n) {
    const search_circle *circle = (const search_circle *)shape;
    if (circle->small)
        hpg_active_kernels->zone_small_disk(&circle->disk, x, y, z, zone, n);
    else
        hpg_active_kernels->zone_disks(&circle->disk, 1, x, y, z, zone, n);
}

/* The intersection of several disks.  With more disks than this it is faster to skip the ones
   that contain all of the parent pixel, as in query_multidisc. */
#define SEARCH_MAX_DISKS 40

typedef struct search_disks {
    zone_disk disks[SEARCH_MAX_DISKS];
    const double *radius;
    int ndisks;
} search_disks;

static void disks_set_order(void *shape, int order) {
    search_disks *s = (search_disks *)shape;
    for (int i = 0; i < s->ndisks; i++) {
        zone_disk *disk = &s->disks[i];
        if (s->radius[i] == HPG_HALFPI) {
            disk->outside = -order_sin_pixrad[order];
            disk->inside = order_sin_pixrad[order];
        } else {
            disk_set_order(disk, s->radius[i], order);
        }
        /* Allow for the rounding of the cosine, so that no pixels are missed. */
        if (s->radius[i] + order_pixrad[order] < SMALL_RADIUS) disk->outside -= 1e-15;
    }
}

static void disks_get_zones(const void *shape, const double *x, const double *y,
                            const double *z, int64_t *zone, int n) {
    const search_disks *s = (const search_disks *)shape;
    hpg_active_kernels->zone_disks(s->disks, s->ndisks, x, y, z, zone, n);
}

typedef struct search_ellipse {
    zone_ellipse ellipse;
    double semi_major;
} search_ellipse;

static void ellipse_set_order(void *shape, int order) {
    search_ellipse *s = (search_ellipse *)shape;
    s->ellipse.outside = 2 * s->semi_major + 2 * order_pixrad[order];
    s->ellipse.inside = 2 * s->semi_major - 2 * order_pixrad[order];
}

static void ellipse_get_zones(const void *shape, const double *x, const double *y,
                              const double *z, int64_t *zone, int n) {
    hpg_active_kernels->zone_ellipse(&((const search_ellipse *)shape)->ellipse, x, y, z, zone,
                                     n);
}

static void box_set_order(void *shape, int order) {
    zone_box *box = (zone_box *)shape;
    box->dr = order_pixrad[order];
    box->sindr = order_sin_pixrad[order];
}

static void box_get_zones(const void *shape, const double *x, const double *y, const double *z,
                          int64_t *zone, int n) {
    hpg_active_kernels->zone_box((const zone_box *)shape, x, y, z, zone, n);
}

void query_disc(healpix_info *hpx, double ptg_theta, double ptg_phi, double radius, int fact,
                i64rangeset *pixset, int *status, char *err) {
    bool inclusive = (fact != 0);
    // this does not alter the storage
    pixset->stack->size = 0;

    if (hpx->scheme == RING) {
        int64_t fct = 1;
        if (inclusive) {
            fct = fact;
        }
        healpix_info hpx2;
        double rsmall, rbig;
        if (fct > 1) {
            hpx2 = healpix_info_from_nside(fct * hpx->nside, RING);
            rsmall = radius + max_pixrad(&hpx2);
            rbig = radius + max_pixrad(hpx);
        } else {
            rsmall = rbig = inclusive ? radius + max_pixrad(hpx) : radius;
        }

        if (rsmall >= HPG_PI) {
            i64rangeset_append(pixset, 0, hpx->npix, status, err);
            goto cleanup_ring;
        }

        if (rbig > HPG_PI) {
            rbig = HPG_PI;
        }

        bool small = (radius < SMALL_RADIUS);
        double cosrbig = hpg_cos(rbig);
        double chord2big = chord2_from_angle(rbig);

        double z0 = hpg_cos(ptg_theta);
        double sth0 = hpg_sin(ptg_theta);
        // The sine of HPG_PI is not zero, but this is the south pole.
        double xa = 1.0 / ((ptg_theta == HPG_PI) ? 0.0 : sth0);

        disk_limit disk = {z0, sth0, ptg_phi,
                           small ? chord2_from_angle(rsmall) : hpg_cos(rsmall), small};

        int64_t cpix = ang2pix(hpx, ptg_theta, ptg_phi);

        double rlat1 = ptg_theta - rsmall;
        int64_t irmin = ring_above_theta(hpx, rlat1) + 1;

        if ((rlat1 <= 0) && (irmin > 1)) {  // north pole in the disk
            int64_t sp, rp;
            bool dummy;
            get_ring_info_small(hpx, irmin - 1, &sp, &rp, &dummy);
            i64rangeset_append(pixset, 0, sp + rp, status, err);
            if (!*status) goto cleanup_ring;
        }
        if ((fct > 1) && (rlat1 > 0)) irmin = i64max((int64_t)1, irmin - 1);

        double rlat2 = ptg_theta + rsmall;
        int64_t irmax = ring_above_theta(hpx, rlat2);

        if ((fct > 1) && (rlat2 < HPG_PI)) irmax = i64min(4 * hpx->nside - 1, irmax + 1);

        for (int64_t iz = irmin; iz <= irmax; ++iz) {
            double z = ring2z(hpx, iz);
            double dphi = -1;
            bool fullcircle = false;
            if (small) {
                double sth = ring2sth(hpx, iz);
                double num = chord2big - (z - z0) * (z - z0) - (sth - sth0) * (sth - sth0);
                double den = 4.0 * sth * sth0;
                if (num >= den) {  // ring completely inside
                    fullcircle = true;
                    dphi = HPG_PI - 1e-15;
                } else if (num > 0) {
                    dphi = 2.0 * hpg_asin(sqrt(num / den));
                }
            } else {
                double x = (cosrbig - z * z0) * xa;
                double ysq = 1 - z * z - x * x;
                if (ysq <= 0) {  // no intersection, ring completely inside or outside
                    // The ring is outside if x > 0, and no pixels need to be checked.
                    fullcircle = (fct != 1) && (x < 0);
                    dphi = fullcircle ? HPG_PI - 1e-15 : 0;
                } else {
                    dphi = hpg_atan2(sqrt(ysq), x);
                }
            }
            if (dphi > 0) {
                int64_t nr, ipix1;
                bool shifted;
                get_ring_info_small(hpx, iz, &ipix1, &nr, &shifted);
                double shift = shifted ? 0.5 : 0.;

                int64_t ipix2 = ipix1 + nr - 1;  // highest pixel number in the ring

                int64_t ip_lo =
                    (int64_t)floor((nr / HPG_TWO_PI) * (ptg_phi - dphi) - shift) + 1;
                int64_t ip_hi = (int64_t)floor((nr / HPG_TWO_PI) * (ptg_phi + dphi) - shift);

                // Make sure that the full ring is covered (healpy issue 968).
                if (fullcircle && (ip_hi - ip_lo < nr - 1)) {
                    if (ip_lo > 0)
                        --ip_lo;
                    else
                        ++ip_hi;
                }

                if (fct > 1) {
                    while ((ip_lo <= ip_hi) &&
                           check_pixel_ring(hpx, &hpx2, ip_lo, nr, ipix1, fct, &disk, cpix))
                        ++ip_lo;
                    while ((ip_hi > ip_lo) &&
                           check_pixel_ring(hpx, &hpx2, ip_hi, nr, ipix1, fct, &disk, cpix))
                        --ip_hi;
                }

                if (ip_lo <= ip_hi) {
                    if (ip_hi >= nr) {
                        ip_lo -= nr;
                        ip_hi -= nr;
                    }
                    if (ip_lo < 0) {
                        i64rangeset_append(pixset, ipix1, ipix1 + ip_hi + 1, status, err);
                        if (!*status) goto cleanup_ring;
                        i64rangeset_append(pixset, ipix1 + ip_lo + nr, ipix2 + 1, status, err);
                        if (!*status) goto cleanup_ring;
                    } else {
                        i64rangeset_append(pixset, ipix1 + ip_lo, ipix1 + ip_hi + 1, status,
                                           err);
                        if (!*status) goto cleanup_ring;
                    }
                }
            }
        }
        if ((rlat2 >= HPG_PI) && (irmax + 1 < 4 * hpx->nside)) {  // south pole in the disk
            int64_t sp, rp;
            bool dummy;
            get_ring_info_small(hpx, irmax + 1, &sp, &rp, &dummy);
            i64rangeset_append(pixset, sp, hpx->npix, status, err);
            if (!*status) goto cleanup_ring;
        }
    cleanup_ring:;
    } else {                     // scheme == NEST
        if (radius >= HPG_PI) {  // disk covers the whole sphere
            i64rangeset_append(pixset, 0, hpx->npix, status, err);
            return;
        }

        int omax =
            hpx->order + (inclusive ? ilog2(fact) : 0);  // the order up to which we test
        pointing ptg = {ptg_theta, ptg_phi};
        vec3 cen;
        vec3_from_pointing(&ptg, &cen);
        // The sine of HPG_PI is not zero, but this is the south pole, and rings of pixels that
        // are centered on it have to be either inside or outside.
        if (ptg_theta == HPG_PI) cen.x = cen.y = 0.0;

        search_circle circle = {{{cen.x, cen.y, cen.z}, 0.0, 0.0, 0.0}, radius, false};
        circle.small = (radius < SMALL_RADIUS);
        circle.disk.center = circle.small ? chord2_from_angle(radius) : hpg_cos(radius);
        search_shape shape = {circle_set_order, circle_get_zones, &circle};
        double extent = radius + (inclusive ? order_pixrad[omax] : 0.0);
        search_nest(hpx, &shape, &cen, extent, omax, inclusive, pixset, status, err);
    }
}

void xyf2loc(double x, double y, int face, double *z, double *phi, double *sth,
             bool *have_sth) {
    *have_sth = false;
    double jr = jrll[face] - x - y;
    double nr;
    if (jr < 1) {
        nr = jr;
        double tmp = nr * nr / 3.;
        *z = 1 - tmp;
        if (*z > 0.99) {
            *sth = sqrt(tmp * (2.0 - tmp));
            *have_sth = true;
        }
    } else if (jr > 3) {
        nr = 4 - jr;
        double tmp = nr * nr / 3.;
        *z = tmp - 1;
        if (*z < -0.99) {
            *sth = sqrt(tmp * (2. - tmp));
            *have_sth = true;
        }
    } else {
        nr = 1;
        *z = (2 - jr) * 2. / 3.;
    }

    double tmp = jpll[face] * nr + x - y;
    if (tmp < 0) tmp += 8;
    if (tmp >= 8) tmp -= 8;
    *phi = (nr < 1e-15) ? 0 : (0.5 * HPG_HALFPI * tmp) / nr;
}

void locToVec3(double z, double phi, double sth, bool have_sth, vec3 *vec) {
    double sp, cp;
    sth = get_sth(z, sth, have_sth);
    vsincos(phi, &sp, &cp);
    vec->x = sth * cp;
    vec->y = sth * sp;
    vec->z = z;
}

void boundaries(healpix_info *hpx, int64_t pix, size_t step, pointingarr *out, int *status) {
    *status = 1;

    if (out->size < 4 * step) {
        *status = 0;
        return;
    }

    int ix, iy, face;
    pix2xyf(hpx, pix, &ix, &iy, &face);
    double dc = 0.5 / hpx->nside;
    double xc = (ix + 0.5) / hpx->nside;
    double yc = (iy + 0.5) / hpx->nside;
    double d = 1.0 / (step * hpx->nside);
    for (size_t i = 0; i < step; i++) {
        double z[4], phi[4], sth[4] = {0.0}, theta[4];
        bool have_sth[4] = {false};
        double x[4] = {xc + dc - i * d, xc - dc, xc - dc + i * d, xc + dc};
        double y[4] = {yc + dc, yc + dc - i * d, yc - dc, yc - dc + i * d};
        for (int j = 0; j < 4; j++)
            xyf2loc(x[j], y[j], face, &z[j], &phi[j], &sth[j], &have_sth[j]);
        for (int j = 0; j < 4; j++) sth[j] = get_sth(z[j], sth[j], have_sth[j]);
        for (int j = 0; j < 4; j++) theta[j] = vatan2p(sth[j], z[j]);
        for (int j = 0; j < 4; j++) {
            out->data[i + j * step].theta = theta[j];
            out->data[i + j * step].phi = phi[j];
        }
    }
}

const int nb_xoffset[] = {-1, -1, 0, 1, 1, 1, 0, -1};
const int nb_yoffset[] = {0, 1, 1, 1, 0, -1, -1, -1};
const int nb_facearray[][12] = {{8, 9, 10, 11, -1, -1, -1, -1, 10, 11, 8, 9},  // S
                                {5, 6, 7, 4, 8, 9, 10, 11, 9, 10, 11, 8},      // SE
                                {-1, -1, -1, -1, 5, 6, 7, 4, -1, -1, -1, -1},  // E
                                {4, 5, 6, 7, 11, 8, 9, 10, 11, 8, 9, 10},      // SW
                                {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},        // center
                                {1, 2, 3, 0, 0, 1, 2, 3, 5, 6, 7, 4},          // NE
                                {-1, -1, -1, -1, 7, 4, 5, 6, -1, -1, -1, -1},  // W
                                {3, 0, 1, 2, 3, 0, 1, 2, 4, 5, 6, 7},          // NW
                                {2, 3, 0, 1, -1, -1, -1, -1, 0, 1, 2, 3}};     // N
const int nb_swaparray[][3] = {{0, 0, 3},                                      // S
                               {0, 0, 6},                                      // SE
                               {0, 0, 0},                                      // E
                               {0, 0, 5},                                      // SW
                               {0, 0, 0},                                      // center
                               {5, 0, 0},                                      // NE
                               {0, 0, 0},                                      // W
                               {6, 0, 0},                                      // NW
                               {3, 0, 0}};                                     // N

void neighbors(healpix_info *hpx, int64_t pix, i64stack *result, int *status, char *err) {
    *status = 1;
    if (result->size < 8) {
        snprintf(err, ERR_SIZE, "result stack of insufficient size.");
        *status = 0;
        return;
    }

    int ix, iy, face_num;
    pix2xyf(hpx, pix, &ix, &iy, &face_num);

    const int64_t nsm1 = hpx->nside - 1;
    if ((ix > 0) && (ix < nsm1) && (iy > 0) && (iy < nsm1)) {
        if (hpx->scheme == RING) {
            for (int m = 0; m < 8; m++) {
                result->data[m] =
                    xyf2ring(hpx, ix + nb_xoffset[m], iy + nb_yoffset[m], face_num);
            }
        } else {
            int64_t fpix = (int64_t)face_num << (2 * hpx->order);
            int64_t px0 = spread_bits64(ix), py0 = spread_bits64(iy) << 1;
            int64_t pxp = spread_bits64(ix + 1), pyp = spread_bits64(iy + 1) << 1;
            int64_t pxm = spread_bits64(ix - 1), pym = spread_bits64(iy - 1) << 1;

            result->data[0] = fpix + pxm + py0;
            result->data[1] = fpix + pxm + pyp;
            result->data[2] = fpix + px0 + pyp;
            result->data[3] = fpix + pxp + pyp;
            result->data[4] = fpix + pxp + py0;
            result->data[5] = fpix + pxp + pym;
            result->data[6] = fpix + px0 + pym;
            result->data[7] = fpix + pxm + pym;
        }
    } else {
        for (int i = 0; i < 8; i++) {
            int x = ix + nb_xoffset[i], y = iy + nb_yoffset[i];
            int nbnum = 4;
            if (x < 0) {
                x += hpx->nside;
                nbnum--;
            } else if (x >= hpx->nside) {
                x -= hpx->nside;
                nbnum++;
            }
            if (y < 0) {
                y += hpx->nside;
                nbnum -= 3;
            } else if (y >= hpx->nside) {
                y -= hpx->nside;
                nbnum += 3;
            }

            int f = nb_facearray[nbnum][face_num];
            if (f >= 0) {
                int bits = nb_swaparray[nbnum][face_num >> 2];
                if (bits & 1) x = hpx->nside - x - 1;
                if (bits & 2) y = hpx->nside - y - 1;
                if (bits & 4) {
                    int64_t temp = x;
                    x = y;
                    y = temp;
                }
                result->data[i] = xyf2pix(hpx, x, y, f);
            } else {
                result->data[i] = -1;
            }
        }
    }
}

static void get_circle_q12(vec3arr *point, size_t q1, size_t q2, vec3 *center,
                           double *cosrad) {
    vec3_add(&point->data[q1], &point->data[q2], center);
    vec3_normalize(center);
    *cosrad = vec3_dotprod(&point->data[q1], center);
    for (size_t i = 0; i < q1; i++) {
        if (vec3_dotprod(&point->data[i], center) <
            *cosrad) {  // point outside the current circle
            vec3 v1, v2;
            vec3_subtract(&point->data[q1], &point->data[i], &v1);
            vec3_subtract(&point->data[q2], &point->data[i], &v2);
            vec3_crossprod(&v1, &v2, center);
            vec3_normalize(center);
            *cosrad = vec3_dotprod(&point->data[i], center);
            if (*cosrad < 0) {
                vec3_flip(center);
                *cosrad = -*cosrad;
            }
        }
    }
}

static void get_circle_q(vec3arr *point, size_t q, vec3 *center, double *cosrad) {
    vec3_add(&point->data[0], &point->data[q], center);
    vec3_normalize(center);
    *cosrad = vec3_dotprod(&point->data[0], center);
    for (size_t i = 1; i < q; i++) {
        if (vec3_dotprod(&point->data[i], center) <
            *cosrad) {  // point outside the current circle
            get_circle_q12(point, i, q, center, cosrad);
        }
    }
}

static void find_enclosing_circle(vec3arr *point, vec3 *center, double *cosrad) {
    size_t np = point->size;
    vec3_add(&point->data[0], &point->data[1], center);
    vec3_normalize(center);
    *cosrad = vec3_dotprod(&point->data[0], center);
    for (size_t i = 2; i < np; i++) {
        if (vec3_dotprod(&point->data[i], center) <
            *cosrad) {  // point outside the current circle
            get_circle_q(point, i, center, cosrad);
        }
    }
}

/*
 * Pixels in the intersection of a set of disks.  The colatitude range [theta_lo, theta_hi]
 * must contain all of the intersection, and is used to limit the rings that are searched with
 * ring ordering.
 */
void query_multidisc(healpix_info *hpx, vec3arr *norm, double *rad, double theta_lo,
                     double theta_hi, const vec3 *bound_cen, double bound_radius, int fact,
                     i64rangeset *pixset, int *status, char *err) {
    *status = 1;
    bool inclusive = (fact != 0);
    size_t nv = norm->size;
    // this does not alter the storage
    pixset->stack->size = 0;

    if (hpx->scheme == NEST && nv <= SEARCH_MAX_DISKS) {
        int omax = hpx->order + (inclusive ? ilog2(fact) : 0);
        search_disks disks;
        disks.radius = rad;
        disks.ndisks = (int)nv;
        for (size_t i = 0; i < nv; i++) {
            zone_disk disk = {
                {norm->data[i].x, norm->data[i].y, norm->data[i].z}, 0.0, 0.0, 0.0};
            disk.center = hpg_cos(rad[i]);
            disks.disks[i] = disk;
        }
        search_shape shape = {disks_set_order, disks_get_zones, &disks};
        double extent = bound_radius + (inclusive ? order_pixrad[omax] : 0.0);
        search_nest(hpx, &shape, bound_cen, extent, omax, inclusive, pixset, status, err);
        return;
    }

    if (hpx->scheme == RING) {
        dblarr *z0 = NULL, *xa = NULL, *cosrbig = NULL;
        disk_limit *disks = NULL;
        pointingarr *ptg = NULL;
        i64stack *cpix = NULL;
        i64rangeset *tr = NULL;
        int64_t fct = 1;
        if (inclusive) {
            fct = fact;
        }
        healpix_info hpx2;
        double rpsmall, rpbig;
        if (fct > 1) {
            hpx2 = healpix_info_from_nside(fct * hpx->nside, RING);
            rpsmall = max_pixrad(&hpx2);
            rpbig = max_pixrad(hpx);
        } else {
            rpsmall = rpbig = inclusive ? max_pixrad(hpx) : 0;
        }

        tr = i64rangeset_new(status, err);
        if (!*status) goto cleanup_ring;

        // One extra ring on each side allows for rounding.
        int64_t irmin = 1, irmax = 4 * hpx->nside - 1;
        if (theta_lo - rpbig > 0.0)
            irmin = i64max(irmin, ring_above_theta(hpx, theta_lo - rpbig) - 1);
        if (theta_hi + rpbig < HPG_PI)
            irmax = i64min(irmax, ring_above_theta(hpx, theta_hi + rpbig) + 2);
        z0 = dblarr_new(nv, status, err);
        if (!*status) goto cleanup_ring;
        xa = dblarr_new(nv, status, err);
        if (!*status) goto cleanup_ring;
        disks = (disk_limit *)malloc(nv * sizeof(disk_limit));
        if (disks == NULL) {
            snprintf(err, ERR_SIZE, "Could not allocate array memory.");
            *status = 0;
            goto cleanup_ring;
        }
        cosrbig = dblarr_new(nv, status, err);
        if (!*status) goto cleanup_ring;
        ptg = pointingarr_new(nv, status, err);
        if (!*status) goto cleanup_ring;
        cpix = i64stack_new(nv, status, err);
        if (!*status) goto cleanup_ring;

        size_t counter = 0;
        for (size_t i = 0; i < nv; i++) {
            double rsmall = rad[i] + rpsmall;
            if (rsmall < HPG_PI) {
                double rbig = dblmin(HPG_PI, rad[i] + rpbig);
                pointing pnt;
                pointing_from_vec3(&norm->data[i], &pnt);
                cosrbig->data[counter] = hpg_cos(rbig);
                double cth = hpg_cos(pnt.theta);
                disk_limit disk = {cth, hpg_sin(pnt.theta), pnt.phi, hpg_cos(rsmall), false};
                disks[counter] = disk;
                z0->data[counter] = cth;
                if (fct > 1) {
                    cpix->data[counter] = ang2pix(hpx, pnt.theta, pnt.phi);
                }
                // An edge along the equator includes the pixels there, in spite of rounding.
                xa->data[counter] = 1.0 / ((disk.sth < 1e-15) ? 0.0 : disk.sth);
                ptg->data[counter].theta = pnt.theta;
                ptg->data[counter].phi = pnt.phi;
                counter++;

                double rlat1 = pnt.theta - rsmall;
                int64_t irmin_t = (rlat1 <= 0) ? 1 : ring_above_theta(hpx, rlat1) + 1;

                if ((fct > 1) && (rlat1 > 0)) irmin_t = i64max((int64_t)1, irmin_t - 1);

                double rlat2 = pnt.theta + rsmall;
                int64_t irmax_t =
                    (rlat2 >= HPG_PI) ? 4 * hpx->nside - 1 : ring_above_theta(hpx, rlat2);

                if ((fct > 1) && (rlat2 < HPG_PI))
                    irmax_t = i64min(4 * hpx->nside - 1, irmax_t + 1);

                if (irmax_t < irmax) irmax = irmax_t;
                if (irmin_t > irmin) irmin = irmin_t;
            }
        }

        for (int64_t iz = irmin; iz <= irmax; iz++) {
            double z = ring2z(hpx, iz);
            double sth = ring2sth(hpx, iz);  // 1 - z * z is inaccurate near the poles
            int64_t ipix1, nr;
            bool shifted;
            get_ring_info_small(hpx, iz, &ipix1, &nr, &shifted);
            double shift = shifted ? 0.5 : 0.;
            tr->stack->size = 0;
            i64rangeset_append(tr, ipix1, ipix1 + nr, status, err);
            if (!*status) goto cleanup_ring;
            for (size_t j = 0; j < counter; j++) {
                double x = (cosrbig->data[j] - z * z0->data[j]) * xa->data[j];
                double ysq = sth * sth - x * x;
                if (ysq > 0) {
                    double dphi = hpg_atan2(sqrt(ysq), x);
                    int64_t ip_lo =
                        (int64_t)floor((nr * HPG_INV_TWOPI) * (ptg->data[j].phi - dphi) -
                                       shift) +
                        1;
                    int64_t ip_hi = (int64_t)floor(
                        (nr * HPG_INV_TWOPI) * (ptg->data[j].phi + dphi) - shift);
                    if (fct > 1) {
                        while ((ip_lo <= ip_hi) &&
                               check_pixel_ring(hpx, &hpx2, ip_lo, nr, ipix1, fct, &disks[j],
                                                cpix->data[j]))
                            ++ip_lo;
                        while ((ip_hi > ip_lo) &&
                               check_pixel_ring(hpx, &hpx2, ip_hi, nr, ipix1, fct, &disks[j],
                                                cpix->data[j]))
                            --ip_hi;
                    }
                    if (ip_hi >= nr) {
                        ip_lo -= nr;
                        ip_hi -= nr;
                    }
                    if (ip_lo < 0) {
                        i64rangeset_remove(tr, ipix1 + ip_hi + 1, ipix1 + ip_lo + nr, status,
                                           err);
                    } else {
                        i64rangeset_intersect(tr, ipix1 + ip_lo, ipix1 + ip_hi + 1, status,
                                              err);
                    }
                }
                if (!*status) goto cleanup_ring;
            }
            i64rangeset_append_i64rangeset(pixset, tr, status, err);
            if (!*status) goto cleanup_ring;
        }

    cleanup_ring:
        if (z0 != NULL) dblarr_delete(z0);
        if (xa != NULL) dblarr_delete(xa);
        if (disks != NULL) free(disks);
        if (cosrbig != NULL) dblarr_delete(cosrbig);
        if (ptg != NULL) pointingarr_delete(ptg);
        if (tr != NULL) i64rangeset_delete(tr);
        if (cpix != NULL) i64stack_delete(cpix);

    } else {  // scheme == NEST
        dblarr *crlimit0[MAX_ORDER + 1];
        dblarr *crlimit1[MAX_ORDER + 1];
        dblarr *crlimit2[MAX_ORDER + 1];
        i64stack *stk = NULL;
        int *active = NULL;
        int nactive[MAX_ORDER + 2];

        for (int o = 0; o <= MAX_ORDER; o++) {
            crlimit0[o] = NULL;
            crlimit1[o] = NULL;
            crlimit2[o] = NULL;
        }

        int oplus = 0;
        if (inclusive) {
            oplus = ilog2(fact);
        }
        int omax = hpx->order + oplus;  // the order up to which we test

        // The disks to check for the pixels at each order; the search is depth-first and so
        // these are set by the parent of the current pixel.
        active = (int *)malloc((omax + 2) * nv * sizeof(int));
        if (active == NULL) {
            snprintf(err, ERR_SIZE, "Could not allocate array memory.");
            *status = 0;
            goto cleanup_nest;
        }
        stk = i64stack_new(2 * (12 + 3 * omax), status, err);
        if (!*status) goto cleanup_nest;
        double extent = bound_radius;
        if (inclusive) {
            healpix_info hpxmax = healpix_info_from_order(omax, NEST);
            extent += max_pixrad(&hpxmax);
        }
        int ostart = push_start_pixels(hpx, bound_cen, extent, stk, status, err);
        if (!*status) goto cleanup_nest;

        for (size_t i = 0; i < nv; i++) active[ostart * nv + i] = (int)i;
        nactive[ostart] = (int)nv;

        // TODO: ignore all disks with radius>=pi

        struct healpix_info base[MAX_ORDER + 1];
        for (int o = ostart; o <= omax; o++) {  // prepare data at the required orders
            base[o] = healpix_info_from_order(o, NEST);
            crlimit0[o] = dblarr_new(nv, status, err);
            if (!*status) goto cleanup_nest;
            crlimit1[o] = dblarr_new(nv, status, err);
            if (!*status) goto cleanup_nest;
            crlimit2[o] = dblarr_new(nv, status, err);
            if (!*status) goto cleanup_nest;

            double dr = max_pixrad(&base[o]);  // safety distance

            for (size_t i = 0; i < nv; i++) {
                crlimit0[o]->data[i] = (rad[i] + dr >= HPG_PI) ? -2.0 : hpg_cos(rad[i] + dr);
                // Allow for the rounding of the cosine, so that no pixels are missed.
                if (rad[i] + dr < SMALL_RADIUS) crlimit0[o]->data[i] -= 1e-15;
                crlimit1[o]->data[i] =
                    (o == ostart) ? hpg_cos(rad[i]) : crlimit1[ostart]->data[i];
                crlimit2[o]->data[i] = (rad[i] - dr < 0.) ? 1.0 : hpg_cos(rad[i] - dr);
            }
        }

        int stacktop = 0;  // a place to save a stack position
        while (stk->size > 0) {
            // pop current pixel number and order from the stack
            int64_t pix, temp;
            i64stack_pop_pair(stk, &pix, &temp, status, err);
            if (!*status) goto cleanup_nest;
            int o = (int)temp;
            vec3 pv = pix2vec_inline(&base[o], pix);

            // The disks that contain all of the parent pixel also contain all of this one,
            // so only the others need to be checked.
            const int *check = &active[o * nv];
            int *check_next = &active[(o + 1) * nv];
            int ncheck_next = 0;
            int zone = 3;
            for (int k = 0; k < nactive[o]; k++) {
                int i = check[k];
                double crad = vec3_dotprod(&pv, &norm->data[i]);
                if (crad < crlimit0[o]->data[i]) goto bailout;
                if (crad < crlimit1[o]->data[i]) {
                    zone = 1;
                } else if (crad < crlimit2[o]->data[i]) {
                    zone = intmin(zone, 2);
                } else {
                    continue;
                }
                check_next[ncheck_next++] = i;
            }
            nactive[o + 1] = ncheck_next;
            check_pixel_nest(o, hpx->order, omax, zone, pixset, pix, stk, inclusive, &stacktop,
                             status, err);
            if (!*status) goto cleanup_nest;
        bailout:;
        }
    cleanup_nest:
        for (int o = 0; o <= MAX_ORDER; o++) {
            if (crlimit0[o] != NULL) dblarr_delete(crlimit0[o]);
            if (crlimit1[o] != NULL) dblarr_delete(crlimit1[o]);
            if (crlimit2[o] != NULL) dblarr_delete(crlimit2[o]);
        }
        if (active != NULL) free(active);
        if (stk != NULL) i64stack_delete(stk);
    }
}

/*
 * Non-convex (simple) polygon support.
 *
 * The polygon is a closed loop of great-circle edges.  The interior is taken to be
 * the smaller of the two regions bounded by the loop (matching the convex code, which
 * is independent of vertex ordering).  Internally the vertices are re-ordered so that
 * the interior lies to the left of each edge, i.e. on the positive side of each edge
 * normal a x b.
 *
 * The search is a NEST-ordered descent as in query_multidisc/query_box_vec, with two
 * additions that make it fast for polygons with many vertices:
 *
 *   1. Each node carries the list of edges that come within max_pixrad of its center
 *      (exact point-to-arc distance).  Children only test the edges in their parent's
 *      list, so deep in the tree only a handful of edges are ever examined.  A node
 *      whose list is empty does not touch the boundary and is fully inside or outside.
 *
 *   2. The inside/outside status of a node center is inherited from its parent: the
 *      status flips once for each edge crossed by the short arc from the parent center
 *      to the child center.  That arc lies within the parent's safety disc, so only the
 *      parent's edge list needs to be tested.  The 12 base pixels get their status from
 *      a reference point known to be inside the polygon.
 */

typedef struct poly_edge {
    vec3 a, b;           /* endpoints */
    vec3 n;              /* unit normal of a x b; interior on the positive side */
    vec3 ta, tb;         /* v.ta >= 0 && v.tb >= 0  <=>  v projects onto the arc */
    vec3 mid;            /* a + b (not normalized); the arc lies in the hemisphere mid.v > 0 */
    vec3 c;              /* normalized mid, center of bounding cap */
    double cos_h, sin_h; /* cos/sin of the half-length of the arc */
} poly_edge;

/* The z extent of an edge, used to find pairs of edges which may cross. */
typedef struct poly_zrange {
    double lo, hi;
    size_t edge;
} poly_zrange;

static int poly_zrange_compare(const void *a, const void *b) {
    double lo_a = ((const poly_zrange *)a)->lo, lo_b = ((const poly_zrange *)b)->lo;
    return (lo_a > lo_b) - (lo_a < lo_b);
}

typedef struct poly_node {
    int64_t pix;
    int order;
    bool root;          /* base pixel: status taken from base_inside[] */
    bool parent_inside; /* status of the parent center */
    vec3 parent_center;
    size_t par_off, par_cnt; /* parent's edge list in the edge-index stack */
} poly_node;

typedef struct poly_nodestack {
    size_t size, allocated;
    poly_node *data;
} poly_nodestack;

static bool poly_nodestack_push(poly_nodestack *stk, const poly_node *node, int *status,
                                char *err) {
    if (stk->size == stk->allocated) {
        size_t newsize = (stk->allocated == 0) ? 64 : 2 * stk->allocated;
        poly_node *newdata = (poly_node *)realloc(stk->data, newsize * sizeof(poly_node));
        if (newdata == NULL) {
            snprintf(err, ERR_SIZE, "Could not allocate polygon node stack.");
            *status = 0;
            return false;
        }
        stk->data = newdata;
        stk->allocated = newsize;
    }
    stk->data[stk->size++] = *node;
    return true;
}

static bool poly_reserve_edges(size_t **elist, size_t *ealloc, size_t need, int *status,
                               char *err) {
    if (need <= *ealloc) return true;
    size_t newsize = *ealloc;
    while (newsize < need) newsize *= 2;
    size_t *newdata = (size_t *)realloc(*elist, newsize * sizeof(size_t));
    if (newdata == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate polygon edge list.");
        *status = 0;
        return false;
    }
    *elist = newdata;
    *ealloc = newsize;
    return true;
}

static void poly_edge_init(poly_edge *e, const vec3 *a, const vec3 *b) {
    e->a = *a;
    e->b = *b;
    vec3_crossprod_near(a, b, &e->n);
    double nn = vec3_length(&e->n);
    vec3_scale(&e->n, 1.0 / nn, &e->n);
    vec3_crossprod(&e->n, a, &e->ta);
    vec3_crossprod(b, &e->n, &e->tb);
    vec3 mid;
    vec3_add(a, b, &mid);
    e->mid = mid;
    vec3_scale(&mid, 1.0 / vec3_length(&mid), &e->c);
    double half = 0.5 * vec3_angle(a, b);
    e->cos_h = hpg_cos(half);
    e->sin_h = hpg_sin(half);
}

/* Is the arc within angular distance dr of the unit vector v? */
static inline bool poly_edge_near(const poly_edge *e, const vec3 *v, double chord2,
                                  double sindr) {
    if (vec3_dotprod(v, &e->ta) >= 0.0 && vec3_dotprod(v, &e->tb) >= 0.0) {
        return fabs(vec3_dotprod(v, &e->n)) <= sindr;
    }
    // Compare chord lengths because cos(dr) rounds to 1 for the smallest pixels.
    vec3 da, db;
    vec3_subtract(v, &e->a, &da);
    vec3_subtract(v, &e->b, &db);
    return (vec3_dotprod(&da, &da) <= chord2) || (vec3_dotprod(&db, &db) <= chord2);
}

/* Exact angular distance from v to the arc. */
static double poly_edge_dist(const poly_edge *e, const vec3 *v) {
    if (vec3_dotprod(v, &e->ta) >= 0.0 && vec3_dotprod(v, &e->tb) >= 0.0) {
        double s = fabs(vec3_dotprod(v, &e->n));
        return hpg_asin(s > 1.0 ? 1.0 : s);
    }
    double da = vec3_angle(v, &e->a), db = vec3_angle(v, &e->b);
    return (da < db) ? da : db;
}

/*
 * Does the short arc p->q (angle <= pi/2) cross edge e?
 *
 * Half-open conventions make the parity consistent when the path passes exactly
 * through a polygon vertex (a vertex on the path plane counts as the positive side)
 * or when a point lies exactly on an edge (it counts as outside).
 */
static inline bool poly_arc_crosses(const vec3 *p, const vec3 *q, const vec3 *npq,
                                    const vec3 *mpq, const poly_edge *e) {
    bool sa = vec3_dotprod(npq, &e->a) >= 0.0, sb = vec3_dotprod(npq, &e->b) >= 0.0;
    if (sa == sb) return false;
    /* A point exactly on an edge counts as outside, matching query_multidisc. */
    bool sp = vec3_dotprod(&e->n, p) > 0.0, sq = vec3_dotprod(&e->n, q) > 0.0;
    if (sp == sq) return false;
    /* The two great circles meet at +/- x; each arc contains exactly one of them. */
    vec3 x;
    vec3_crossprod(&e->n, npq, &x);
    return (vec3_dotprod(&x, &e->mid) > 0.0) == (vec3_dotprod(&x, mpq) > 0.0);
}

/* Parity of edge crossings along p->q (angle <= pi/2) for a set of edges. */
static bool poly_segment_parity(const vec3 *p, const vec3 *q, const poly_edge *edges,
                                const size_t *idx, size_t cnt) {
    vec3 npq;
    vec3_crossprod_near(p, q, &npq);
    vec3 mpq;
    vec3_add(p, q, &mpq);
    bool parity = false;
    for (size_t k = 0; k < cnt; k++) {
        const poly_edge *e = (idx == NULL) ? &edges[k] : &edges[idx[k]];
        if (poly_arc_crosses(p, q, &npq, &mpq, e)) parity = !parity;
    }
    return parity;
}

/*
 * Is the segment p->q (nearly) coplanar with one of the edges?  Then the crossing test
 * is numerically meaningless.  This happens in practice because HEALPix pixel centers
 * lie exactly on some meridians (e.g. phi = 0), which are common polygon edges.
 */
static bool poly_segment_degenerate(const vec3 *p, const vec3 *q, const poly_edge *edges,
                                    const size_t *idx, size_t cnt) {
    vec3 d;
    vec3_subtract(p, q, &d);
    double tol = 1e-8 * vec3_length(&d) + 1e-15;
    for (size_t k = 0; k < cnt; k++) {
        const poly_edge *e = (idx == NULL) ? &edges[k] : &edges[idx[k]];
        if (fabs(vec3_dotprod(&e->n, p)) < tol && fabs(vec3_dotprod(&e->n, q)) < tol)
            return true;
    }
    return false;
}

/*
 * Robust parity along p->q (angle <= pi/2).  If the direct path is degenerate, go via a
 * point w offset sideways from the midpoint.  w stays within |p-q| of p, so if p->q lies
 * in a disc of radius >= |p-q| about p (as for parent->child paths), so does the
 * dog-leg, and the same edge list applies.  The sign of each edge at w is computed
 * identically for both legs, so the parity is consistent.
 */
static bool poly_path_parity(const vec3 *p, const vec3 *q, const poly_edge *edges,
                             const size_t *idx, size_t cnt) {
    if (!poly_segment_degenerate(p, q, edges, idx, cnt))
        return poly_segment_parity(p, q, edges, idx, cnt);

    vec3 npq;
    vec3_crossprod_near(p, q, &npq);
    double nn = vec3_length(&npq);
    vec3 dpq;
    vec3_subtract(p, q, &dpq);
    double dist = vec3_length(&dpq);
    vec3 mid;
    vec3_add(p, q, &mid);
    vec3_scale(&mid, 0.5, &mid);
    static const double offsets[4] = {0.25, -0.25, 0.37, -0.37};
    vec3 w = mid;
    for (int i = 0; i < 4; i++) {
        double s = offsets[i] * dist / nn;
        w.x = mid.x + s * npq.x;
        w.y = mid.y + s * npq.y;
        w.z = mid.z + s * npq.z;
        vec3_scale(&w, 1.0 / vec3_length(&w), &w);
        if (!poly_segment_degenerate(p, &w, edges, idx, cnt) &&
            !poly_segment_degenerate(&w, q, edges, idx, cnt))
            break;
    }
    return poly_segment_parity(p, &w, edges, idx, cnt) !=
           poly_segment_parity(&w, q, edges, idx, cnt);
}

/* Parity along p->q against all edges, splitting the path if it is longer than pi/2. */
static bool poly_path_parity_all(const vec3 *p, const vec3 *q, const poly_edge *edges,
                                 size_t ne) {
    if (vec3_dotprod(p, q) >= 0.0) return poly_path_parity(p, q, edges, NULL, ne);
    vec3 m;
    vec3_add(p, q, &m);
    double mn = vec3_length(&m);
    if (mn < 1e-8) {
        /* (Nearly) antipodal: route through any point perpendicular to p. */
        vec3 axis = {0.0, 0.0, 0.0};
        if (fabs(p->x) <= fabs(p->y) && fabs(p->x) <= fabs(p->z))
            axis.x = 1.0;
        else if (fabs(p->y) <= fabs(p->z))
            axis.y = 1.0;
        else
            axis.z = 1.0;
        vec3_crossprod(p, &axis, &m);
        mn = vec3_length(&m);
    }
    vec3_scale(&m, 1.0 / mn, &m);
    return poly_path_parity(p, &m, edges, NULL, ne) !=
           poly_path_parity(&m, q, edges, NULL, ne);
}

/* Strict crossing test between two non-adjacent edges (touching is not flagged). */
static bool poly_edges_intersect(const poly_edge *e1, const poly_edge *e2) {
    /* Bounding-cap rejection; each half-length is < pi/2 so h1 + h2 < pi. */
    double cos_hsum = e1->cos_h * e2->cos_h - e1->sin_h * e2->sin_h;
    if (vec3_dotprod(&e1->c, &e2->c) < cos_hsum - 1e-15) return false;

    double s1 = vec3_dotprod(&e1->n, &e2->a), s2 = vec3_dotprod(&e1->n, &e2->b);
    if (!((s1 > 0.0 && s2 < 0.0) || (s1 < 0.0 && s2 > 0.0))) return false;
    double s3 = vec3_dotprod(&e2->n, &e1->a), s4 = vec3_dotprod(&e2->n, &e1->b);
    if (!((s3 > 0.0 && s4 < 0.0) || (s3 < 0.0 && s4 > 0.0))) return false;
    vec3 x;
    vec3_crossprod(&e1->n, &e2->n, &x);
    return (vec3_dotprod(&x, &e1->mid) > 0.0) == (vec3_dotprod(&x, &e2->mid) > 0.0);
}

/* Mirror of check_pixel_nest, using the polygon node stack. */
static void poly_check_pixel(int o, int order_, int omax, int zone, i64rangeset *pixset,
                             int64_t pix, poly_nodestack *stk, const poly_node *child_tmpl,
                             bool inclusive, size_t *stacktop, int *status, char *err) {
    *status = 1;
    if (zone == 0) return;

    poly_node child = *child_tmpl;
    child.order = o + 1;

    if (o < order_) {
        if (zone >= 3) {
            int sdist = 2 * (order_ - o);
            i64rangeset_append(pixset, pix << sdist, (pix + 1) << sdist, status, err);
        } else {
            for (int i = 0; i < 4; i++) {
                child.pix = 4 * pix + 3 - i;
                if (!poly_nodestack_push(stk, &child, status, err)) return;
            }
        }
    } else if (o > order_) {  // inclusive only
        if (zone >= 2) {
            i64rangeset_append_single(pixset, pix >> (2 * (o - order_)), status, err);
            stk->size = *stacktop;
        } else {
            if (o < omax) {
                for (int i = 0; i < 4; i++) {
                    child.pix = 4 * pix + 3 - i;
                    if (!poly_nodestack_push(stk, &child, status, err)) return;
                }
            } else {
                i64rangeset_append_single(pixset, pix >> (2 * (o - order_)), status, err);
                stk->size = *stacktop;
            }
        }
    } else {  // o == order_
        if (zone >= 2) {
            i64rangeset_append_single(pixset, pix, status, err);
        } else if (inclusive) {
            if (order_ < omax) {
                *stacktop = stk->size;
                for (int i = 0; i < 4; i++) {
                    child.pix = 4 * pix + 3 - i;
                    if (!poly_nodestack_push(stk, &child, status, err)) return;
                }
            } else {
                i64rangeset_append_single(pixset, pix, status, err);
            }
        }
    }
}

/* A circle that includes all of the vertices, and so also the polygon if it is small. */
static void bounding_cap(const vec3 *vv, size_t nv, vec3 *cen, double *radius) {
    *cen = vv[0];
    for (size_t i = 1; i < nv; i++) vec3_add(cen, &vv[i], cen);
    vec3_normalize(cen);
    *radius = 0.0;
    for (size_t i = 0; i < nv; i++) {
        double d = vec3_angle(cen, &vv[i]);
        if (d > *radius) *radius = d;
    }
    if (!(*radius < 1.0)) *radius = HPG_PI;
}

void query_polygon_simple_nonconvex(healpix_info *hpx, vec3arr *vertices, int fact,
                                    i64rangeset *pixset, int *status, char *err) {
    *status = 1;
    pixset->stack->size = 0;

    vec3 *vv = NULL;
    poly_edge *edges = NULL;
    size_t *elist = NULL;
    poly_zrange *zranges = NULL;
    poly_nodestack stk = {0, 0, NULL};
    i64stack *start = NULL;

    if (hpx->scheme == RING) {
        snprintf(err, ERR_SIZE, "Non-convex polygons are only supported with nest ordering.");
        *status = 0;
        return;
    }

    /* Copy vertices, dropping consecutive duplicates (including last == first). */
    size_t nin = vertices->size;
    vv = (vec3 *)malloc(nin * sizeof(vec3));
    if (vv == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate array memory.");
        *status = 0;
        goto cleanup;
    }
    size_t nv = 0;
    for (size_t i = 0; i < nin; i++) {
        vec3 v = vertices->data[i];
        double vn = vec3_length(&v);
        vec3_scale(&v, 1.0 / vn, &v);
        if (nv > 0 && vec3_angle(&v, &vv[nv - 1]) < 1e-12) continue;
        vv[nv++] = v;
    }
    while (nv > 1 && vec3_angle(&vv[nv - 1], &vv[0]) < 1e-12) nv--;
    if (nv < 3) {
        snprintf(err, ERR_SIZE, "Polygon does not have enough distinct vertices.");
        *status = 0;
        goto cleanup;
    }

    /* Edge validity and orientation from the turning angles (Gauss-Bonnet). */
    double turn_sum = 0.0;
    for (size_t i = 0; i < nv; i++) {
        const vec3 *a = &vv[(i + nv - 1) % nv], *b = &vv[i], *c = &vv[(i + 1) % nv];
        if (vec3_dotprod(a, b) <= -1.0 + 1e-12) {
            snprintf(err, ERR_SIZE, "Polygon edge is too long (>= 180 degrees).");
            *status = 0;
            goto cleanup;
        }
        vec3 nin_, nout, tin, tout, tc;
        vec3_crossprod_near(a, b, &nin_);
        vec3_crossprod_near(b, c, &nout);
        vec3_crossprod(&nin_, b, &tin);
        vec3_crossprod(&nout, b, &tout);
        vec3_crossprod(&tin, &tout, &tc);
        double turn = hpg_atan2(vec3_dotprod(&tc, b), vec3_dotprod(&tin, &tout));
        if (fabs(turn) > HPG_PI - 1e-9) {
            snprintf(err, ERR_SIZE, "Polygon is not simple (edges double back at a vertex).");
            *status = 0;
            goto cleanup;
        }
        turn_sum += turn;
    }
    /* Area to the left is 2*pi - turn_sum; make the interior the smaller region. */
    if (turn_sum < 0.0) {
        for (size_t i = 0, j = nv - 1; i < j; i++, j--) {
            vec3 tmp = vv[i];
            vv[i] = vv[j];
            vv[j] = tmp;
        }
    }

    size_t ne = nv;
    edges = (poly_edge *)malloc(ne * sizeof(poly_edge));
    if (edges == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate array memory.");
        *status = 0;
        goto cleanup;
    }
    for (size_t i = 0; i < ne; i++) poly_edge_init(&edges[i], &vv[i], &vv[(i + 1) % nv]);

    /*
     * Simplicity: no two non-adjacent edges may cross.  With the edges sorted by the lower
     * limit in z of their bounding caps, each edge only has to be compared to the edges that
     * follow until they start above its upper limit.
     */
    zranges = (poly_zrange *)malloc(ne * sizeof(poly_zrange));
    if (zranges == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate array memory.");
        *status = 0;
        goto cleanup;
    }
    for (size_t i = 0; i < ne; i++) {
        const poly_edge *e = &edges[i];
        double theta = hpg_atan2(sqrt(e->c.x * e->c.x + e->c.y * e->c.y), e->c.z);
        double half = hpg_atan2(e->sin_h, e->cos_h);
        zranges[i].lo = (theta + half < HPG_PI) ? hpg_cos(theta + half) - 1e-14 : -2.0;
        zranges[i].hi = (theta - half > 0.0) ? hpg_cos(theta - half) + 1e-14 : 2.0;
        zranges[i].edge = i;
    }
    qsort(zranges, ne, sizeof(poly_zrange), poly_zrange_compare);
    for (size_t k = 0; k < ne; k++) {
        for (size_t l = k + 1; l < ne && zranges[l].lo <= zranges[k].hi; l++) {
            size_t i = zranges[k].edge, j = zranges[l].edge;
            if (i > j) {
                i = zranges[l].edge;
                j = zranges[k].edge;
            }
            if (j == i + 1 || (i == 0 && j == ne - 1)) continue;  // adjacent
            if (poly_edges_intersect(&edges[i], &edges[j])) {
                snprintf(err, ERR_SIZE, "Polygon is not simple (edges %zu and %zu cross).", i,
                         j);
                *status = 0;
                goto cleanup;
            }
        }
    }

    /* Reference point just inside edge 0. */
    vec3 ref;
    {
        vec3 m = edges[0].c;
        double dmin = HPG_PI;
        for (size_t k = 1; k < ne; k++) {
            double d = poly_edge_dist(&edges[k], &m);
            if (d < dmin) dmin = d;
        }
        if (dmin <= 1e-15) {
            snprintf(err, ERR_SIZE, "Polygon is not simple (edges touch).");
            *status = 0;
            goto cleanup;
        }
        double delta = 0.5 * dmin;
        if (delta > 0.1) delta = 0.1;
        ref.x = hpg_cos(delta) * m.x + hpg_sin(delta) * edges[0].n.x;
        ref.y = hpg_cos(delta) * m.y + hpg_sin(delta) * edges[0].n.y;
        ref.z = hpg_cos(delta) * m.z + hpg_sin(delta) * edges[0].n.z;
    }

    bool inclusive = (fact != 0);
    int oplus = inclusive ? ilog2(fact) : 0;
    int omax = hpx->order + oplus;

    struct healpix_info base[MAX_ORDER + 1];
    double chord2[MAX_ORDER + 1], sindr[MAX_ORDER + 1];
    for (int o = 0; o <= omax; o++) {
        base[o] = healpix_info_from_order(o, NEST);
        double dr = max_pixrad(&base[o]) * (1.0 + 1e-10) + 1e-15;  // safety distance
        double chord = 2.0 * hpg_sin(0.5 * dr);
        chord2[o] = chord * chord;
        sindr[o] = hpg_sin(dr);
    }

    /* Edge-index stack; the root list is all edges. */
    size_t ealloc = 4 * ne + 64;
    elist = (size_t *)malloc(ealloc * sizeof(size_t));
    if (elist == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate polygon edge list.");
        *status = 0;
        goto cleanup;
    }
    for (size_t k = 0; k < ne; k++) elist[k] = k;
    size_t esize = ne;

    start = i64stack_new(24, status, err);
    if (!*status) goto cleanup;
    vec3 bound_cen;
    double bound_radius;
    bounding_cap(vv, nv, &bound_cen, &bound_radius);
    if (inclusive) bound_radius += 2.0 * max_pixrad(&base[omax]);
    int ostart = push_start_pixels(hpx, &bound_cen, bound_radius, start, status, err);
    if (!*status) goto cleanup;
    for (size_t i = 0; i < start->size; i += 2) {
        poly_node node = {0};
        node.pix = start->data[i];
        node.order = ostart;
        node.root = true;
        node.par_off = 0;
        node.par_cnt = ne;
        if (!poly_nodestack_push(&stk, &node, status, err)) goto cleanup;
    }

    size_t stacktop = 0;
    while (stk.size > 0) {
        poly_node node = stk.data[--stk.size];
        int o = node.order;

        /* Everything above the parent's list belongs to finished subtrees. */
        esize = node.par_off + node.par_cnt;

        vec3 v = pix2vec_inline(&base[o], node.pix);
        bool inside;
        if (node.root) {
            inside = !poly_path_parity_all(&ref, &v, edges, ne);  // ref is inside
        } else {
            bool flip = poly_path_parity(&node.parent_center, &v, edges, &elist[node.par_off],
                                         node.par_cnt);
            inside = node.parent_inside != flip;
        }

        if (!poly_reserve_edges(&elist, &ealloc, esize + node.par_cnt, status, err))
            goto cleanup;
        size_t my_off = esize, my_cnt = 0;
        for (size_t k = 0; k < node.par_cnt; k++) {
            size_t ie = elist[node.par_off + k];
            if (poly_edge_near(&edges[ie], &v, chord2[o], sindr[o]))
                elist[my_off + my_cnt++] = ie;
        }
        esize = my_off + my_cnt;

        int zone;
        if (my_cnt == 0)
            zone = inside ? 3 : 0;
        else
            zone = inside ? 2 : 1;

        poly_node child_tmpl = {0};
        child_tmpl.root = false;
        child_tmpl.parent_inside = inside;
        child_tmpl.parent_center = v;
        child_tmpl.par_off = my_off;
        child_tmpl.par_cnt = my_cnt;

        poly_check_pixel(o, hpx->order, omax, zone, pixset, node.pix, &stk, &child_tmpl,
                         inclusive, &stacktop, status, err);
        if (!*status) goto cleanup;
    }

cleanup:
    if (vv != NULL) free(vv);
    if (edges != NULL) free(edges);
    if (zranges != NULL) free(zranges);
    if (elist != NULL) free(elist);
    if (stk.data != NULL) free(stk.data);
    if (start != NULL) i64stack_delete(start);
}

/* Maximum distance (chord length) from the first vertex to the others. */
static double polygon_extent(const vec3arr *vv) {
    double extent2 = 0.0;
    for (size_t i = 1; i < vv->size; i++) {
        vec3 d;
        vec3_subtract(&vv->data[i], &vv->data[0], &d);
        double d2 = vec3_dotprod(&d, &d);
        if (d2 > extent2) extent2 = d2;
    }
    return sqrt(extent2);
}

/*
 * Is the polygon too small for the calculations with ring ordering?  The position of an edge
 * which is nearly parallel to the rings has an error of ~1e-16 / extent.
 */
bool polygon_needs_nest(healpix_info *hpx, pointingarr *vertex) {
    if (hpx->order < 0 || vertex->size < 3) return false;
    double extent2 = 0.0;
    double z0 = hpg_cos(vertex->data[0].theta), sth0 = hpg_sin(vertex->data[0].theta);
    for (size_t i = 1; i < vertex->size; i++) {
        const pointing *p = &vertex->data[i];
        double d2 = chord2_zsphi(hpg_cos(p->theta), hpg_sin(p->theta), p->phi, z0, sth0,
                                 vertex->data[0].phi);
        if (d2 > extent2) extent2 = d2;
    }
    return sqrt(extent2) * max_pixrad(hpx) < 3e-14;
}

void query_polygon(healpix_info *hpx, pointingarr *vertex, int fact, i64rangeset *pixset,
                   bool *used_nest, int *status, char *err) {
    *status = 1;
    *used_nest = false;

    bool inclusive = (fact != 0);
    size_t nv = vertex->size;
    size_t ncirc = inclusive ? nv + 1 : nv;
    vec3arr *vv = NULL, *normal = NULL;
    double *rad = NULL;

    if (nv < 3) {
        snprintf(err, ERR_SIZE, "Polygon does not have enough vertices.");
        *status = 0;
        return;
    }

    vv = vec3arr_new(nv, status, err);
    if (!*status) goto cleanup;

    for (size_t i = 0; i < nv; i++) {
        vec3_from_pointing(&vertex->data[i], &vv->data[i]);
    }

    normal = vec3arr_new(ncirc, status, err);
    if (!*status) goto cleanup;
    int flip = 0;
    const char *nonconvex_reason = NULL;
    for (size_t i = 0; i < nv; i++) {
        vec3_crossprod_near(&vv->data[i], &vv->data[(i + 1) % nv], &normal->data[i]);
        vec3_normalize(&normal->data[i]);
        double hnd = vec3_dotprod(&normal->data[i], &vv->data[(i + 2) % nv]);
        if (fabs(hnd) < 1e-10) {
            nonconvex_reason = "Polygon has degenerate corner.";
            break;
        }
        if (i == 0)
            flip = (hnd < 0.) ? -1 : 1;
        else if (flip * hnd < 0) {
            nonconvex_reason = "Polygon is not convex.";
            break;
        }
        normal->data[i].x *= flip;
        normal->data[i].y *= flip;
        normal->data[i].z *= flip;
    }
    if (nonconvex_reason == NULL) {
        // Every corner turns the same way, but the edges may still cross if the polygon
        // winds around more than once (e.g. a pentagram).  It winds only once if the
        // vertices go around vertex 0 in order, all on the inner side of edge 0.
        // The edges that include vertex 0, and the vertices of edge 0, are skipped because
        // these are zero other than for rounding errors.
        for (size_t i = 1; i < nv - 1; i++) {
            if (vec3_dotprod(&normal->data[i], &vv->data[0]) < 0.0 ||
                vec3_dotprod(&normal->data[0], &vv->data[i + 1]) < 0.0) {
                nonconvex_reason = "Polygon is not convex.";
                break;
            }
        }
    }
    if (nonconvex_reason != NULL) {
        if (hpx->scheme == RING) {
            // Ring ordering only supports convex polygons (original behavior).
            snprintf(err, ERR_SIZE, "%s Non-convex polygons require nest ordering.",
                     nonconvex_reason);
            *status = 0;
            goto cleanup;
        }
        // Non-convex (or degenerate-corner) polygon: general nest search.
        query_polygon_simple_nonconvex(hpx, vv, fact, pixset, status, err);
        goto cleanup;
    }
    rad = (double *)calloc(ncirc, sizeof(double));
    if (rad == NULL) {
        snprintf(err, ERR_SIZE, "Could not allocate array memory.");
        *status = 0;
        goto cleanup;
    }
    for (size_t i = 0; i < nv; i++) rad[i] = HPG_HALFPI;
    if (inclusive) {
        double extent = polygon_extent(vv);
        if (extent < 1e-6) {
            // The smallest enclosing circle cannot be computed accurately.
            vec3 *cen = &normal->data[nv];
            *cen = vv->data[0];
            for (size_t i = 1; i < nv; i++) vec3_add(cen, &vv->data[i], cen);
            vec3_normalize(cen);
            for (size_t i = 0; i < nv; i++) {
                vec3 d;
                vec3_subtract(&vv->data[i], cen, &d);
                rad[nv] = -dblmin(-rad[nv], -vec3_length(&d));
            }
            rad[nv] += 1e-15;
        } else {
            double cosrad;
            find_enclosing_circle(vv, &normal->data[nv], &cosrad);
            rad[nv] = hpg_acos(cosrad);
            // Allow for the rounding of acos().
            if (rad[nv] < SMALL_RADIUS) rad[nv] += 4e-16 / rad[nv];
        }
    }

    // Limit the colatitude range.  Each edge is within half of its length from its midpoint,
    // and the polygon extends to a pole if that is on the inner side of all of the edges.
    double theta_lo = HPG_PI, theta_hi = 0.0;
    bool north = true, south = true;
    for (size_t i = 0; i < nv; i++) {
        vec3 mid;
        pointing pmid;
        vec3_add(&vv->data[i], &vv->data[(i + 1) % nv], &mid);
        pointing_from_vec3(&mid, &pmid);
        double half = 0.5 * vec3_angle(&vv->data[i], &vv->data[(i + 1) % nv]) + 1e-15;
        theta_lo = dblmin(theta_lo, pmid.theta - half);
        theta_hi = -dblmin(-theta_hi, -(pmid.theta + half));
        if (normal->data[i].z < -1e-14) north = false;
        if (normal->data[i].z > 1e-14) south = false;
    }
    if (north) theta_lo = 0.0;
    if (south) theta_hi = HPG_PI;

    // The polygon is within a circle that includes all of the vertices; for inclusive queries
    // the enclosing circle is one of the limits.
    vec3 bound_cen;
    double bound_radius;
    if (inclusive) {
        bound_cen = normal->data[nv];
        bound_radius = rad[nv];
    } else {
        bounding_cap(vv->data, nv, &bound_cen, &bound_radius);
    }

    // An inclusive search with ring ordering checks many pixels along the edges that are
    // nearly parallel to the rings, and so the nest search is faster even with the conversion.
    healpix_info search_hpx = *hpx;
    if (hpx->scheme == RING && inclusive && hpx->order >= 0 && (fact & (fact - 1)) == 0) {
        search_hpx = healpix_info_from_nside(hpx->nside, NEST);
        *used_nest = true;
    }
    query_multidisc(&search_hpx, normal, rad, theta_lo, theta_hi, &bound_cen, bound_radius,
                    fact, pixset, status, err);

cleanup:
    if (vv != NULL) vec3arr_delete(vv);
    if (normal != NULL) vec3arr_delete(normal);
    if (rad != NULL) free(rad);
}

void query_ellipse(healpix_info *hpx, double ptg_theta, double ptg_phi, double semi_major,
                   double semi_minor, double alpha, int fact, struct i64rangeset *pixset,
                   int *status, char *err) {
    if (hpx->scheme == RING) {
        snprintf(err, ERR_SIZE, "query_ellipse only supports nest ordering.");
        *status = 0;
        return;
    }

    if ((semi_major <= 0) || (semi_minor <= 0) || (semi_major < semi_minor)) {
        snprintf(err, ERR_SIZE,
                 "query_ellipse must have semi_major and semi_minor positive "
                 "and semi_major >= semi_minor.");
        *status = 0;
        return;
    }

    bool inclusive = (fact != 0);
    // this does not alter the storage
    pixset->stack->size = 0;

    /*
      The following math is adapted from
      https://math.stackexchange.com/questions/3747965/points-within-an-ellipse-on-the-globe

      The sign of alpha has been reversed from the equations posted there so that it is
      defined as the angle East (clockwise) of North.

      This foci of the ellipse are pre-computed from the center, semi-major and semi-minor
      axes, and the rotation angle (alpha).  This is a lot of trig, but it only has to
      be done once per query and not per pixel.

      The criterion is then that the sum of the distances from a pixel to each of the foci
      add up to less than 2*semi_major.
    */
    vec3 f1vec, f2vec;

    double cos_alpha = hpg_cos(alpha);
    double sin_alpha = hpg_sin(alpha);
    // The distance gamma from the center to each focus is given by
    //   cos(gamma) = cos(semi_major) / cos(semi_minor)
    // which is written here with half-angles to be accurate for small ellipses.
    // There is no such ellipse with semi_major >= pi/2, and so the flat approximation
    // is used there.
    double gamma;
    if (semi_major < HPG_HALFPI) {
        gamma = 2.0 *
                hpg_asin(sqrt(hpg_sin(0.5 * (semi_major + semi_minor)) *
                              hpg_sin(0.5 * (semi_major - semi_minor)) / hpg_cos(semi_minor)));
    } else {
        gamma = sqrt((semi_major - semi_minor) * (semi_major + semi_minor));
    }
    double sin_gamma = hpg_sin(gamma);
    double cos_gamma = hpg_cos(gamma);
    double cos_phi = hpg_cos(ptg_phi);
    double cos_theta = hpg_cos(ptg_theta);
    double sin_phi = hpg_sin(ptg_phi);
    double sin_theta = hpg_sin(ptg_theta);

    f1vec.x = cos_alpha * sin_gamma * cos_phi * cos_theta + sin_alpha * sin_gamma * sin_phi +
              cos_gamma * cos_phi * sin_theta;
    f2vec.x = -cos_alpha * sin_gamma * cos_phi * cos_theta - sin_alpha * sin_gamma * sin_phi +
              cos_gamma * cos_phi * sin_theta;
    f1vec.y = cos_alpha * sin_gamma * sin_phi * cos_theta - sin_alpha * sin_gamma * cos_phi +
              cos_gamma * sin_phi * sin_theta;
    f2vec.y = -cos_alpha * sin_gamma * sin_phi * cos_theta + sin_alpha * sin_gamma * cos_phi +
              cos_gamma * sin_phi * sin_theta;
    f1vec.z = cos_gamma * cos_theta - cos_alpha * sin_gamma * sin_theta;
    f2vec.z = cos_gamma * cos_theta + cos_alpha * sin_gamma * sin_theta;

    if (semi_minor >= HPG_PI) {  // disk covers the whole sphere
        i64rangeset_append(pixset, 0, hpx->npix, status, err);
        return;
    }

    int omax = hpx->order + (inclusive ? ilog2(fact) : 0);  // the order up to which we test
    search_ellipse ellipse = {
        {{f1vec.x, f1vec.y, f1vec.z}, {f2vec.x, f2vec.y, f2vec.z}, 0.0, 0.0, 0.0}, semi_major};
    ellipse.ellipse.center = 2 * semi_major;
    search_shape shape = {ellipse_set_order, ellipse_get_zones, &ellipse};
    pointing ptg = {ptg_theta, ptg_phi};
    vec3 cen;
    vec3_from_pointing(&ptg, &cen);
    double extent = semi_major + (inclusive ? order_pixrad[omax] : 0.0);
    search_nest(hpx, &shape, &cen, extent, omax, inclusive, pixset, status, err);
}

/*
 * Boxes include their edges, and so pixels with their centers on an edge must be found.  This
 * allows for rounding of the edges and of the pixel centers (it is much smaller than the
 * smallest pixels, which are 2e-9).
 */
#define BOX_EPSILON 1e-15

void query_box_vec(healpix_info *hpx, const double p[3], double ptg_theta0, double ptg_theta1,
                   const double n0[3], const double n1[3], const double m[3], bool lune_union,
                   bool full_lon, double half_width, int fact, struct i64rangeset *pixset,
                   int *status, char *err) {
    if (hpx->scheme == RING) {
        snprintf(err, ERR_SIZE, "query_box only supports nest ordering.");
        *status = 0;
        return;
    }

    bool inclusive = (fact != 0);
    // this does not alter the storage
    pixset->stack->size = 0;

    // First check if we have an empty box
    if (ptg_theta0 >= ptg_theta1) return;

    // The longitude range [phi0 -> phi1] (increasing phi, possibly wrapping
    // through zero) is a lune bounded by two meridian great circles with
    // normals n(phi) = (-sin phi, cos phi, 0).  For a unit vector v:
    //   a = n0 . v  >= 0  on the "increasing phi" side of meridian phi0
    //   b = -n1 . v >= 0  on the "decreasing phi" side of meridian phi1
    // and |n . v| is the sine of the angular distance to that great circle.
    // If the lune width is <= pi the box is (a >= 0) AND (b >= 0);
    // if the width is > pi it is (a >= 0) OR (b >= 0).

    int omax = hpx->order + (inclusive ? ilog2(fact) : 0);  // the order up to which we test
    zone_box box = {{p[0], p[1], p[2]},
                    {n0[0], n0[1], n0[2]},
                    {n1[0], n1[1], n1[2]},
                    {m[0], m[1], m[2]},
                    ptg_theta0,
                    ptg_theta1,
                    full_lon,
                    lune_union,
                    0.0,
                    0.0,
                    BOX_EPSILON};
    search_shape shape = {box_set_order, box_get_zones, &box};

    // The center of the box, and an upper limit on the distance to anywhere in it, by moving
    // along the central parallel and then along a meridian.
    double thetam = 0.5 * (ptg_theta0 + ptg_theta1);
    double sm = hpg_sin(thetam), cm = hpg_cos(thetam);
    vec3 cen = {sm * m[0] + cm * p[0], sm * m[1] + cm * p[1], sm * m[2] + cm * p[2]};
    double extent =
        (full_lon || lune_union) ? HPG_PI : 0.5 * (ptg_theta1 - ptg_theta0) + sm * half_width;
    if (inclusive) extent += 4.0 * order_pixrad[omax];
    search_nest(hpx, &shape, &cen, extent, omax, inclusive, pixset, status, err);
}

void get_ring_info2(healpix_info *hpx, int64_t ring, int64_t *startpix, int64_t *ringpix,
                    double *theta, bool *shifted) {
    int64_t northring = (ring > 2 * hpx->nside) ? 4 * hpx->nside - ring : ring;
    if (northring < hpx->nside) {
        double tmp = northring * northring * hpx->fact2;
        double costheta = 1 - tmp;
        double sintheta = sqrt(tmp * (2 - tmp));
        *theta = hpg_atan2(sintheta, costheta);
        *ringpix = 4 * northring;
        *shifted = true;
        *startpix = 2 * northring * (northring - 1);
    } else {
        *theta = hpg_acos((2 * hpx->nside - northring) * hpx->fact1);
        *ringpix = 4 * hpx->nside;
        *shifted = ((northring - hpx->nside) & 1) == 0;
        *startpix = hpx->ncap + (northring - hpx->nside) * *ringpix;
    }
    if (northring != ring) {  // southern hemisphere
        *theta = HPG_PI - *theta;
        *startpix = hpx->npix - *startpix - *ringpix;
    }
}

void get_interpol(healpix_info *hpx, double ptg_theta, double ptg_phi, int64_t *pixels,
                  double *weights) {
    int64_t ir1 = ring_above_theta(hpx, ptg_theta);
    int64_t ir2 = ir1 + 1;

    double theta1, theta2, w1, tmp, dphi;
    int64_t sp, nr;
    bool shift;
    int64_t i1, i2;

    if (ir1 > 0) {
        get_ring_info2(hpx, ir1, &sp, &nr, &theta1, &shift);
        dphi = HPG_TWO_PI / nr;
        tmp = (ptg_phi / dphi - 0.5 * shift);
        i1 = (tmp < 0) ? (int64_t)tmp - 1 : (int64_t)tmp;
        w1 = (ptg_phi - (i1 + 0.5 * shift) * dphi) / dphi;
        i2 = i1 + 1;
        if (i1 < 0) {
            i1 += nr;
        } else if (i1 >= nr) {  // phi == 2*pi
            i1 -= nr;
        }
        if (i2 >= nr) {
            i2 -= nr;
        }
        pixels[0] = sp + i1;
        pixels[1] = sp + i2;
        weights[0] = 1 - w1;
        weights[1] = w1;
    }
    if (ir2 < (4 * hpx->nside)) {
        get_ring_info2(hpx, ir2, &sp, &nr, &theta2, &shift);
        dphi = HPG_TWO_PI / nr;
        tmp = (ptg_phi / dphi - 0.5 * shift);
        i1 = (tmp < 0) ? (int64_t)tmp - 1 : (int64_t)tmp;
        w1 = (ptg_phi - (i1 + 0.5 * shift) * dphi) / dphi;
        i2 = i1 + 1;
        if (i1 < 0) {
            i1 += nr;
        } else if (i1 >= nr) {  // phi == 2*pi
            i1 -= nr;
        }
        if (i2 >= nr) {
            i2 -= nr;
        }
        pixels[2] = sp + i1;
        pixels[3] = sp + i2;
        weights[2] = 1 - w1;
        weights[3] = w1;
    }
    if (ir1 == 0) {
        double wtheta = ptg_theta / theta2;  // ??
        weights[2] *= wtheta;
        weights[3] *= wtheta;
        double fac = (1 - wtheta) * 0.25;
        weights[0] = fac;
        weights[1] = fac;
        weights[2] += fac;
        weights[3] += fac;
        pixels[0] = (pixels[2] + 2) & 3;
        pixels[1] = (pixels[3] + 2) & 3;
    } else if (ir2 == 4 * hpx->nside) {
        double wtheta = (ptg_theta - theta1) / (HPG_PI - theta1);
        weights[0] *= (1 - wtheta);
        weights[1] *= (1 - wtheta);
        double fac = wtheta * 0.25;
        weights[0] += fac;
        weights[1] += fac;
        weights[2] = fac;
        weights[3] = fac;
        pixels[2] = ((pixels[0] + 2) & 3) + hpx->npix - 4;
        pixels[3] = ((pixels[1] + 2) & 3) + hpx->npix - 4;
    } else {
        double wtheta = (ptg_theta - theta1) / (theta2 - theta1);
        weights[0] *= (1 - wtheta);
        weights[1] *= (1 - wtheta);
        weights[2] *= wtheta;
        weights[3] *= wtheta;
    }

    if (hpx->scheme == NEST) {
        for (size_t m = 0; m < 4; m++) {
            pixels[m] = ring2nest(hpx, pixels[m]);
        }
    }
}
