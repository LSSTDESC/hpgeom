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

#ifndef _HPGEOM_VECTORIZED_H
#define _HPGEOM_VECTORIZED_H

#include <stdint.h>

/*
 * Kernels for the array conversions, which work on blocks of contiguous values.
 *
 * hpgeom_vectorized.c is compiled once for each instruction set (see setup.py), and the best
 * one for the cpu is selected when hpgeom is imported. All of them give identical results, on
 * every platform. This is because they
 *   - only use operations that are exactly defined (+, -, *, /, sqrt, and integers);
 *   - have their own sin, cos, and atan2 (see hpgeom_math.h), because the ones in libm differ
 *     between systems;
 *   - do not use fused multiply-add, which is not available on all cpus. The compiler must
 *     not add any either: compilers have different defaults for this, so -ffp-contract=off
 *     is set in setup.py.
 */

/* The maximum number of values in one call. */
#define VEC_BLOCK 256

/* Units of the angles. */
enum { ANGLE_LONLAT_DEG = 0, ANGLE_LONLAT_RAD = 1, ANGLE_THETAPHI = 2 };

/* Returned by check_angles. */
enum { ANGLE_BAD = 1, ANGLE_WRAP = 2 };

/*
 * The shapes for the zone kernels, which are used by the queries.  The zone of a pixel is
 *   0: the pixel is completely outside of the shape;
 *   1: the pixel may overlap with the shape, and its center is outside;
 *   2: the center is inside, but maybe not the complete pixel;
 *   3: the pixel is completely inside.
 * These have limits which depend on the size of the pixels.
 */

/* The zone is given by limits for the dot product with v, or for the square of the distance
   to v (the chord length) for small circles. */
typedef struct zone_disk {
    double v[3];
    double outside, center, inside;
} zone_disk;

/* Limits for the sum of the distances to the focal points. */
typedef struct zone_ellipse {
    double f1[3], f2[3];
    double outside, center, inside;
} zone_ellipse;

/* theta is the angle to the pole p; for the rest see query_box_vec. */
typedef struct zone_box {
    double p[3], n0[3], n1[3], m[3];
    double theta0, theta1;
    int full_lon, lune_union;
    /* The radius of the pixels and its sine, and the allowance for rounding. */
    double dr, sindr, epsilon;
} zone_box;

typedef struct hpg_kernels {
    const char *name;
    /* ANGLE_BAD if any are out of range or not finite; ANGLE_WRAP if any longitudes have to
       be wrapped before they are used by angle_to_pixel. */
    int (*check_angles)(int units, const double *a, const double *b, int n);
    /* These return 1 if all of the values can be used. */
    int (*check_pixels)(const int64_t *pix, int64_t npix, int n);
    int (*check_vectors)(const double *x, const double *y, const double *z, int n);

    /* order is -1 if nside is not a power of 2, which is only allowed for ring ordering. */
    void (*angle_to_pixel)(int64_t nside, int order, int nest, int units, const double *a,
                           const double *b, int64_t *pix, int n);
    void (*pixel_to_angle)(int64_t nside, int order, int nest, int units, const int64_t *pix,
                           double *a, double *b, int n);
    void (*vector_to_pixel)(int64_t nside, int order, int nest, const double *x,
                            const double *y, const double *z, int64_t *pix, int n);
    void (*pixel_to_vector)(int64_t nside, int order, int nest, const int64_t *pix, double *x,
                            double *y, double *z, int n);
    /* theta and phi are in radians, with |phi| < 64. The vectors do not have to be normalized,
       and theta is NaN if they have zero length. */
    void (*angle_to_vector)(const double *theta, const double *phi, double *x, double *y,
                            double *z, int n);
    void (*vector_to_angle)(const double *x, const double *y, const double *z, double *theta,
                            double *phi, int n);
    void (*nest_to_ring)(int64_t nside, int order, const int64_t *pix, int64_t *out, int n);
    /* This is NULL if it would be slower than ring2nest(). */
    void (*ring_to_nest)(int64_t nside, int order, const int64_t *pix, int64_t *out, int n);

    /* The lowest zone for any of the disks. */
    void (*zone_disks)(const zone_disk *disks, int ndisks, const double *x, const double *y,
                       const double *z, int64_t *zone, int n);
    void (*zone_small_disk)(const zone_disk *disk, const double *x, const double *y,
                            const double *z, int64_t *zone, int n);
    void (*zone_ellipse)(const zone_ellipse *ellipse, const double *x, const double *y,
                         const double *z, int64_t *zone, int n);
    void (*zone_box)(const zone_box *box, const double *x, const double *y, const double *z,
                     int64_t *zone, int n);
} hpg_kernels;

/* The selected kernels. */
extern const hpg_kernels *hpg_active_kernels;

/* Select kernels by name, or the best ones for this cpu if name is NULL. Returns 0 if there
   are none with this name, or if the cpu does not support them. */
int hpg_select_kernels(const char *name);

/* The names of the kernels that this cpu supports, from slowest to fastest; NULL after the
   last one. */
const char *hpg_kernels_name(int index);

#endif
