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
 * PROTOTYPE block kernels for the array conversions, used by hpgeom.c when the inputs are
 * contiguous, there is a single power-of-two nside, and angles are in degrees (lonlat).
 *
 * The kernels need fused multiply-add. This is always available on 64-bit arm; on x86-64 it
 * must be enabled at compile time because there is no run-time dispatch yet. Without it the
 * original scalar code is used. To enable it, build with
 *     CFLAGS="-O2 -fPIC -ffp-contract=off -march=x86-64-v3"
 * for AVX2, or for AVX-512
 *     CFLAGS="-O2 -fPIC -ffp-contract=off -march=x86-64-v4 -mprefer-vector-width=512"
 * CFLAGS replaces the default flags with recent versions of setuptools, so it must include
 * -O2. -ffp-contract=off keeps the results of the scalar code the same.
 */
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__aarch64__) || defined(__FMA__))
#define HPG_VECTORIZED 1
#else
#define HPG_VECTORIZED 0
#endif

#if HPG_VECTORIZED

#define VEC_BLOCK 256

/* These return 1 if all of the inputs can be used by the kernels below. If not, the scalar
   code must be used, which also reports any errors. */
int vec_check_lonlat(const double *lon, const double *lat, int n);
int vec_check_pixels(const int64_t *pix, int64_t npix, int n);
int vec_check_vectors(const double *x, const double *y, const double *z, int n);

void vec_lonlat_to_nest(int64_t nside, int64_t order, const double *lon, const double *lat,
                        int64_t *pix, int n);
void vec_lonlat_to_ring(int64_t nside, const double *lon, const double *lat, int64_t *pix,
                        int n);
void vec_nest_to_lonlat(int64_t nside, int64_t order, const int64_t *pix, double *lon,
                        double *lat, int n);
void vec_nest_to_vector(int64_t nside, int64_t order, const int64_t *pix, double *x, double *y,
                        double *z, int n);
void vec_vector_to_nest(int64_t nside, int64_t order, const double *x, const double *y,
                        const double *z, int64_t *pix, int n);

#endif /* HPG_VECTORIZED */
#endif
