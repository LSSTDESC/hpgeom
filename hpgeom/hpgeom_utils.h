/*
 * Copyright 2022 LSST DESC
 * Author: Eli Rykoff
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

#ifndef _HPGEOM_UTILS_H
#define _HPGEOM_UTILS_H

#include "healpix_geom.h"
#include <stdbool.h>
#include <stdint.h>

#define ERR_SIZE 256
#define MIN_CHUNK_SIZE 5000

int hpgeom_check_nside(int64_t nside, Scheme scheme, char *err);
int hpgeom_theta_phi_error(double theta, double phi, char *err);
int hpgeom_pixel_error(healpix_info *hpx, int64_t pix, char *err);
int hpgeom_lonlat_error(double lon, double lat, double *theta, double *phi, bool degrees,
                        char *err);

/* Check that theta is in range and that phi is finite; phi may need to be wrapped. */
static inline int hpgeom_check_theta_phi(double theta, double phi, char *err) {
    if (theta >= 0.0 && theta <= HPG_PI && phi >= 0.0 && phi <= HPG_TWO_PI) return 1;
    return hpgeom_theta_phi_error(theta, phi, err);
}

/* Wrap phi if it is outside of [0, 2*pi].  This is by value (and the check is separate)
   because taking the address of phi makes the loops over angles measurably slower. */
static inline double hpgeom_wrap_phi(double phi) {
    if (phi >= 0.0 && phi <= HPG_TWO_PI) return phi;
    return fmodulo(phi, HPG_TWO_PI);
}

static inline int hpgeom_check_pixel(healpix_info *hpx, int64_t pix, char *err) {
    if (pix >= 0 && pix < hpx->npix) return 1;
    return hpgeom_pixel_error(hpx, pix, err);
}

static inline int hpgeom_lonlat_to_thetaphi(double lon, double lat, double *theta, double *phi,
                                            bool degrees, char *err) {
    double lon_ = degrees ? lon * HPG_D2R : lon;
    double lat_ = degrees ? lat * HPG_D2R : lat;
    if (!isfinite(lon) || !(lat_ >= -HPG_HALFPI && lat_ <= HPG_HALFPI))
        return hpgeom_lonlat_error(lon, lat, theta, phi, degrees, err);
    *phi = fmodulo(lon_, HPG_TWO_PI);
    *theta = -lat_ + HPG_HALFPI;
    return 1;
}

static inline int hpgeom_thetaphi_to_lonlat(double theta, double phi, double *lon, double *lat,
                                            bool degrees, bool check_range, char *err) {
    int status = 1;

    if (check_range) {
        status = hpgeom_check_theta_phi(theta, phi, err);
        phi = hpgeom_wrap_phi(phi);
    }

    if (!status) return status;

    *lon = phi;
    *lat = -(theta - HPG_HALFPI);

    if (degrees) {
        *lon *= HPG_R2D;
        *lat *= HPG_R2D;
    }

    return status;
}

int hpgeom_check_fact(healpix_info *hpx, long fact, char *err);
int hpgeom_check_radius(double radius, char *err);
int hpgeom_check_semi(double semi_major, double semi_minor, char *err);

#endif
