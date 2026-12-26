"""Time the array conversions that have vectorized kernels (ns per element).

Run this with the hpgeom build to be tested on PYTHONPATH.
"""
import time

import numpy as np

import hpgeom

nside = 4096
rng = np.random.default_rng(0)

for n_points, n_repeat, thread_counts in ((1000, 2000, (1,)), (1_000_000, 25, (1, 4))):
    lon = rng.uniform(0, 360, n_points)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, n_points)))
    pix = hpgeom.angle_to_pixel(nside, lon, lat)
    x, y, z = map(np.ascontiguousarray, hpgeom.angle_to_vector(lon, lat).T)

    functions = {
        'angle_to_pixel, nest': lambda t: hpgeom.angle_to_pixel(nside, lon, lat, n_threads=t),
        'angle_to_pixel, ring': lambda t: hpgeom.angle_to_pixel(
            nside, lon, lat, nest=False, n_threads=t
        ),
        'pixel_to_angle, nest': lambda t: hpgeom.pixel_to_angle(nside, pix, n_threads=t),
        'pixel_to_vector, nest': lambda t: hpgeom.pixel_to_vector(nside, pix, n_threads=t),
        'vector_to_pixel, nest': lambda t: hpgeom.vector_to_pixel(nside, x, y, z, n_threads=t),
    }

    for name, function in functions.items():
        for n_threads in thread_counts:
            best = np.inf
            for _ in range(n_repeat):
                start = time.perf_counter()
                function(n_threads)
                best = min(best, time.perf_counter() - start)
            print(f'{name:22s} {n_points:8d} points {n_threads} threads '
                  f'{best / n_points * 1e9:6.2f} ns')
