# hpgeom benchmarks: 1.8.0 (`main`) and the `optimization` branch (RC for 1.9.0)

**Most operations are faster, several by 2x or more. A few got slower, mainly `vector_to_angle` and some scalar helpers.**

This was measured on an Apple M2, and on Linux nodes with AMD EPYC 7713 and 9555 processors.

- **Array functions:** on the M2, angle to pixel and nest/ring conversions are about 2x faster, and most others gain 1.1–1.6x. On the EPYCs, those conversions gain 1.2–1.4x, and the others range from no clear change to 1.5x. `reorder` is about 3x faster on the M2, and was not measured on the EPYCs.
- **Small queries:** nest queries are 1.3–5.9x faster on all three machines, and gain more as nside increases.
- **Large queries:** nest queries are 1.2–1.9x faster on the M2, and up to 1.6x on the EPYCs.
- **Large ring boxes, ellipses and non-convex polygons:** these are 4.8–17x faster on the M2 and 2.4–6.3x faster on the EPYCs in one thread. The gain grows with the size of the shape. With 32 threads, 20° ring boxes are 13x (7713) and 12x (9555) faster.
- **Polygons with 64 or more vertices:** these gain 2–11x on all three machines.
- **Slow cases removed:** small inclusive ring circles and small exact ring polygons took time that grew with nside. They now take about 3–5 µs at every nside tested, which is over 1,000x faster at nside 131072.
- **Slower:** `vector_to_angle` takes about 25% longer on the M2, because it now stays accurate near the poles. Non-convex polygons with few vertices also take about 10% longer there. Three scalar helpers, such as `nside_to_npixel`, take about 2 µs more per call.

Speedups are the 1.8.0 time divided by the branch time, so below 1x means the branch is slower. On the M2, differences of less than about 5% are within the noise.

The sections up to "Scalar calls" are for the M2. The [EPYC results](#amd-epyc-on-linux) follow them. [How the speedups were achieved](#how-the-speedups-were-achieved) explains the changes behind them.

## Array functions

One million random points at nside 4096, on one thread, unless noted.

| Operation | 1.8.0 | Branch | Speedup |
|---|---:|---:|---:|
| angle_to_pixel, nest | 36.4 ms | 18.7 ms | 1.95x |
| angle_to_pixel, nest, theta/phi | 27.5 ms | 14.7 ms | 1.87x |
| pixel_to_angle, nest | 31.5 ms | 20.6 ms | 1.53x |
| vector_to_pixel, nest | 59.5 ms | 51.6 ms | 1.15x |
| pixel_to_vector, nest | 36.7 ms | 26.6 ms | 1.38x |
| neighbors, nest | 24.2 ms | 15.2 ms | 1.59x |
| get_interpolation_weights, nest | 114 ms | 100.0 ms | 1.14x |
| angle_to_pixel, ring | 33.8 ms | 17.3 ms | 2.0x |
| angle_to_pixel, ring, theta/phi | 26.3 ms | 13.6 ms | 1.93x |
| pixel_to_angle, ring | 26.9 ms | 16.7 ms | 1.61x |
| vector_to_pixel, ring | 59.1 ms | 49.5 ms | 1.19x |
| pixel_to_vector, ring | 35.1 ms | 25.1 ms | 1.40x |
| neighbors, ring | 44.8 ms | 35.1 ms | 1.28x |
| get_interpolation_weights, ring | 81.9 ms | 66.8 ms | 1.23x |
| nest_to_ring | 20.6 ms | 9.43 ms | 2.2x |
| ring_to_nest | 20.5 ms | 9.64 ms | 2.1x |
| boundaries, nest (200,000) | 12.6 ms | 10.5 ms | 1.20x |
| angle_to_vector | 34.9 ms | 35.3 ms | 0.99x |
| vector_to_angle | 48.9 ms | 61.3 ms | 0.80x |
| reorder, ring to nest (nside 1024 map) | 285 ms | 95.4 ms | 3.0x |
| reorder, nest to ring (nside 1024 map) | 258 ms | 87.9 ms | 2.9x |

## Large queries

At nside 4096. "Inclusive" returns every pixel that overlaps the shape.

| Operation | 1.8.0 | Branch | Speedup |
|---|---:|---:|---:|
| circle, 10 deg radius, nest | 1.61 ms | 1.27 ms | 1.26x |
| ellipse, 5 x 3 deg, nest | 1.10 ms | 936 µs | 1.17x |
| box, 10 x 10 deg, nest | 1.23 ms | 742 µs | 1.66x |
| polygon, 4 vertices, 10 deg, nest | 976 µs | 680 µs | 1.43x |
| circle, 10 deg radius, nest, inclusive | 2.75 ms | 2.17 ms | 1.27x |
| ellipse, 5 x 3 deg, nest, inclusive | 1.71 ms | 1.46 ms | 1.17x |
| box, 10 x 10 deg, nest, inclusive | 1.83 ms | 976 µs | 1.88x |
| polygon, 4 vertices, 10 deg, nest, inclusive | 1.42 ms | 951 µs | 1.50x |
| circle, 10 deg radius, ring | 493 µs | 498 µs | 0.99x |
| ellipse, 5 x 3 deg, ring | 7.44 ms | 1.07 ms | 6.93x |
| box, 10 x 10 deg, ring | 15.3 ms | 932 µs | 16.4x |
| polygon, 4 vertices, 10 deg, ring | 316 µs | 304 µs | 1.04x |
| circle, 10 deg radius, ring, inclusive | 1.22 ms | 1.25 ms | 0.98x |
| ellipse, 5 x 3 deg, ring, inclusive | 8.12 ms | 1.59 ms | 5.10x |
| box, 10 x 10 deg, ring, inclusive | 16.0 ms | 1.16 ms | 13.8x |
| polygon, 4 vertices, 10 deg, ring, inclusive | 1.72 ms | 1.76 ms | 0.98x |

Ring circles and convex ring polygons were already fast and are unchanged.

## Polygons with many vertices

| Operation | 1.8.0 | Branch | Speedup |
|---|---:|---:|---:|
| convex, 64 vertices, nside 4096 | 2.73 ms | 1.03 ms | 2.6x |
| convex, 512 vertices, nside 4096 | 15.3 ms | 1.80 ms | 8.5x |
| non-convex, 40 vertices, nside 4096 | 2.14 ms | 2.38 ms | 0.90x |
| non-convex, 2,000 vertices, nside 1024 | 4.73 ms | 2.08 ms | 2.3x |
| non-convex, 10,000 vertices, nside 1024 | 85.2 ms | 7.43 ms | 11.5x |

## Small queries

Speedups for shapes about two pixels across, averaged over 300 random positions. The last column is the time per query on the branch at nside 4096. Times on the branch barely depend on nside.

| Query | nside 128 | nside 4096 | nside 131072 | Time now |
|---|---:|---:|---:|---:|
| circle, nest | 1.73x | 2.3x | 2.8x | 3.92 µs |
| ellipse, nest | 1.52x | 2.0x | 2.5x | 6.02 µs |
| box, nest | 2.5x | 3.7x | 4.7x | 4.85 µs |
| polygon, nest | 3.2x | 4.3x | 5.3x | 7.63 µs |
| non-convex polygon, nest | 1.59x | 2.1x | 2.6x | 8.62 µs |
| circle, ring | 0.98x | 0.95x | 0.97x | 1.06 µs |
| circle, nest, inclusive | 1.59x | 1.87x | 2.2x | 6.09 µs |
| ellipse, nest, inclusive | 1.40x | 1.71x | 2.0x | 9.70 µs |
| box, nest, inclusive | 1.83x | 2.5x | 3.1x | 8.70 µs |
| polygon, nest, inclusive | 2.0x | 2.3x | 2.6x | 11.2 µs |
| non-convex polygon, nest, inclusive | 1.36x | 1.70x | 2.0x | 13.0 µs |
| circle, ring, inclusive | 2.3x | 47x | 1,431x | 3.02 µs |
| polygon, ring | 6.4x | 160x | not run | 3.85 µs |

The ring polygon was not run at nside 131072, where 1.8.0 is very slow.

### Worst-case ring circles

In 1.8.0, an inclusive ring circle sometimes checked every pixel in a ring just outside the circle. Most circles were fast, but a few were very slow.

| Inclusive ring circles | Median, 1.8.0 | Median, branch | Slowest, 1.8.0 | Slowest, branch |
|---|---:|---:|---:|---:|
| nside 2^16, radius 0.09° (150 random) | 72.2 µs | 71.2 µs | 36.9 ms | 89.1 µs |
| nside 2^20, radius 0.06° (60 random) | 3.13 ms | 3.12 ms | 674 ms | 3.26 ms |

## Threads

| Work | Threads | 1.8.0 | Branch | Speedup |
|---|---:|---:|---:|---:|
| `angle_to_pixel`, 10 million points (`n_threads`) | 1 | 365 ms | 187 ms | 1.95x |
| `angle_to_pixel`, 10 million points (`n_threads`) | 2 | 187 ms | 96.6 ms | 1.94x |
| `angle_to_pixel`, 10 million points (`n_threads`) | 4 | 97.9 ms | 50.6 ms | 1.94x |
| `angle_to_pixel`, 10 million points (`n_threads`) | 8 | 68.2 ms | 38.5 ms | 1.77x |
| 8 large ring boxes, Python threads | 1 | 2201 ms | 68.6 ms | 32x |
| 8 large ring boxes, Python threads | 2 | 1165 ms | 41.1 ms | 28x |
| 8 large ring boxes, Python threads | 4 | 712 ms | 24.9 ms | 29x |
| 8 large nest circles, Python threads | 1 | 52.2 ms | 46.2 ms | 1.13x |
| 8 large nest circles, Python threads | 2 | 36.2 ms | 28.5 ms | 1.27x |
| 8 large nest circles, Python threads | 4 | 36.1 ms | 17.6 ms | 2.1x |

Queries now release Python's global lock while building their results as well as while searching, so several can run at once from Python threads.

## Scalar calls

| Operation | 1.8.0 | Branch | Speedup |
|---|---:|---:|---:|
| `angle_to_pixel` | 1.32 µs | 1.34 µs | 0.99x |
| `pixel_to_angle` | 0.85 µs | 0.86 µs | 1.00x |
| `nest_to_ring` | 0.61 µs | 0.61 µs | 1.01x |
| `nside_to_npixel` | 2.41 µs | 4.88 µs | 0.49x |
| `npixel_to_nside` | 3.71 µs | 5.47 µs | 0.68x |
| `order_to_nside` | 2.37 µs | 4.32 µs | 0.55x |

The last three got slower because they now check for non-integers and accept lists.

## AMD EPYC on Linux

These are from two Linux batch nodes, with an EPYC 7713 (Milan) and an EPYC 9555 (Turin). They were measured with a newer version of the benchmark script, so the shapes and positions are not all the same as in the M2 tables above. The last column has the M2 speedup from that same script.

Each version was run once per node. On the 7713, nearly identical builds varied by up to about 20%, so speedups between about 0.8x and 1.2x there mean no clear change.

### Array functions on EPYC

One million random points at nside 4096, on one thread.

| Operation | 7713, 1.8.0 | 7713, branch | 7713 speedup | 9555, 1.8.0 | 9555, branch | 9555 speedup | M2 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| angle_to_pixel, nest | 65.2 ms | 50.6 ms | 1.29x | 40.3 ms | 31.5 ms | 1.28x | 1.90x |
| pixel_to_angle, nest | 50.8 ms | 41.3 ms | 1.23x | 29.5 ms | 25.0 ms | 1.18x | 1.49x |
| vector_to_pixel, nest | 74.6 ms | 72.7 ms | 1.03x | 51.4 ms | 45.3 ms | 1.13x | 1.14x |
| pixel_to_vector, nest | 71.0 ms | 68.2 ms | 1.04x | 41.6 ms | 36.2 ms | 1.15x | 1.34x |
| neighbors, nest | 50.2 ms | 34.2 ms | 1.47x | 24.2 ms | 17.6 ms | 1.37x | 1.51x |
| get_interpolation_weights, nest | 182 ms | 187 ms | 0.97x | 115 ms | 110 ms | 1.05x | 1.13x |
| angle_to_pixel, ring | 51.7 ms | 41.1 ms | 1.26x | 33.9 ms | 25.0 ms | 1.36x | 1.90x |
| pixel_to_angle, ring | 47.3 ms | 36.5 ms | 1.30x | 29.4 ms | 23.0 ms | 1.28x | 1.55x |
| vector_to_pixel, ring | 66.1 ms | 59.8 ms | 1.11x | 59.9 ms | 36.8 ms | 1.63x | 1.14x |
| pixel_to_vector, ring | 62.7 ms | 58.8 ms | 1.07x | 58.9 ms | 36.9 ms | 1.60x | 1.37x |
| neighbors, ring | 104 ms | 101 ms | 1.03x | 56.2 ms | 49.9 ms | 1.13x | 1.27x |
| get_interpolation_weights, ring | 98.4 ms | 105 ms | 0.94x | 65.7 ms | 61.3 ms | 1.07x | 1.19x |
| nest_to_ring | 24.6 ms | 20.2 ms | 1.22x | 15.8 ms | 11.0 ms | 1.44x | 2.15x |
| ring_to_nest | 30.8 ms | 23.4 ms | 1.32x | 20.5 ms | 15.0 ms | 1.37x | 2.10x |

The gains are smaller than on the M2. The fixed cost removed from each point is similar, but the calculation that remains takes longer on these machines.

The 9555 speedups of 1.6x for `vector_to_pixel` and `pixel_to_vector` with ring ordering are probably too high. The same functions gained only 1.1–1.2x with nest ordering, and with 1,000 points.

### Large queries on EPYC

At nside 4096, on one thread.

| Operation | 7713, 1.8.0 | 7713, branch | 7713 speedup | 9555, 1.8.0 | 9555, branch | 9555 speedup | M2 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| circle, radius 10 deg, nest | 1.81 ms | 1.93 ms | 0.94x | 1.23 ms | 1.14 ms | 1.08x | 1.25x |
| ellipse, 5 x 3 deg, nest | 2.00 ms | 1.55 ms | 1.29x | 1.12 ms | 1.04 ms | 1.08x | 1.16x |
| box, 10 x 10 deg, nest | 2.27 ms | 1.39 ms | 1.63x | 1.28 ms | 883 µs | 1.45x | 1.74x |
| convex polygon, 10 deg, nest | 1.73 ms | 1.21 ms | 1.43x | 908 µs | 780 µs | 1.16x | 1.60x |
| non-convex polygon, 10 deg, nest | 2.56 ms | 2.07 ms | 1.24x | 1.40 ms | 1.38 ms | 1.01x | 0.88x |
| circle, radius 10 deg, nest, inclusive | 3.07 ms | 2.37 ms | 1.30x | 1.74 ms | 1.56 ms | 1.12x | 1.25x |
| ellipse, 5 x 3 deg, nest, inclusive | 2.65 ms | 2.56 ms | 1.04x | 1.78 ms | 1.63 ms | 1.09x | 1.25x |
| box, 10 x 10 deg, nest, inclusive | 2.69 ms | 1.95 ms | 1.38x | 1.83 ms | 1.21 ms | 1.51x | 1.95x |
| convex polygon, 10 deg, nest, inclusive | 2.19 ms | 1.79 ms | 1.22x | 1.33 ms | 1.12 ms | 1.19x | 1.64x |
| non-convex polygon, 10 deg, nest, inclusive | 3.45 ms | 3.93 ms | 0.88x | 2.27 ms | 2.25 ms | 1.01x | 0.91x |
| circle, radius 10 deg, ring | 512 µs | 603 µs | 0.85x | 416 µs | 413 µs | 1.01x | 0.98x |
| ellipse, 5 x 3 deg, ring | 7.89 ms | 2.26 ms | 3.49x | 3.65 ms | 1.15 ms | 3.17x | 7.09x |
| box, 10 x 10 deg, ring | 14.3 ms | 2.27 ms | 6.30x | 6.79 ms | 1.10 ms | 6.16x | 16.8x |
| convex polygon, 10 deg, ring | 430 µs | 354 µs | 1.21x | 307 µs | 251 µs | 1.22x | 1.46x |
| non-convex polygon, 10 deg, ring | 10.9 ms | 3.06 ms | 3.56x | 5.02 ms | 1.61 ms | 3.12x | 6.56x |
| circle, radius 10 deg, ring, inclusive | 1.14 ms | 1.14 ms | 1.00x | 835 µs | 830 µs | 1.01x | 0.99x |
| ellipse, 5 x 3 deg, ring, inclusive | 8.56 ms | 3.41 ms | 2.51x | 4.32 ms | 1.75 ms | 2.47x | 5.24x |
| box, 10 x 10 deg, ring, inclusive | 15.7 ms | 2.93 ms | 5.36x | 7.39 ms | 1.41 ms | 5.25x | 14.0x |
| convex polygon, 10 deg, ring, inclusive | 3.00 ms | 3.57 ms | 0.84x | 1.99 ms | 1.98 ms | 1.01x | 1.04x |
| non-convex polygon, 10 deg, ring, inclusive | 11.8 ms | 4.55 ms | 2.59x | 5.92 ms | 2.50 ms | 2.37x | 4.81x |

Boxes, ellipses and non-convex polygons with ring ordering are searched in nest order, and the result is then converted and sorted. 1.8.0 did this for every pixel. The branch converts whole rows of neighboring pixels at once, so the cost of this step now depends mostly on the length of the shape's edge instead of its area. The gain is larger on the M2 because the numpy sort used by 1.8.0 is slower there: for a 10° box it takes 12 ms, against 6.5 ms on the 7713 and 2.0 ms on the 9555.

### Polygons with many vertices on EPYC

| Operation | 7713, 1.8.0 | 7713, branch | 7713 speedup | 9555, 1.8.0 | 9555, branch | 9555 speedup | M2 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| convex, 64 vertices, nside 4096 | 3.24 ms | 1.25 ms | 2.59x | 2.26 ms | 851 µs | 2.66x | 2.79x |
| convex, 512 vertices, nside 4096 | 17.6 ms | 2.36 ms | 7.46x | 11.4 ms | 1.68 ms | 6.79x | 8.28x |
| non-convex, 40 vertices, nside 4096 | 3.75 ms | 3.62 ms | 1.04x | 2.47 ms | 2.44 ms | 1.01x | 0.93x |
| non-convex, 2,000 vertices, nside 1024 | 6.05 ms | 3.00 ms | 2.02x | 4.27 ms | 2.07 ms | 2.06x | 2.28x |
| non-convex, 10,000 vertices, nside 1024 | 131 ms | 12.9 ms | 10.2x | 73.7 ms | 7.50 ms | 9.83x | 11.3x |

### Small queries on EPYC

Speedups for shapes about two pixels across, at nside 128 / 4096 / 131072, averaged over 100 random positions. The last two columns are the time per query on the branch at nside 4096.

| Query | 7713 speedup | 9555 speedup | 7713, time now | 9555, time now |
|---|---:|---:|---:|---:|
| circle, nest | 1.47x / 2.06x / 2.57x | 1.43x / 1.97x / 2.47x | 5.15 µs | 3.53 µs |
| ellipse, nest | 1.51x / 2.65x / 3.38x | 1.48x / 2.57x / 3.24x | 7.44 µs | 5.01 µs |
| box, nest | 2.36x / 2.92x / 5.37x | 2.50x / 3.78x / 4.83x | 9.05 µs | 5.00 µs |
| convex polygon, nest | 3.18x / 4.66x / 4.67x | 3.33x / 4.90x / 5.88x | 8.48 µs | 5.18 µs |
| non-convex polygon, nest | 1.71x / 2.45x / 2.44x | 1.77x / 2.39x / 2.96x | 12.9 µs | 8.31 µs |
| circle, nest, inclusive | 1.31x / 1.67x / 1.66x | 1.35x / 1.67x / 1.96x | 8.40 µs | 5.49 µs |
| ellipse, nest, inclusive | 1.32x / 2.12x / 2.13x | 1.34x / 2.13x / 2.55x | 12.7 µs | 8.21 µs |
| box, nest, inclusive | 1.69x / 2.27x / 2.36x | 1.80x / 2.46x / 3.04x | 14.0 µs | 9.52 µs |
| convex polygon, nest, inclusive | 1.83x / 2.18x / 2.07x | 1.82x / 2.25x / 2.49x | 13.0 µs | 8.46 µs |
| non-convex polygon, nest, inclusive | 1.45x / 1.88x / 1.90x | 1.46x / 1.85x / 2.24x | 19.3 µs | 13.1 µs |
| circle, ring | 0.94x / 0.95x / 0.77x | 0.96x / 0.97x / 0.93x | 1.18 µs | 734 ns |
| ellipse, ring | 1.52x / 2.57x / 2.71x | 1.48x / 2.50x / 3.11x | 8.07 µs | 5.40 µs |
| box, ring | 2.31x / 3.32x / 3.57x | 2.42x / 3.63x / 4.61x | 8.14 µs | 5.35 µs |
| convex polygon, ring | 9.33x / 317x / 8,089x | 9.70x / 279x / 9,049x | 4.17 µs | 2.63 µs |
| non-convex polygon, ring | 1.66x / 2.65x / 2.72x | 1.71x / 2.28x / 2.81x | 14.2 µs | 9.08 µs |
| circle, ring, inclusive | 2.06x / 22x / 1,731x | 1.99x / 17.7x / 1,723x | 4.20 µs | 2.72 µs |
| ellipse, ring, inclusive | 1.32x / 2.45x / 2.45x | 1.32x / 2.08x / 2.46x | 13.6 µs | 8.76 µs |
| box, ring, inclusive | 1.67x / 2.49x / 2.75x | 1.79x / 2.40x / 2.95x | 14.7 µs | 10.0 µs |
| convex polygon, ring, inclusive | 0.97x / 1.11x / 0.99x | 0.96x / 0.99x / 0.99x | 49.8 µs | 29.6 µs |
| non-convex polygon, ring, inclusive | 1.42x / 1.83x / 2.16x | 1.44x / 1.82x / 2.16x | 21.0 µs | 13.9 µs |

Most of these gain about as much as on the M2. There are two exceptions. Exact circles with ring ordering, which were already fast, are slightly slower. Inclusive convex polygons with ring ordering did not get faster on any machine, and still take longer as nside increases.

### Threads on EPYC

| Work | Threads | 7713, 1.8.0 | 7713, branch | 7713 speedup | 9555, 1.8.0 | 9555, branch | 9555 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `angle_to_pixel`, nest, 1 million points (`n_threads`) | 1 | 65.4 ms | 50.6 ms | 1.29x | 40.5 ms | 31.5 ms | 1.29x |
| `angle_to_pixel`, nest, 1 million points (`n_threads`) | 8 | 8.48 ms | 6.63 ms | 1.28x | 5.17 ms | 4.07 ms | 1.27x |
| `angle_to_pixel`, nest, 1 million points (`n_threads`) | 32 | 5.09 ms | 4.38 ms | 1.16x | 1.94 ms | 1.62 ms | 1.20x |
| 32 nest circles, radius 10 deg, Python threads | 1 | 130 ms | 124 ms | 1.05x | 70.1 ms | 65.8 ms | 1.07x |
| 32 nest circles, radius 10 deg, Python threads | 8 | 79.8 ms | 70.3 ms | 1.14x | 40.4 ms | 33.2 ms | 1.22x |
| 32 nest circles, radius 10 deg, Python threads | 32 | 81.0 ms | 69.0 ms | 1.17x | 43.8 ms | 31.3 ms | 1.40x |
| 32 ring boxes, 20 x 20 deg, Python threads | 1 | 2.10 s | 233 ms | 9.01x | 869 ms | 118 ms | 7.35x |
| 32 ring boxes, 20 x 20 deg, Python threads | 8 | 1.20 s | 95.5 ms | 12.6x | 519 ms | 46.3 ms | 11.2x |
| 32 ring boxes, 20 x 20 deg, Python threads | 32 | 1.22 s | 94.9 ms | 12.9x | 526 ms | 43.2 ms | 12.2x |

In 1.8.0, ring boxes were no faster with 32 threads than with 8, because converting and sorting the pixels blocked the other Python threads. The branch does not block them, but it also gains little beyond 8 threads here. The reason was not investigated.

## How the speedups were achieved

**Queries are faster mostly because they do less work: they test fewer pixels, check fewer edges and sort fewer items.** Array functions, and to a lesser extent queries, are faster because the innermost loops have less overhead. The compiler flags did not change, no CPU-specific instructions were added, and memory use is about the same.

### Step by step

The work was done in stages. This table times each one on the M2, and bold marks a stage that made that operation at least 10% faster. All of these operations return identical results at every stage.

| Operation | 1.8.0 | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
|---|---:|---:|---:|---:|---:|---:|
| `angle_to_pixel`, nest | 17.7 ms | **11.9 ms** | 12.2 ms | **9.29 ms** | 9.15 ms | 9.24 ms |
| `nest_to_ring` | 10.0 ms | **4.69 ms** | 4.64 ms | 4.61 ms | 4.66 ms | 4.70 ms |
| `reorder`, ring to nest | 65.6 ms | **31.7 ms** | 31.7 ms | **19.2 ms** | 19.3 ms | 19.5 ms |
| circle, radius 10°, nest | 2.10 ms | **1.71 ms** | 1.72 ms | 1.75 ms | 1.73 ms | 1.75 ms |
| box, 10°, nest | 1.36 ms | **855 µs** | 854 µs | 852 µs | 854 µs | 853 µs |
| box, 10°, ring | 15.5 ms | 14.9 ms | 15.1 ms | **4.99 ms** | 4.95 ms | **1.08 ms** |
| convex polygon, 512 vertices, nest | 15.0 ms | 15.0 ms | 14.9 ms | **1.86 ms** | 1.85 ms | 1.86 ms |
| non-convex polygon, 10,000 vertices, nest | 84.6 ms | **8.52 ms** | 8.55 ms | 8.59 ms | **7.41 ms** | 7.48 ms |
| small box, nest (per query) | 17.4 µs | **12.4 µs** | 12.4 µs | 12.3 µs | **4.35 µs** | 4.33 µs |
| small convex polygon, nest (per query) | 32.4 µs | **21.5 µs** | 23.5 µs | 27.8 µs | **7.35 µs** | 7.22 µs |
| small convex polygon, ring (per query) | 624 µs | 443 µs* | **3.43 µs** | 3.45 µs | 3.57 µs | 3.53 µs |

\*This step is not a real gain. A temporary bug sent about a third of these polygons through the faster non-convex code. It was fixed in step 2.

1. **Cheaper inner loops** (c00e447): array loops, inlining, fewer trig calls, and a faster polygon crossing check.
2. **Fewer rings** (75d8e01): ring polygon queries only search the rings that the polygon can reach.
3. **Fewer edges, and a faster sort** (0c58f1f): polygon edges are dropped once they no longer matter, input checks are inlined, and ring results get their own sort. This made the smallest polygon queries a little slower, which step 4 more than recovered.
4. **Starting close to the shape** (257d12a): small nest queries no longer search from the 12 base pixels.
5. **Converting rows instead of pixels** (83da450): this applies to boxes, ellipses and non-convex polygons with ring ordering.

### Doing less work

- **Starting near small shapes.** Nest queries search a tree of pixels. 1.8.0 always started from the 12 base pixels, so a tiny shape at high nside needed many levels before the search got near it. The search now starts from the pixel at the shape's center and its neighbors, at a resolution that matches the shape. That is why the gain grows with nside.
- **Skipping polygon edges.** If a pixel is entirely on the inner side of an edge, so are all the smaller pixels inside it. Convex polygon queries now stop checking that edge for them. With 512 vertices, this is most of the work.
- **Skipping rings.** Ring polygon queries used to look at nearly every ring on the sky, and inclusive ring circles sometimes checked every pixel of a ring just outside the circle. Neither happens now, except that inclusive ring polygons still slow down as nside increases.
- **Checking whether a polygon crosses itself.** 1.8.0 compared every pair of edges, which is about 50 million pairs for 10,000 vertices. The edges are now sorted by height on the sphere, and only those that overlap in height are compared.
- **Converting rows of pixels to ring ordering.** A block of nest pixels is a diamond, and each of its rows is a run of consecutive ring pixels. Whole runs are now converted and sorted instead of single pixels. The 10° box at nside 4096 has 480,025 pixels but only 27,017 runs. The runs are sorted with a radix sort, or a simple insertion sort if there are 64 or fewer.

### Cheaper inner loops

- **Array loops.** 1.8.0 asked the numpy iterator to advance after every element, which cost about as much as the simpler calculations. The functions now take a whole chunk at a time and loop over it directly. This alone made `nest_to_ring` 2.1x faster.
- **Inlining.** The small functions called for every pixel, such as adding a range to the result or checking an input, were in a separate C file, so the compiler could not merge them into the loops. They are now inline, with only the rare cases (errors and growing a buffer) left as function calls. To measure this, inlining was switched off in the final code:
    - Without the inline range and stack functions, circles and boxes take 12–18% longer, and polygons 5% longer or less.
    - Without the inline input checks, `angle_to_pixel` takes 27% longer. `pixel_to_angle` and `nest_to_ring` do not change.
- **Less trigonometry.** `angle_to_pixel` calculated a sine that is only needed near the poles, which cost about 6%. Box queries now compare cosines first, and only calculate the angle for pixels close to the box's upper and lower edges.
- **Less setup.** Convex polygon queries prepared limits for all 30 resolution levels. They now prepare only the levels they use.

### Memory

Memory use was not the source of the speedups, and for most operations it has not changed. The result itself takes nearly all of it. This is the peak on the M2 beyond the size of the result:

| Operation | Result | Extra, 1.8.0 | Extra, branch |
|---|---:|---:|---:|
| box, 30°, nest, nside 8192 | 139 MB | under 1 MB | under 1 MB |
| box, 30°, ring, nside 8192 | 139 MB | under 1 MB | 7 MB |
| `reorder`, ring to nest, nside 2048 map | 403 MB | 51 MB | 51 MB |
| `reorder`, nest to ring, nside 2048 map | 403 MB | 51 MB | 34 MB |
| convex polygon, 20,000 vertices, nside 1024 | 0.2 MB | 16 MB | 6 MB |
| non-convex polygon, 20,000 vertices, nside 1024 | 0.2 MB | 6.3 MB | 6.6 MB |

- **Ring boxes** use slightly more, for the list of runs. 1.8.0 converted and sorted the pixels in place. Up to 256 runs fit in a fixed buffer, so small queries do not allocate memory for them.
- **`reorder`** reads or writes the map in slices, so one of its two index lookups is gone. This made it 1.6x faster in step 3, but it only lowers the peak memory from nest to ring.
- **Convex polygons** use less, because of the smaller setup described above.

### Threads

Queries already released Python's global lock while searching. They now also release it while building, converting and sorting the result, which was most of the time for large ring boxes in 1.8.0.

### What was left out

- **Compiler flags:** `-O3` gave no gain. `-flto` gave 5–15% on the array functions, but could break some source installs.
- **Vector instructions:** AVX2, AVX-512 and NEON versions of the main array conversions are on the `optimization_vectorized` branch. In 1-thread tests they were 1.6–17x faster than this branch, depending on the function and processor, but they change the last digits of some results.

## Are the results the same?

On the M2, the two versions returned byte-identical results in all but 5 of the 86 array, query and scalar benchmarks. Those 5 differ because of bug fixes:

- **Ellipses (4):** the axes now have the requested lengths. For the 5° x 3° ellipse here, 229,879 pixels are returned instead of 230,061.
- **`vector_to_angle` (1):** a more accurate formula changes the last digits.

The ellipse timings therefore compare very slightly different shapes.

On the EPYCs, only the large ellipses differed among the outputs that were checked. `pixel_to_angle` and `pixel_to_vector` with nest ordering were not checked there. The branch returned byte-identical query results on all three machines, including the ellipses.

## How this was measured

- **Versions:** `main` at f376524 (tagged 1.8.0) and `optimization`, both built with the same compiler and the default flags on each machine. Large boxes, ellipses and non-convex polygons with ring ordering, and the ring boxes in the thread tables, were measured with `optimization` at 83da450. Everything else was measured at 60f537e.
- **Changes between those two:** 83da450 only changes how those ring queries are converted. The whole EPYC and M2 benchmark script was run again with it. On the 9555, 113 of the 116 other results were within 3% of the earlier run.
- **7713 timing shifts:** in that second run, more than half of the other results on the 7713 were 10–25% slower, and eight were slower still. This included functions whose code had not changed, and the 9555 showed no such shift, so the earlier timings were kept. The updated 7713 ring timings may be slow by a similar amount.
- **M2:** Apple M2 (4 performance and 4 efficiency cores), macOS 27.2.1, on battery power with other applications open. Python 3.13.16, numpy 2.5.4, clang 21.1.8.
- **M2 method:** each version ran in its own process, alternating between the two for three rounds (two for threads). Times are the fastest of all repeats. Large queries and many-vertex polygons used longer runs because their timings varied more.
- **Step-by-step table, inlining and memory:** each stage was built from its commit and measured on the M2 in the same way, for three rounds. These use 500,000 points, a map at nside 512, and shapes about two pixels across at nside 4096 for the small queries. Memory is the increase in peak memory of a new process for each operation.
- **EPYC:** AMD EPYC 7713 and 9555 (64 cores per processor), Linux. Python 3.13.18, numpy 2.4.6, gcc 15.3.0 (conda-forge).
- **EPYC method:** one run of `prototype/benchmark.py` for each version, on the `optimization_vectorized` branch. Times are the fastest of the repeats in that run. The nest conversions were measured twice in the run, and the faster time is used.
- **Limits:** Windows and other processors may show different speedups.
