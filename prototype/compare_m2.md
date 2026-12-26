**main** (reference)
- hpgeom: 1.8.0
- path: /Users/erykoff/src/hpgeom/builds/main/hpgeom
- vectorized kernels: not compiled in
- cpu: arm
- cpu supports: unknown
- python: 3.13.16
- numpy: 2.5.4

**optimization**
- hpgeom: 1.8.1.dev9+g60f537e8a
- path: /Users/erykoff/src/hpgeom/builds/optimization/hpgeom
- vectorized kernels: not compiled in
- cpu: arm
- cpu supports: unknown
- python: 3.13.16
- numpy: 2.5.4

**vectorized**
- hpgeom: 1.8.1.dev11+g6d3c1b999
- path: /Users/erykoff/src/hpgeom/builds/vectorized/hpgeom
- vectorized kernels: compiled in
- cpu: arm
- cpu supports: unknown
- python: 3.13.16
- numpy: 2.5.4


### Array functions, 1,000,000 elements

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest|35.4 ms|18.8 ms|11.4 ms|1.89x|3.10x|same|
|pixel_to_angle, nest|30.8 ms|21 ms|8.86 ms|1.47x|3.48x|differs|
|vector_to_pixel, nest|59.1 ms|52.9 ms|10.7 ms|1.12x|5.50x|same|
|pixel_to_vector, nest|35.6 ms|27.3 ms|9.22 ms|1.30x|3.86x|differs|
|neighbors, nest|24.7 ms|16.4 ms|15.5 ms|1.51x|1.60x|same|
|get_interpolation_weights, nest|113 ms|100 ms|100 ms|1.13x|1.13x|same|
|angle_to_pixel, ring|32.9 ms|17.3 ms|9.04 ms|1.90x|3.64x|same|
|pixel_to_angle, ring|26.6 ms|17.2 ms|17.2 ms|1.55x|1.55x|same|
|vector_to_pixel, ring|57.7 ms|50.6 ms|50.6 ms|1.14x|1.14x|same|
|pixel_to_vector, ring|34.3 ms|25 ms|25 ms|1.37x|1.37x|same|
|neighbors, ring|45 ms|35.4 ms|35.4 ms|1.27x|1.27x|same|
|get_interpolation_weights, ring|79.5 ms|67 ms|67 ms|1.19x|1.19x|same|
|nest_to_ring|20.1 ms|9.35 ms|9.38 ms|2.16x|2.15x|same|
|ring_to_nest|20.3 ms|9.68 ms|9.67 ms|2.10x|2.10x|same|

### Array functions, 1,000 elements

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest|35 us|18 us|11.9 us|1.94x|2.95x|same|
|pixel_to_angle, nest|27.6 us|15.4 us|9.03 us|1.80x|3.06x|differs|
|vector_to_pixel, nest|30.8 us|18.9 us|10.9 us|1.63x|2.84x|same|
|pixel_to_vector, nest|29.4 us|14.9 us|8.99 us|1.97x|3.27x|differs|
|angle_to_pixel, ring|33 us|17.1 us|9.46 us|1.93x|3.49x|same|
|pixel_to_angle, ring|24.5 us|13.3 us|13.5 us|1.84x|1.82x|same|
|vector_to_pixel, ring|28.2 us|19.4 us|24.7 us|1.45x|1.14x|same|
|pixel_to_vector, ring|28.4 us|14.4 us|14.6 us|1.97x|1.94x|same|

### Large queries, nside 4096

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, radius 10 deg, nest|1.6 ms|1.28 ms|1.27 ms|1.25x|1.26x|same|
|ellipse, 5 x 3 deg, nest|1.13 ms|971 us|915 us|1.16x|1.23x|differs|
|box, 10 x 10 deg, nest|1.27 ms|729 us|752 us|1.74x|1.69x|same|
|convex polygon, 10 deg, nest|1.09 ms|683 us|816 us|1.60x|1.34x|same|
|non-convex polygon, 10 deg, nest|1.21 ms|1.37 ms|1.36 ms|0.88x|0.88x|same|
|circle, radius 10 deg, nest, inclusive|2.73 ms|2.18 ms|2.18 ms|1.25x|1.25x|same|
|ellipse, 5 x 3 deg, nest, inclusive|1.77 ms|1.42 ms|1.42 ms|1.24x|1.24x|differs|
|box, 10 x 10 deg, nest, inclusive|1.9 ms|976 us|983 us|1.95x|1.94x|same|
|convex polygon, 10 deg, nest, inclusive|1.55 ms|944 us|1.07 ms|1.64x|1.44x|same|
|non-convex polygon, 10 deg, nest, inclusive|1.79 ms|1.97 ms|2.05 ms|0.91x|0.88x|same|
|circle, radius 10 deg, ring|489 us|498 us|500 us|0.98x|0.98x|same|
|ellipse, 5 x 3 deg, ring|7.45 ms|2.92 ms|3.07 ms|2.55x|2.42x|differs|
|box, 10 x 10 deg, ring|15.3 ms|4.6 ms|5.02 ms|3.33x|3.05x|same|
|convex polygon, 10 deg, ring|447 us|306 us|426 us|1.46x|1.05x|same|
|non-convex polygon, 10 deg, ring|10.3 ms|4.16 ms|4.19 ms|2.48x|2.46x|same|
|circle, radius 10 deg, ring, inclusive|1.24 ms|1.25 ms|1.25 ms|0.99x|0.99x|same|
|ellipse, 5 x 3 deg, ring, inclusive|8.15 ms|3.37 ms|3.63 ms|2.42x|2.25x|differs|
|box, 10 x 10 deg, ring, inclusive|15.9 ms|4.84 ms|4.83 ms|3.29x|3.29x|same|
|convex polygon, 10 deg, ring, inclusive|1.83 ms|1.76 ms|1.86 ms|1.04x|0.98x|same|
|non-convex polygon, 10 deg, ring, inclusive|10.9 ms|4.7 ms|4.9 ms|2.32x|2.23x|same|

### Polygons with many vertices, radius 5 deg, nest

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|convex, 64 vertices, nside 4096|2.82 ms|1.01 ms|1.13 ms|2.80x|2.49x|same|
|convex, 512 vertices, nside 4096|14.9 ms|1.8 ms|1.9 ms|8.31x|7.87x|same|
|non-convex, 40 vertices, nside 4096|2.17 ms|2.33 ms|2.45 ms|0.93x|0.89x|same|
|non-convex, 2,000 vertices, nside 1024|4.65 ms|2.04 ms|2.09 ms|2.28x|2.22x|same|
|non-convex, 10,000 vertices, nside 1024|84.6 ms|7.48 ms|7.51 ms|11.32x|11.27x|same|

### Small queries, about 2 pixels across, nside 128 (per query)

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, nest|6.47 us|3.64 us|3.7 us|1.78x|1.75x|same|
|ellipse, nest|8.55 us|5.72 us|5.72 us|1.50x|1.50x|same|
|box, nest|11.5 us|4.2 us|4.08 us|2.74x|2.82x|same|
|convex polygon, nest|18.4 us|5.84 us|6.03 us|3.14x|3.04x|same|
|non-convex polygon, nest|12.5 us|7.34 us|7.46 us|1.70x|1.67x|same|
|circle, nest, inclusive|9.06 us|5.55 us|5.8 us|1.63x|1.56x|same|
|ellipse, nest, inclusive|13 us|9.14 us|9.37 us|1.43x|1.39x|same|
|box, nest, inclusive|15.4 us|8.13 us|8.28 us|1.90x|1.86x|same|
|convex polygon, nest, inclusive|16.1 us|8.97 us|9.47 us|1.79x|1.70x|same|
|non-convex polygon, nest, inclusive|16.3 us|11.7 us|11.7 us|1.40x|1.39x|same|
|circle, ring|739 ns|801 ns|795 ns|0.92x|0.93x|same|
|ellipse, ring|8.95 us|5.87 us|6.02 us|1.52x|1.49x|same|
|box, ring|11.9 us|4.4 us|4.36 us|2.70x|2.73x|same|
|convex polygon, ring|26.9 us|2.68 us|2.73 us|10.03x|9.84x|same|
|non-convex polygon, ring|13.2 us|8.02 us|8.08 us|1.64x|1.63x|same|
|circle, ring, inclusive|4.34 us|2.56 us|2.56 us|1.69x|1.69x|same|
|ellipse, ring, inclusive|13.5 us|9.51 us|9.56 us|1.42x|1.42x|same|
|box, ring, inclusive|15.9 us|8.6 us|8.58 us|1.85x|1.85x|same|
|convex polygon, ring, inclusive|9.34 us|9.71 us|9.97 us|0.96x|0.94x|same|
|non-convex polygon, ring, inclusive|17.1 us|12.3 us|12.4 us|1.40x|1.38x|same|

### Small queries, about 2 pixels across, nside 4096 (per query)

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, nest|8.62 us|3.58 us|3.68 us|2.41x|2.34x|same|
|ellipse, nest|11.5 us|5.65 us|5.58 us|2.05x|2.07x|same|
|box, nest|16.8 us|3.97 us|3.93 us|4.22x|4.27x|same|
|convex polygon, nest|26.3 us|5.59 us|5.86 us|4.69x|4.48x|same|
|non-convex polygon, nest|17.1 us|7.48 us|7.62 us|2.28x|2.24x|same|
|circle, nest, inclusive|10.8 us|5.58 us|5.79 us|1.94x|1.87x|same|
|ellipse, nest, inclusive|16.1 us|9.47 us|9.43 us|1.70x|1.70x|same|
|box, nest, inclusive|20.6 us|7.92 us|7.97 us|2.60x|2.59x|same|
|convex polygon, nest, inclusive|19.5 us|9.08 us|9.38 us|2.15x|2.08x|same|
|non-convex polygon, nest, inclusive|21 us|11.9 us|12 us|1.76x|1.76x|same|
|circle, ring|725 ns|801 ns|802 ns|0.91x|0.90x|same|
|ellipse, ring|12 us|5.83 us|5.99 us|2.05x|2.00x|same|
|box, ring|17.2 us|4.29 us|4.3 us|4.01x|4.01x|same|
|convex polygon, ring|693 us|2.68 us|2.65 us|258.67x|261.07x|same|
|non-convex polygon, ring|17.8 us|8.19 us|8.17 us|2.17x|2.18x|same|
|circle, ring, inclusive|31.8 us|2.68 us|2.74 us|11.87x|11.61x|same|
|ellipse, ring, inclusive|16.6 us|9.83 us|9.6 us|1.69x|1.73x|same|
|box, ring, inclusive|21.1 us|8.42 us|8.44 us|2.50x|2.50x|same|
|convex polygon, ring, inclusive|21.4 us|21.8 us|22.4 us|0.98x|0.96x|same|
|non-convex polygon, ring, inclusive|21.9 us|12.6 us|12.4 us|1.74x|1.76x|same|

### Small queries, about 2 pixels across, nside 131072 (per query)

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, nest|10.6 us|3.55 us|3.73 us|2.99x|2.85x|same|
|ellipse, nest|15 us|5.82 us|5.8 us|2.58x|2.59x|same|
|box, nest|22.1 us|4.01 us|3.95 us|5.51x|5.58x|same|
|convex polygon, nest|34.2 us|5.78 us|6.04 us|5.91x|5.65x|same|
|non-convex polygon, nest|21.8 us|7.66 us|7.58 us|2.85x|2.88x|same|
|circle, nest, inclusive|13.3 us|5.74 us|5.83 us|2.32x|2.28x|same|
|ellipse, nest, inclusive|19.6 us|9.24 us|9.26 us|2.12x|2.12x|same|
|box, nest, inclusive|25.9 us|7.96 us|7.99 us|3.25x|3.24x|same|
|convex polygon, nest, inclusive|22.9 us|9.03 us|9.5 us|2.54x|2.41x|same|
|non-convex polygon, nest, inclusive|25.6 us|11.7 us|11.8 us|2.18x|2.18x|same|
|circle, ring|727 ns|812 ns|809 ns|0.90x|0.90x|same|
|ellipse, ring|15.1 us|5.96 us|6.11 us|2.53x|2.47x|same|
|box, ring|22.4 us|4.3 us|4.32 us|5.22x|5.20x|same|
|convex polygon, ring|22.3 ms|2.67 us|2.65 us|8343.81x|8418.14x|same|
|non-convex polygon, ring|22.5 us|8.21 us|8.27 us|2.74x|2.72x|same|
|circle, ring, inclusive|3.15 ms|2.71 us|2.78 us|1163.13x|1133.40x|same|
|ellipse, ring, inclusive|19.6 us|9.58 us|9.85 us|2.05x|1.99x|same|
|box, ring, inclusive|26.4 us|8.27 us|8.5 us|3.19x|3.11x|same|
|convex polygon, ring, inclusive|89 us|90.2 us|90.3 us|0.99x|0.99x|same|
|non-convex polygon, ring, inclusive|26.3 us|12.3 us|12.6 us|2.14x|2.08x|same|

### Threads: 1

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|36.4 ms|18.6 ms|11.1 ms|1.95x|3.27x|same|
|pixel_to_angle, nest, 1,000,000 elements|31.6 ms|20.7 ms|8.69 ms|1.53x|3.64x|differs|
|vector_to_pixel, nest, 1,000,000 elements|60.7 ms|51.9 ms|10.4 ms|1.17x|5.82x|same|
|pixel_to_vector, nest, 1,000,000 elements|36.6 ms|26.6 ms|9.27 ms|1.37x|3.95x|differs|
|32 queries: circle, radius 10 deg, nest|111 ms|92.1 ms|95.1 ms|1.20x|1.17x|same|
|32 queries: box, 20 x 20 deg, ring|2.16 s|671 ms|670 ms|3.23x|3.23x|same|

### Threads: 4

| |main|optimization|vectorized|optimization speedup|vectorized speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|9.78 ms|5.07 ms|3.14 ms|1.93x|3.12x|same|
|pixel_to_angle, nest, 1,000,000 elements|8.63 ms|5.7 ms|2.54 ms|1.52x|3.39x|differs|
|vector_to_pixel, nest, 1,000,000 elements|16.2 ms|13.8 ms|2.96 ms|1.18x|5.48x|same|
|pixel_to_vector, nest, 1,000,000 elements|10 ms|7.28 ms|2.66 ms|1.38x|3.77x|differs|
|32 queries: circle, radius 10 deg, nest|76 ms|56.6 ms|55.2 ms|1.34x|1.38x|same|
|32 queries: box, 20 x 20 deg, ring|651 ms|240 ms|239 ms|2.71x|2.72x|same|
