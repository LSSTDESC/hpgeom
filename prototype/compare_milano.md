**main** (reference)
- hpgeom: 1.8.0
- path: /sdf/home/e/erykoff/src/hpgeom/builds/main/hpgeom
- vectorized kernels: not compiled in
- cpu: AMD EPYC 7713 64-Core Processor
- cpu supports: fma avx2
- python: 3.13.18
- numpy: 2.4.6

**optimization**
- hpgeom: 1.8.1.dev9+g60f537e8a
- path: /sdf/home/e/erykoff/src/hpgeom/builds/optimization/hpgeom
- vectorized kernels: not compiled in
- cpu: AMD EPYC 7713 64-Core Processor
- cpu supports: fma avx2
- python: 3.13.18
- numpy: 2.4.6

**avx2**
- hpgeom: 1.8.1.dev12+g1623049cf
- path: /sdf/home/e/erykoff/src/hpgeom/builds/avx2/hpgeom
- vectorized kernels: compiled in
- cpu: AMD EPYC 7713 64-Core Processor
- cpu supports: fma avx2
- python: 3.13.18
- numpy: 2.4.6


### Array functions, 1,000,000 elements

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest|65.2 ms|50.7 ms|11.1 ms|1.29x|5.85x|same|
|pixel_to_angle, nest|50.8 ms|41.3 ms|7.22 ms|1.23x|7.03x|differs|
|vector_to_pixel, nest|77.4 ms|72.7 ms|9.88 ms|1.06x|7.83x|same|
|pixel_to_vector, nest|74.3 ms|68.3 ms|7.87 ms|1.09x|9.44x|differs|
|neighbors, nest|50.2 ms|34.2 ms|30.3 ms|1.47x|1.66x|same|
|get_interpolation_weights, nest|182 ms|187 ms|180 ms|0.97x|1.01x|same|
|angle_to_pixel, ring|51.7 ms|41.1 ms|8.46 ms|1.26x|6.12x|same|
|pixel_to_angle, ring|47.3 ms|36.5 ms|35.9 ms|1.29x|1.32x|same|
|vector_to_pixel, ring|66.1 ms|59.8 ms|50.9 ms|1.11x|1.30x|same|
|pixel_to_vector, ring|62.7 ms|58.8 ms|55.6 ms|1.07x|1.13x|same|
|neighbors, ring|104 ms|101 ms|89.3 ms|1.03x|1.17x|same|
|get_interpolation_weights, ring|98.4 ms|105 ms|98.8 ms|0.94x|1.00x|same|
|nest_to_ring|24.6 ms|20.2 ms|17.1 ms|1.22x|1.43x|same|
|ring_to_nest|30.8 ms|23.4 ms|21.7 ms|1.31x|1.42x|same|

### Array functions, 1,000 elements

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest|41.7 us|31.5 us|11.6 us|1.32x|3.60x|same|
|pixel_to_angle, nest|35.7 us|27.9 us|8.77 us|1.28x|4.07x|differs|
|vector_to_pixel, nest|46.1 us|41.7 us|11.2 us|1.11x|4.11x|same|
|pixel_to_vector, nest|48.2 us|43.7 us|8.63 us|1.10x|5.59x|differs|
|angle_to_pixel, ring|37.9 us|27.9 us|8.33 us|1.36x|4.54x|same|
|pixel_to_angle, ring|29.6 us|22.7 us|21.8 us|1.31x|1.36x|same|
|vector_to_pixel, ring|40.6 us|35.5 us|33.5 us|1.14x|1.21x|same|
|pixel_to_vector, ring|42.1 us|34.1 us|33 us|1.24x|1.28x|same|

### Large queries, nside 4096

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, radius 10 deg, nest|1.81 ms|1.93 ms|1.59 ms|0.94x|1.14x|same|
|ellipse, 5 x 3 deg, nest|2 ms|1.55 ms|1.51 ms|1.28x|1.32x|differs|
|box, 10 x 10 deg, nest|2.27 ms|1.39 ms|1.35 ms|1.63x|1.69x|same|
|convex polygon, 10 deg, nest|1.73 ms|1.21 ms|1.13 ms|1.44x|1.54x|same|
|non-convex polygon, 10 deg, nest|2.56 ms|2.07 ms|2.02 ms|1.24x|1.27x|same|
|circle, radius 10 deg, nest, inclusive|3.07 ms|2.37 ms|2.32 ms|1.30x|1.32x|same|
|ellipse, 5 x 3 deg, nest, inclusive|2.65 ms|2.56 ms|2.44 ms|1.04x|1.09x|differs|
|box, 10 x 10 deg, nest, inclusive|2.69 ms|1.95 ms|1.88 ms|1.38x|1.43x|same|
|convex polygon, 10 deg, nest, inclusive|2.19 ms|1.79 ms|1.71 ms|1.22x|1.28x|same|
|non-convex polygon, 10 deg, nest, inclusive|3.45 ms|3.93 ms|3.23 ms|0.88x|1.07x|same|
|circle, radius 10 deg, ring|512 us|603 us|505 us|0.85x|1.02x|same|
|ellipse, 5 x 3 deg, ring|7.89 ms|8.1 ms|7.32 ms|0.97x|1.08x|differs|
|box, 10 x 10 deg, ring|14.3 ms|14.1 ms|12.8 ms|1.01x|1.11x|same|
|convex polygon, 10 deg, ring|430 us|354 us|336 us|1.22x|1.28x|same|
|non-convex polygon, 10 deg, ring|10.9 ms|10.3 ms|9.47 ms|1.05x|1.15x|same|
|circle, radius 10 deg, ring, inclusive|1.14 ms|1.14 ms|1.28 ms|1.00x|0.89x|same|
|ellipse, 5 x 3 deg, ring, inclusive|8.56 ms|8.62 ms|8.31 ms|0.99x|1.03x|differs|
|box, 10 x 10 deg, ring, inclusive|15.7 ms|16.6 ms|14.2 ms|0.95x|1.10x|same|
|convex polygon, 10 deg, ring, inclusive|3 ms|3.57 ms|3.86 ms|0.84x|0.78x|same|
|non-convex polygon, 10 deg, ring, inclusive|11.8 ms|13.5 ms|12.8 ms|0.88x|0.92x|same|

### Polygons with many vertices, radius 5 deg, nest

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|convex, 64 vertices, nside 4096|3.24 ms|1.25 ms|1.19 ms|2.60x|2.71x|same|
|convex, 512 vertices, nside 4096|17.6 ms|2.36 ms|2.32 ms|7.46x|7.59x|same|
|non-convex, 40 vertices, nside 4096|3.75 ms|3.62 ms|3.56 ms|1.04x|1.05x|same|
|non-convex, 2,000 vertices, nside 1024|6.05 ms|3 ms|2.89 ms|2.02x|2.09x|same|
|non-convex, 10,000 vertices, nside 1024|131 ms|12.9 ms|12.4 ms|10.14x|10.58x|same|

### Small queries, about 2 pixels across, nside 128 (per query)

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, nest|7.81 us|5.32 us|5.15 us|1.47x|1.52x|same|
|ellipse, nest|14 us|9.27 us|9.1 us|1.52x|1.54x|same|
|box, nest|18.3 us|7.76 us|7.58 us|2.36x|2.42x|same|
|convex polygon, nest|27 us|8.5 us|8.48 us|3.18x|3.19x|same|
|non-convex polygon, nest|21.5 us|12.6 us|12.5 us|1.71x|1.72x|same|
|circle, nest, inclusive|11.2 us|8.52 us|8.39 us|1.31x|1.33x|same|
|ellipse, nest, inclusive|21.2 us|16 us|15.8 us|1.32x|1.35x|same|
|box, nest, inclusive|24 us|14.2 us|14.1 us|1.69x|1.71x|same|
|convex polygon, nest, inclusive|23.8 us|13 us|12.9 us|1.83x|1.84x|same|
|non-convex polygon, nest, inclusive|27.6 us|19.1 us|20 us|1.45x|1.38x|same|
|circle, ring|1.12 us|1.19 us|1.19 us|0.94x|0.94x|same|
|ellipse, ring|15 us|9.89 us|9.76 us|1.52x|1.54x|same|
|box, ring|19.2 us|8.3 us|8.14 us|2.31x|2.35x|same|
|convex polygon, ring|39 us|4.18 us|4.2 us|9.32x|9.29x|same|
|non-convex polygon, ring|22.9 us|13.8 us|13.8 us|1.66x|1.66x|same|
|circle, ring, inclusive|8.72 us|4.23 us|4.22 us|2.06x|2.07x|same|
|ellipse, ring, inclusive|22.3 us|16.9 us|16.6 us|1.31x|1.34x|same|
|box, ring, inclusive|24.9 us|14.9 us|14.7 us|1.67x|1.70x|same|
|convex polygon, ring, inclusive|16.9 us|17.4 us|20.5 us|0.97x|0.83x|same|
|non-convex polygon, ring, inclusive|29.2 us|20.5 us|20.5 us|1.42x|1.43x|same|

### Small queries, about 2 pixels across, nside 4096 (per query)

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, nest|10.6 us|5.15 us|5.15 us|2.07x|2.07x|same|
|ellipse, nest|19.7 us|7.44 us|7.62 us|2.65x|2.59x|same|
|box, nest|26.4 us|9.05 us|7.33 us|2.91x|3.60x|same|
|convex polygon, nest|39.5 us|8.48 us|8.33 us|4.66x|4.74x|same|
|non-convex polygon, nest|31.6 us|12.9 us|12.8 us|2.45x|2.46x|same|
|circle, nest, inclusive|14 us|8.4 us|8.31 us|1.67x|1.68x|same|
|ellipse, nest, inclusive|26.9 us|12.7 us|12.9 us|2.11x|2.08x|same|
|box, nest, inclusive|31.8 us|14 us|16.3 us|2.27x|1.95x|same|
|convex polygon, nest, inclusive|28.3 us|13 us|15.3 us|2.18x|1.84x|same|
|non-convex polygon, nest, inclusive|36.3 us|19.3 us|23.1 us|1.88x|1.57x|same|
|circle, ring|1.12 us|1.18 us|1.41 us|0.94x|0.79x|same|
|ellipse, ring|20.7 us|8.07 us|9.83 us|2.56x|2.10x|same|
|box, ring|27 us|8.14 us|9.53 us|3.32x|2.84x|same|
|convex polygon, ring|1.32 ms|4.17 us|4.94 us|317.66x|268.26x|same|
|non-convex polygon, ring|37.6 us|14.2 us|16.9 us|2.64x|2.23x|same|
|circle, ring, inclusive|91.5 us|4.2 us|4.86 us|21.80x|18.84x|same|
|ellipse, ring, inclusive|33.3 us|13.6 us|16.4 us|2.45x|2.03x|same|
|box, ring, inclusive|36.6 us|14.7 us|17.2 us|2.50x|2.12x|same|
|convex polygon, ring, inclusive|55.2 us|49.8 us|81.4 us|1.11x|0.68x|same|
|non-convex polygon, ring, inclusive|38.4 us|21 us|24.9 us|1.83x|1.54x|same|

### Small queries, about 2 pixels across, nside 131072 (per query)

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|circle, nest|13.5 us|5.25 us|6.2 us|2.57x|2.18x|same|
|ellipse, nest|25.4 us|7.51 us|9.23 us|3.38x|2.75x|same|
|box, nest|40.7 us|7.58 us|9.05 us|5.37x|4.50x|same|
|convex polygon, nest|49.5 us|10.6 us|10.5 us|4.66x|4.69x|same|
|non-convex polygon, nest|38.8 us|15.9 us|13.2 us|2.44x|2.93x|same|
|circle, nest, inclusive|16.8 us|10.1 us|8.39 us|1.66x|2.01x|same|
|ellipse, nest, inclusive|32.6 us|15.3 us|13 us|2.12x|2.51x|same|
|box, nest, inclusive|39.7 us|16.8 us|13.8 us|2.37x|2.87x|same|
|convex polygon, nest, inclusive|32.9 us|15.9 us|13.4 us|2.06x|2.45x|same|
|non-convex polygon, nest, inclusive|44.6 us|23.5 us|19.7 us|1.90x|2.27x|same|
|circle, ring|1.12 us|1.46 us|1.23 us|0.77x|0.92x|same|
|ellipse, ring|26.2 us|9.67 us|8.27 us|2.71x|3.17x|same|
|box, ring|34.9 us|9.78 us|8.12 us|3.57x|4.29x|same|
|convex polygon, ring|39.8 ms|4.92 us|4.14 us|8080.43x|9609.06x|same|
|non-convex polygon, ring|47.6 us|17.5 us|14.5 us|2.72x|3.28x|same|
|circle, ring, inclusive|8.69 ms|5.02 us|4.1 us|1733.38x|2119.95x|same|
|ellipse, ring, inclusive|40.1 us|16.4 us|13.9 us|2.45x|2.88x|same|
|box, ring, inclusive|48.4 us|17.6 us|14.6 us|2.75x|3.32x|same|
|convex polygon, ring, inclusive|254 us|257 us|396 us|0.99x|0.64x|same|
|non-convex polygon, ring, inclusive|55.2 us|25.6 us|21.3 us|2.16x|2.59x|same|

### Threads: 1

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|65.4 ms|50.6 ms|11.7 ms|1.29x|5.59x|same|
|pixel_to_angle, nest, 1,000,000 elements|50.9 ms|41.3 ms|8.14 ms|1.23x|6.25x|differs|
|vector_to_pixel, nest, 1,000,000 elements|74.6 ms|72.7 ms|11 ms|1.03x|6.77x|same|
|pixel_to_vector, nest, 1,000,000 elements|71 ms|68.2 ms|7.5 ms|1.04x|9.47x|differs|
|32 queries: circle, radius 10 deg, nest|130 ms|124 ms|122 ms|1.05x|1.07x|same|
|32 queries: box, 20 x 20 deg, ring|2.1 s|2.05 s|1.86 s|1.02x|1.13x|same|

### Threads: 8

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|8.48 ms|6.63 ms|1.8 ms|1.28x|4.72x|same|
|pixel_to_angle, nest, 1,000,000 elements|6.94 ms|5.44 ms|1.38 ms|1.28x|5.04x|differs|
|vector_to_pixel, nest, 1,000,000 elements|10.1 ms|9.04 ms|1.73 ms|1.12x|5.82x|same|
|pixel_to_vector, nest, 1,000,000 elements|10 ms|8.82 ms|1.33 ms|1.14x|7.55x|differs|
|32 queries: circle, radius 10 deg, nest|79.8 ms|70.3 ms|68.8 ms|1.14x|1.16x|same|
|32 queries: box, 20 x 20 deg, ring|1.2 s|394 ms|370 ms|3.05x|3.24x|same|

### Threads: 32

| |main|optimization|avx2|optimization speedup|avx2 speedup|Output|
|---|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|5.09 ms|4.38 ms|1.6 ms|1.16x|3.17x|same|
|pixel_to_angle, nest, 1,000,000 elements|4.45 ms|3.73 ms|1.48 ms|1.19x|3.01x|differs|
|vector_to_pixel, nest, 1,000,000 elements|5.92 ms|5.57 ms|1.6 ms|1.06x|3.70x|same|
|pixel_to_vector, nest, 1,000,000 elements|5.93 ms|5.39 ms|1.5 ms|1.10x|3.95x|differs|
|32 queries: circle, radius 10 deg, nest|81 ms|69 ms|68.5 ms|1.17x|1.18x|same|
|32 queries: box, 20 x 20 deg, ring|1.22 s|319 ms|317 ms|3.83x|3.85x|same|
