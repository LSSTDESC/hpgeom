**main** (reference)
- hpgeom: 1.8.0
- path: /sdf/home/e/erykoff/src/hpgeom/builds/main/hpgeom
- vectorized kernels: not compiled in
- cpu: AMD EPYC 9555 64-Core Processor
- cpu supports: fma avx2 avx512f avx512dq
- python: 3.13.18
- numpy: 2.4.6

**optimization**
- hpgeom: 1.8.1.dev9+g60f537e8a
- path: /sdf/home/e/erykoff/src/hpgeom/builds/optimization/hpgeom
- vectorized kernels: not compiled in
- cpu: AMD EPYC 9555 64-Core Processor
- cpu supports: fma avx2 avx512f avx512dq
- python: 3.13.18
- numpy: 2.4.6

**avx2**
- hpgeom: 1.8.1.dev12+g1623049cf
- path: /sdf/home/e/erykoff/src/hpgeom/builds/avx2/hpgeom
- vectorized kernels: compiled in
- cpu: AMD EPYC 9555 64-Core Processor
- cpu supports: fma avx2 avx512f avx512dq
- python: 3.13.18
- numpy: 2.4.6

**avx512**
- hpgeom: 1.8.1.dev12+g1623049cf
- path: /sdf/home/e/erykoff/src/hpgeom/builds/avx512/hpgeom
- vectorized kernels: compiled in
- cpu: AMD EPYC 9555 64-Core Processor
- cpu supports: fma avx2 avx512f avx512dq
- python: 3.13.18
- numpy: 2.4.6


### Array functions, 1,000,000 elements

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest|40.3 ms|31.5 ms|8.53 ms|2.91 ms|1.28x|4.72x|13.84x|same|
|pixel_to_angle, nest|29.7 ms|25 ms|5.07 ms|2.17 ms|1.19x|5.86x|13.68x|differs|
|vector_to_pixel, nest|61.3 ms|45.3 ms|8.23 ms|3.32 ms|1.35x|7.45x|18.45x|same|
|pixel_to_vector, nest|56.2 ms|36.4 ms|5.04 ms|2.14 ms|1.54x|11.13x|26.27x|differs|
|neighbors, nest|24.2 ms|17.6 ms|16.9 ms|17 ms|1.37x|1.43x|1.43x|same|
|get_interpolation_weights, nest|115 ms|110 ms|110 ms|110 ms|1.05x|1.04x|1.05x|same|
|angle_to_pixel, ring|33.9 ms|25 ms|5.6 ms|2.24 ms|1.36x|6.05x|15.15x|same|
|pixel_to_angle, ring|29.4 ms|23 ms|23.2 ms|23.2 ms|1.27x|1.27x|1.27x|same|
|vector_to_pixel, ring|59.9 ms|36.8 ms|37.2 ms|36.9 ms|1.63x|1.61x|1.62x|same|
|pixel_to_vector, ring|58.9 ms|36.9 ms|37.3 ms|37 ms|1.60x|1.58x|1.59x|same|
|neighbors, ring|56.2 ms|49.9 ms|48.3 ms|48 ms|1.13x|1.16x|1.17x|same|
|get_interpolation_weights, ring|65.7 ms|61.3 ms|61.9 ms|61.5 ms|1.07x|1.06x|1.07x|same|
|nest_to_ring|15.8 ms|11 ms|10.9 ms|10.8 ms|1.44x|1.46x|1.47x|same|
|ring_to_nest|20.5 ms|15 ms|15.2 ms|14.9 ms|1.36x|1.35x|1.38x|same|

### Array functions, 1,000 elements

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest|28.1 us|19.9 us|9.33 us|3.7 us|1.41x|3.01x|7.59x|same|
|pixel_to_angle, nest|24.1 us|18.2 us|5.92 us|3.02 us|1.32x|4.07x|7.99x|differs|
|vector_to_pixel, nest|28.1 us|24.3 us|9.01 us|4.17 us|1.15x|3.12x|6.74x|same|
|pixel_to_vector, nest|28.7 us|25 us|5.98 us|3.04 us|1.15x|4.80x|9.45x|differs|
|angle_to_pixel, ring|25.7 us|18.3 us|6.36 us|3.04 us|1.40x|4.04x|8.45x|same|
|pixel_to_angle, ring|19.1 us|13.4 us|13.3 us|13.3 us|1.42x|1.43x|1.44x|same|
|vector_to_pixel, ring|25.6 us|21.6 us|21.3 us|21.7 us|1.18x|1.20x|1.18x|same|
|pixel_to_vector, ring|26.3 us|23.2 us|21.9 us|21.9 us|1.14x|1.20x|1.20x|same|

### Large queries, nside 4096

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|circle, radius 10 deg, nest|1.23 ms|1.14 ms|1.13 ms|1.18 ms|1.08x|1.09x|1.05x|same|
|ellipse, 5 x 3 deg, nest|1.12 ms|1.04 ms|1.06 ms|1.06 ms|1.08x|1.06x|1.06x|differs|
|box, 10 x 10 deg, nest|1.28 ms|883 us|859 us|863 us|1.45x|1.49x|1.49x|same|
|convex polygon, 10 deg, nest|908 us|780 us|766 us|756 us|1.16x|1.18x|1.20x|same|
|non-convex polygon, 10 deg, nest|1.4 ms|1.38 ms|1.37 ms|1.37 ms|1.02x|1.03x|1.03x|same|
|circle, radius 10 deg, nest, inclusive|1.74 ms|1.56 ms|1.55 ms|1.55 ms|1.11x|1.12x|1.12x|same|
|ellipse, 5 x 3 deg, nest, inclusive|1.78 ms|1.63 ms|1.65 ms|1.64 ms|1.09x|1.08x|1.09x|differs|
|box, 10 x 10 deg, nest, inclusive|1.83 ms|1.21 ms|1.16 ms|1.17 ms|1.52x|1.58x|1.57x|same|
|convex polygon, 10 deg, nest, inclusive|1.33 ms|1.12 ms|1.1 ms|1.09 ms|1.19x|1.21x|1.23x|same|
|non-convex polygon, 10 deg, nest, inclusive|2.27 ms|2.25 ms|2.23 ms|2.21 ms|1.01x|1.02x|1.03x|same|
|circle, radius 10 deg, ring|416 us|413 us|412 us|410 us|1.01x|1.01x|1.02x|same|
|ellipse, 5 x 3 deg, ring|3.65 ms|3.62 ms|3.65 ms|3.61 ms|1.01x|1.00x|1.01x|differs|
|box, 10 x 10 deg, ring|6.79 ms|6.21 ms|6.19 ms|6.13 ms|1.09x|1.10x|1.11x|same|
|convex polygon, 10 deg, ring|307 us|251 us|251 us|255 us|1.22x|1.22x|1.20x|same|
|non-convex polygon, 10 deg, ring|5.02 ms|5.01 ms|4.99 ms|4.96 ms|1.00x|1.00x|1.01x|same|
|circle, radius 10 deg, ring, inclusive|835 us|830 us|814 us|814 us|1.01x|1.03x|1.03x|same|
|ellipse, 5 x 3 deg, ring, inclusive|4.32 ms|4.22 ms|4.25 ms|4.21 ms|1.02x|1.02x|1.03x|differs|
|box, 10 x 10 deg, ring, inclusive|7.39 ms|6.59 ms|6.57 ms|6.55 ms|1.12x|1.12x|1.13x|same|
|convex polygon, 10 deg, ring, inclusive|1.99 ms|1.98 ms|1.94 ms|1.94 ms|1.01x|1.03x|1.03x|same|
|non-convex polygon, 10 deg, ring, inclusive|5.92 ms|5.87 ms|5.86 ms|5.81 ms|1.01x|1.01x|1.02x|same|

### Polygons with many vertices, radius 5 deg, nest

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|convex, 64 vertices, nside 4096|2.26 ms|851 us|849 us|837 us|2.66x|2.66x|2.70x|same|
|convex, 512 vertices, nside 4096|11.4 ms|1.68 ms|1.65 ms|1.64 ms|6.77x|6.88x|6.92x|same|
|non-convex, 40 vertices, nside 4096|2.47 ms|2.44 ms|2.45 ms|2.41 ms|1.01x|1.01x|1.03x|same|
|non-convex, 2,000 vertices, nside 1024|4.27 ms|2.07 ms|2.03 ms|2.07 ms|2.07x|2.10x|2.06x|same|
|non-convex, 10,000 vertices, nside 1024|73.7 ms|7.5 ms|7.58 ms|7.66 ms|9.82x|9.73x|9.62x|same|

### Small queries, about 2 pixels across, nside 128 (per query)

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|circle, nest|5.09 us|3.56 us|3.65 us|3.57 us|1.43x|1.39x|1.43x|same|
|ellipse, nest|9.22 us|6.21 us|6.25 us|6.27 us|1.48x|1.47x|1.47x|same|
|box, nest|13 us|5.2 us|5.11 us|5.18 us|2.50x|2.55x|2.51x|same|
|convex polygon, nest|17.8 us|5.35 us|5.44 us|5.41 us|3.34x|3.28x|3.30x|same|
|non-convex polygon, nest|14.1 us|7.97 us|7.83 us|7.81 us|1.77x|1.80x|1.81x|same|
|circle, nest, inclusive|7.36 us|5.45 us|5.55 us|5.5 us|1.35x|1.33x|1.34x|same|
|ellipse, nest, inclusive|13.9 us|10.4 us|10.5 us|10.5 us|1.33x|1.33x|1.32x|same|
|box, nest, inclusive|17.7 us|9.81 us|9.78 us|9.67 us|1.80x|1.81x|1.83x|same|
|convex polygon, nest, inclusive|15.7 us|8.61 us|8.54 us|8.47 us|1.83x|1.84x|1.86x|same|
|non-convex polygon, nest, inclusive|18.5 us|12.7 us|12.5 us|12.5 us|1.46x|1.48x|1.49x|same|
|circle, ring|721 ns|750 ns|772 ns|766 ns|0.96x|0.93x|0.94x|same|
|ellipse, ring|9.73 us|6.59 us|6.67 us|6.67 us|1.48x|1.46x|1.46x|same|
|box, ring|13.5 us|5.59 us|5.49 us|5.51 us|2.42x|2.46x|2.45x|same|
|convex polygon, ring|25.6 us|2.64 us|2.7 us|2.7 us|9.71x|9.48x|9.49x|same|
|non-convex polygon, ring|15 us|8.78 us|8.62 us|8.66 us|1.70x|1.74x|1.73x|same|
|circle, ring, inclusive|5.54 us|2.78 us|2.78 us|2.77 us|1.99x|2.00x|2.00x|same|
|ellipse, ring, inclusive|14.5 us|11 us|11 us|11 us|1.33x|1.32x|1.32x|same|
|box, ring, inclusive|18.3 us|10.2 us|10.3 us|10.2 us|1.79x|1.78x|1.80x|same|
|convex polygon, ring, inclusive|10.9 us|11.3 us|11.1 us|11.2 us|0.97x|0.98x|0.98x|same|
|non-convex polygon, ring, inclusive|19.6 us|13.6 us|13.4 us|13.4 us|1.44x|1.45x|1.46x|same|

### Small queries, about 2 pixels across, nside 4096 (per query)

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|circle, nest|6.95 us|3.53 us|3.53 us|3.48 us|1.97x|1.97x|2.00x|same|
|ellipse, nest|12.9 us|5.01 us|5.06 us|4.99 us|2.57x|2.54x|2.58x|same|
|box, nest|18.9 us|5 us|4.93 us|4.96 us|3.77x|3.83x|3.81x|same|
|convex polygon, nest|25.4 us|5.18 us|5.25 us|5.19 us|4.90x|4.83x|4.89x|same|
|non-convex polygon, nest|19.9 us|8.31 us|8.18 us|8.17 us|2.39x|2.43x|2.43x|same|
|circle, nest, inclusive|9.17 us|5.49 us|5.46 us|5.36 us|1.67x|1.68x|1.71x|same|
|ellipse, nest, inclusive|17.5 us|8.21 us|8.21 us|8.14 us|2.14x|2.14x|2.16x|same|
|box, nest, inclusive|23.4 us|9.52 us|9.56 us|9.51 us|2.46x|2.45x|2.46x|same|
|convex polygon, nest, inclusive|19 us|8.46 us|8.42 us|8.3 us|2.24x|2.25x|2.28x|same|
|non-convex polygon, nest, inclusive|24.3 us|13.1 us|13 us|12.9 us|1.86x|1.87x|1.88x|same|
|circle, ring|714 ns|734 ns|749 ns|749 ns|0.97x|0.95x|0.95x|same|
|ellipse, ring|13.5 us|5.4 us|5.46 us|5.34 us|2.49x|2.46x|2.52x|same|
|box, ring|19.4 us|5.35 us|5.35 us|5.33 us|3.62x|3.62x|3.64x|same|
|convex polygon, ring|733 us|2.63 us|2.69 us|2.69 us|278.34x|271.92x|271.91x|same|
|non-convex polygon, ring|20.7 us|9.08 us|9.01 us|8.95 us|2.28x|2.30x|2.31x|same|
|circle, ring, inclusive|48.1 us|2.72 us|2.7 us|2.7 us|17.65x|17.80x|17.81x|same|
|ellipse, ring, inclusive|18.2 us|8.76 us|8.72 us|8.82 us|2.08x|2.09x|2.07x|same|
|box, ring, inclusive|24 us|10 us|10.1 us|10 us|2.40x|2.38x|2.40x|same|
|convex polygon, ring, inclusive|29.2 us|29.6 us|28.6 us|28.6 us|0.99x|1.02x|1.02x|same|
|non-convex polygon, ring, inclusive|25.3 us|13.9 us|13.9 us|13.8 us|1.82x|1.82x|1.84x|same|

### Small queries, about 2 pixels across, nside 131072 (per query)

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|circle, nest|8.83 us|3.58 us|3.57 us|3.53 us|2.46x|2.47x|2.50x|same|
|ellipse, nest|16.5 us|5.1 us|5.09 us|5.04 us|3.23x|3.25x|3.28x|same|
|box, nest|24.7 us|5.11 us|4.98 us|5.04 us|4.83x|4.96x|4.91x|same|
|convex polygon, nest|32.8 us|5.58 us|5.61 us|5.57 us|5.87x|5.84x|5.88x|same|
|non-convex polygon, nest|25.6 us|8.64 us|8.58 us|8.48 us|2.97x|2.99x|3.02x|same|
|circle, nest, inclusive|11.1 us|5.65 us|5.5 us|5.38 us|1.96x|2.01x|2.05x|same|
|ellipse, nest, inclusive|21.2 us|8.33 us|8.27 us|8.18 us|2.55x|2.56x|2.59x|same|
|box, nest, inclusive|29.2 us|9.6 us|9.64 us|9.63 us|3.04x|3.03x|3.04x|same|
|convex polygon, nest, inclusive|22 us|8.83 us|8.85 us|8.76 us|2.49x|2.49x|2.51x|same|
|non-convex polygon, nest, inclusive|30 us|13.4 us|13.3 us|13.1 us|2.24x|2.26x|2.28x|same|
|circle, ring|714 ns|764 ns|780 ns|776 ns|0.93x|0.92x|0.92x|same|
|ellipse, ring|17 us|5.46 us|5.51 us|5.41 us|3.11x|3.08x|3.14x|same|
|box, ring|25.1 us|5.45 us|5.41 us|5.41 us|4.61x|4.65x|4.65x|same|
|convex polygon, ring|23.8 ms|2.63 us|2.66 us|2.69 us|9065.99x|8957.39x|8863.81x|same|
|non-convex polygon, ring|26.4 us|9.39 us|9.33 us|9.24 us|2.81x|2.82x|2.85x|same|
|circle, ring, inclusive|4.72 ms|2.74 us|2.71 us|2.72 us|1720.43x|1737.66x|1735.77x|same|
|ellipse, ring, inclusive|21.8 us|8.87 us|8.87 us|8.68 us|2.46x|2.46x|2.51x|same|
|box, ring, inclusive|29.8 us|10.1 us|10.2 us|9.99 us|2.95x|2.93x|2.98x|same|
|convex polygon, ring, inclusive|133 us|134 us|127 us|128 us|1.00x|1.05x|1.05x|same|
|non-convex polygon, ring, inclusive|30.9 us|14.3 us|14.2 us|14.1 us|2.17x|2.18x|2.20x|same|

### Threads: 1

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|40.5 ms|31.5 ms|8.53 ms|2.91 ms|1.28x|4.74x|13.91x|same|
|pixel_to_angle, nest, 1,000,000 elements|29.5 ms|25 ms|5.07 ms|2.18 ms|1.18x|5.82x|13.52x|differs|
|vector_to_pixel, nest, 1,000,000 elements|51.4 ms|45.4 ms|8.19 ms|3.32 ms|1.13x|6.28x|15.47x|same|
|pixel_to_vector, nest, 1,000,000 elements|41.6 ms|36.2 ms|5.06 ms|2.11 ms|1.15x|8.22x|19.70x|differs|
|32 queries: circle, radius 10 deg, nest|70.1 ms|65.8 ms|64.5 ms|64.7 ms|1.07x|1.09x|1.08x|same|
|32 queries: box, 20 x 20 deg, ring|869 ms|846 ms|824 ms|824 ms|1.03x|1.05x|1.05x|same|

### Threads: 8

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|5.17 ms|4.07 ms|1.17 ms|488 us|1.27x|4.41x|10.59x|same|
|pixel_to_angle, nest, 1,000,000 elements|3.82 ms|3.26 ms|759 us|388 us|1.17x|5.03x|9.83x|differs|
|vector_to_pixel, nest, 1,000,000 elements|6.57 ms|5.85 ms|1.14 ms|542 us|1.12x|5.78x|12.14x|same|
|pixel_to_vector, nest, 1,000,000 elements|5.2 ms|4.69 ms|759 us|388 us|1.11x|6.85x|13.40x|differs|
|32 queries: circle, radius 10 deg, nest|40.4 ms|33.2 ms|33.1 ms|32.8 ms|1.22x|1.22x|1.23x|same|
|32 queries: box, 20 x 20 deg, ring|519 ms|166 ms|161 ms|162 ms|3.13x|3.21x|3.21x|same|

### Threads: 32

| |main|optimization|avx2|avx512|optimization speedup|avx2 speedup|avx512 speedup|Output|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|angle_to_pixel, nest, 1,000,000 elements|1.94 ms|1.62 ms|809 us|614 us|1.20x|2.40x|3.16x|same|
|pixel_to_angle, nest, 1,000,000 elements|1.58 ms|1.45 ms|690 us|603 us|1.09x|2.30x|2.63x|differs|
|vector_to_pixel, nest, 1,000,000 elements|2.28 ms|2.42 ms|823 us|635 us|0.94x|2.76x|3.58x|same|
|pixel_to_vector, nest, 1,000,000 elements|1.93 ms|1.76 ms|670 us|600 us|1.09x|2.88x|3.22x|differs|
|32 queries: circle, radius 10 deg, nest|43.8 ms|31.3 ms|32 ms|32.5 ms|1.40x|1.37x|1.35x|same|
|32 queries: box, 20 x 20 deg, ring|526 ms|79.7 ms|84 ms|80.4 ms|6.59x|6.26x|6.54x|same|
