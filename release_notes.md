## hpgeom 1.9

This release covers a complete bug-search and optimization scan with Claude Opus 5.6. It fixes a number of bugs, many of them at very high resolution (order 22 / nside 4194304 and higher). **Some fixes change results or raise new errors**.

### Changes that may affect code using hpgeom.

**Different results**

- **Ellipses have the axes you ask for.** Previously, `query_ellipse` used a flat-sky formula that made large ellipses too wide: a 60° x 30° ellipse had a semi-minor axis of about 35.7°. Small ellipses change very little. Ellipses with a semi-major axis of 90° or more are unchanged.
- **Boxes spanning 360° or more cover all longitudes.** Previously only exactly 0 to 360 did. `(-180, 180)` and `(10, 370)` returned nothing, and `(10, 380)` returned only 10 to 20.
- **Small inclusive queries with nest ordering** may return slightly different borderline pixels (about 0.1% of queries). Every pixel that overlaps the shape is still returned.
- **Some inclusive circles with ring ordering** near the poles return an extra pixel that was wrongly missing.

**New errors**

- **NaN and infinite coordinates** raise `ValueError`. They used to return a valid-looking pixel. If you pass arrays containing NaN and mask them afterwards, mask them first.
- **`vector_to_pixel`** raises `ValueError` for vectors that are zero-length, not finite, or extremely large or small (around 1e±154).
- **Polygons that cross themselves**, such as a pentagram, raise `RuntimeError`. Some of these were accepted inadvertently and gave only part of the shape.
- **Non-convex polygons with ring ordering** raise `RuntimeError` if nside is not a power of 2. They used to return almost no pixels.
- **`nside_to_npixel`, `nside_to_pixel_area` and `nside_to_resolution`** raise `ValueError` for non-integers such as 1.5.
- **`npixel_to_nside`, `upgrade_pixels` and `upgrade_pixel_ranges`** reject some invalid large values that they used to accept.

**Different types**

- `npixel_to_nside` returns an array for a length-1 array, instead of a plain integer.
- `vector_to_angle` returns `float64` for `float32` input.
- `pixel_ranges_union` and `pixel_ranges_intersection` always return `int64`.

### New features

- **Longitudes in radians now wrap.** With `lonlat=False`, `phi` outside 0 to 2π used to raise an error. It is now wrapped, as longitudes in degrees already were. This also makes `healpy_compat` match healpy.
- **More functions accept lists:** `nside_to_npixel`, `npixel_to_nside`, `nside_to_pixel_area`, `nside_to_resolution`, `order_to_nside`, `lonlat_to_thetaphi` and `thetaphi_to_lonlat`.

### Performance

Speedups over 1.8.0, in one thread, on an Apple M2 (macOS) and on AMD EPYC 7713 ("milano") and 9555 ("torino") processors (Linux):

| Operation | Apple M2 | EPYC 7713 | EPYC 9555 |
|---|---|---|---|
| `angle_to_pixel`, `nest_to_ring`, `ring_to_nest` | 1.9–2.1x | 1.2–1.3x | 1.3–1.4x |
| `pixel_to_angle`, `pixel_to_vector`, `neighbors` | 1.3–1.5x | 1.0–1.5x | 1.1–1.4x |
| `vector_to_pixel`, `get_interpolation_weights` | 1.1–1.2x | 0.9–1.1x | 1.0–1.2x |
| `boundaries` | 1.2x | not measured | not measured |
| `reorder` | about 3x | not measured | not measured |
| Large queries, nest ordering | 1.2–1.9x | 0.9–1.6x | 1.1–1.5x |
| Small queries, nest ordering | 1.4–5.9x | 1.3–5.4x | 1.3–5.9x |
| Large boxes, ellipses and non-convex polygons, ring ordering | 4.8–17x | 2.5–6.3x | 2.4–6.2x |
| Convex polygon, 64 vertices | 2.8x | 2.6x | 2.7x |
| Convex polygon, 512 vertices | 8.3x | 7.5x | 6.8x |
| Non-convex polygon, 10,000 vertices | 11x | 10x | 10x |

The array functions were measured with 1 million elements. Large nest queries are circles, ellipses, boxes and convex polygons. Timings vary by up to about 20% on the EPYC 7713, so values close to 1 there mean no clear change.

- Small inclusive circles and small exact convex polygons with ring ordering no longer slow down as nside increases. In tests at nside 4096 they were 12–50x and 160–320x faster, and at nside 2^17 more than 1,000x faster.
- Large inclusive circles with ring ordering no longer have occasional very slow cases.
- Boxes, ellipses and non-convex polygons with ring ordering are now converted from nest ordering a whole row of pixels at a time, so larger shapes gain the most.
- Queries release Python's global lock while building their results, so they run better from several threads. With 32 threads, large boxes with ring ordering ran 13x (EPYC 7713) and 12x (EPYC 9555) faster than in 1.8.0, compared with 9.0x and 7.4x in one thread.
- Some operations are slower. `vector_to_angle` takes about 25% longer, because it is now accurate near the poles. `nside_to_npixel`, `npixel_to_nside` and `order_to_nside` take about 2 µs longer per call. Small exact circles with ring ordering take up to about 10% longer, and so do non-convex polygons with few vertices on the Apple M2.

### Bug fixes

**High resolution**

- Very small circles, ellipses and polygons no longer lose or gain pixels. For circles a few pixels across, errors were rare at nside 2^22, affected about a third of circles at 2^25, and affected all of them at 2^29.
- `ring_to_nest` and `pixel_to_angle` are now correct for the last pixel of rings near the poles at nside 2^26 and above.
- `get_interpolation_weights` no longer gives negative weights near the poles at nside 2^24 and above.
- Convex polygons near the poles with ring ordering no longer get pixels close to an edge wrong at nside 2^20 and above.
- Inclusive non-convex polygons no longer miss pixels at their vertices at nside 2^26 and above.
- `angle_to_pixel` is now correct very close to the poles at nside 2^29.

**Queries**

- Very large circles with nest ordering no longer lose a whole base pixel directly opposite the center.
- Inclusive circles with ring ordering no longer miss a pixel directly opposite the center near a pole. This is the same bug as [healpy issue 968](https://github.com/healpy/healpy/issues/968).
- `query_box` with zero width is now always empty. Boxes such as `(lon, lon - 360)` sometimes returned every longitude because of rounding.
- `query_circle_vec` and `query_polygon_vec` no longer raise a false "out of range" error for some `float32` vectors.
- A very large `fact` now raises an error instead of overflowing.

**Other functions**

- `pixel_ranges_intersection` is now correct when one input contains overlapping ranges.
- `pixel_ranges_union` and `pixel_ranges_intersection` no longer lose precision when signed and unsigned integers are mixed.
- `vector_to_angle` is now accurate very close to the poles.
- `angle_to_pixel` with nest ordering no longer returns a distant or invalid pixel at |z| = 2/3 with the longitude just below 2π.
- `get_interpolation_weights` is now correct at exactly `phi = 2π`.
- `upgrade_pixels` and `upgrade_pixel_ranges` accept the last pixel on the sky, and empty input.
- `nside_to_npixel` and `order_to_nside` no longer overflow for small integer types such as `int32` and `int8`.
- `boundaries` no longer crashes for a very large `step`, and reads `step` correctly on Windows.
- Builds without compiler optimization (`-O0`) can now be imported.

## hpgeom 1.8

* Support for free-threading (Python 3.14 and later).

## hpgeom 1.7

* Add support for non-convex, simple polygons.

## hpgeom 1.6

* Add support for frame rotations (Galactic, Ecliptic)
