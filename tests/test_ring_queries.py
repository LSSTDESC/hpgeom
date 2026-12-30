"""Test the conversion of nest queries to ring ordering.

Boxes, ellipses, and non-convex polygons are found as ranges of nest pixels, and converted to
runs of consecutive ring pixels. Compare them to converting each pixel with nest_to_ring().
"""
import numpy as np
import pytest

import hpgeom


def _check(query, nside, *args, **kwargs):
    pixels_nest = query(nside, *args, nest=True, **kwargs)
    pixels_ring = query(nside, *args, nest=False, **kwargs)

    assert pixels_ring.dtype == np.int64
    if pixels_nest.size == 0:
        assert pixels_ring.size == 0
        return 0
    np.testing.assert_array_equal(
        pixels_ring, np.sort(hpgeom.nest_to_ring(nside, pixels_nest))
    )
    return pixels_ring.size


@pytest.mark.parametrize("nside", [1, 2, 4, 8, 64, 256])
def test_ring_query_full_sky(nside):
    """Every base pixel is one block, including those which cross longitude 0."""
    pixels = hpgeom.query_box(nside, 0.0, 360.0, -90.0, 90.0, nest=False)
    np.testing.assert_array_equal(pixels, np.arange(hpgeom.nside_to_npixel(nside)))


@pytest.mark.parametrize("inclusive", [False, True])
@pytest.mark.parametrize("nside", [1, 2, 16, 128, 1024])
@pytest.mark.parametrize("lon", [0.0, 45.0, 90.0, 200.0, 359.5])
@pytest.mark.parametrize("lat", [-90.0, -41.8103, 0.0, 41.8103, 75.0, 90.0])
def test_ring_query_box_ellipse(nside, lon, lat, inclusive):
    """Boxes and ellipses at longitude 0, the edges of the polar caps, and the poles."""
    n_pixel = 0
    for width in (0.2, 3.0, 25.0):
        lat0, lat1 = max(lat - width/2, -90.0), min(lat + width/2, 90.0)
        n_pixel += _check(
            hpgeom.query_box, nside, lon - width/2, lon + width/2, lat0, lat1,
            inclusive=inclusive,
        )
        n_pixel += _check(
            hpgeom.query_ellipse, nside, lon, lat, width/2, width/5, 30.0, inclusive=inclusive,
        )
    if inclusive or nside >= 16:
        assert n_pixel > 0


@pytest.mark.parametrize("lon", [0.0, 100.0])
@pytest.mark.parametrize("lat", [-60.0, 0.0, 40.0])
@pytest.mark.parametrize("inclusive", [False, True])
def test_ring_query_nonconvex_polygon(lon, lat, inclusive):
    t = np.linspace(0.0, 2*np.pi, 10, endpoint=False)
    r = np.where(np.arange(10) % 2, 3.0, 8.0)
    lon_vertices, lat_vertices = lon + r*np.cos(t), lat + r*np.sin(t)
    for nside in (32, 1024):
        assert _check(
            hpgeom.query_polygon, nside, lon_vertices, lat_vertices, inclusive=inclusive
        ) > 0


def test_ring_query_sizes():
    """Go through the sizes where the sort and the memory allocation change."""
    sizes = [
        _check(hpgeom.query_box, 1024, 20.0, 20.0 + width, 10.0, 10.0 + width)
        for width in np.linspace(0.05, 2.5, 400)
    ]
    assert min(sizes) < 10
    assert max(sizes) > 1000


@pytest.mark.parametrize("order", [20, 25, 27, 29])
def test_ring_query_high_resolution(order):
    """Pixel numbers which need several passes of the sort."""
    nside = 2**order
    width = 300*58.6/nside
    for lon, lat in ((0.0, 0.0), (0.0, 30.0), (123.0, -70.0), (45.0, 41.8103)):
        n_pixel = _check(
            hpgeom.query_box, nside, lon - width/2, lon + width/2, lat - width/2, lat + width/2
        )
        assert n_pixel > 10000


def test_ring_query_frames():
    for query, args in (
        (hpgeom.query_box, (355.0, 370.0, -8.0, 6.0)),
        (hpgeom.query_ellipse, (0.0, 2.0, 9.0, 4.0, 60.0)),
    ):
        assert _check(
            query, 512, *args, query_frame="galactic", pixel_frame="equatorial"
        ) > 0
