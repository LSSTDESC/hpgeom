"""Tests for the nest search that is shared by circles, ellipses, boxes and convex polygons."""
import warnings

import numpy as np
import pytest

import hpgeom


def _vec(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)


def _angle(vec1, vec2):
    return 2.*np.arcsin(np.clip(np.linalg.norm(vec1 - vec2, axis=-1)/2., 0., 1.))


def _polygon(lon, lat, radius, nvert):
    """Get the vertices of a regular polygon."""
    angles = np.linspace(0., 2.*np.pi, nvert, endpoint=False) + 0.3
    theta, phi = np.radians(90. - lat), np.radians(lon)
    cen = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    south = np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), -np.sin(theta)])
    east = np.array([-np.sin(phi), np.cos(phi), 0.])
    radius = np.radians(radius)
    return np.cos(radius)*cen + np.sin(radius)*(
        np.outer(np.cos(angles), south) + np.outer(np.sin(angles), east)
    )


def _edge_distance(vertices, lon, lat):
    """Get the distance inside the nearest edge of a convex polygon."""
    normals = np.cross(vertices, np.roll(vertices, -1, axis=0))
    normals /= np.linalg.norm(normals, axis=1)[:, np.newaxis]
    normals *= np.sign(np.sum(normals @ vertices.mean(axis=0)))
    return np.min(_vec(lon, lat) @ normals.T, axis=1)


def _check(pixels, candidates, depth, tol=1e-13):
    """Check the pixels; only the ones within tol of the edge may be either in or out."""
    assert np.all(np.diff(pixels) > 0)
    assert np.all(np.isin(candidates[depth > tol], pixels))
    assert not np.any(np.isin(candidates[depth < -tol], pixels))
    assert np.all(np.isin(pixels, candidates))


@pytest.mark.parametrize("nside", [2**3, 2**10, 2**20, 2**26, 2**29])
def test_box_edges(nside):
    """Test that pixels with centers at the edges of a box are in the box."""
    rng = np.random.RandomState(nside % 1000)
    pixels = rng.randint(0, hpgeom.nside_to_npixel(nside), size=300)
    lon, lat = hpgeom.pixel_to_angle(nside, pixels)
    size = 2.5*hpgeom.nside_to_resolution(nside)
    use = np.abs(lat) < 80.
    for pixel, _lon, _lat in zip(pixels[use], lon[use], lat[use]):
        width = size/np.cos(np.radians(_lat))
        lat0, lat1 = max(_lat - size, -90.), min(_lat + size, 90.)
        for box in (
            (_lon, _lon + width, lat0, lat1),
            (_lon - width, _lon, lat0, lat1),
            (_lon - width, _lon + width, _lat, lat1),
            (_lon - width, _lon + width, lat0, _lat),
        ):
            for inclusive in (False, True):
                if inclusive and nside > 2**27:
                    continue
                assert pixel in hpgeom.query_box(nside, *box, inclusive=inclusive), box


def test_box_edges_round():
    """Test that boxes with edges at round longitudes have all the pixels at the edges."""
    nside = 1024
    ring = 945
    first = 2*ring*(ring - 1)
    index = np.arange(4*ring)
    # The longitudes are (index + 0.5)/ring*90.
    exact = (2*index + 1)*90 % (2*ring) == 0
    lon = ((2*index + 1)*90 // (2*ring))[exact].astype(np.float64)
    pixels = hpgeom.ring_to_nest(nside, first + index[exact])
    lat = hpgeom.pixel_to_angle(nside, pixels)[1]
    assert lon.size > 0
    for _lon, _lat, pixel in zip(lon, lat, pixels):
        assert pixel in hpgeom.query_box(nside, _lon, _lon + 1., _lat - 1., _lat + 1.)
        assert pixel in hpgeom.query_box(nside, _lon - 1., _lon, _lat - 1., _lat + 1.)


@pytest.mark.parametrize("nest", [True, False])
@pytest.mark.parametrize("pole", [-1., 1.])
def test_circle_near_pole(nest, pole):
    """Test circles that are centered very close to a pole with an edge along a ring."""
    rng = np.random.RandomState(12345)
    for _ in range(200):
        nside = 2**rng.randint(2, 8)
        ring = rng.randint(nside//2, 3*nside)
        if ring < nside:
            z = 1. - ring**2/(3.*nside**2)
        else:
            z = (2*nside - ring)*2./(3.*nside)
        radius = np.degrees(np.arccos(z))
        lon = rng.uniform(0., 360.)
        lat = pole*(90. - np.degrees(10**rng.uniform(-9.5, -6.)))
        offset = np.radians(90. - np.abs(lat))

        pixels = hpgeom.query_circle(nside, lon, lat, radius, nest=nest)
        all_pixels = np.arange(hpgeom.nside_to_npixel(nside))
        pixel_lon, pixel_lat = hpgeom.pixel_to_angle(nside, all_pixels, nest=nest)
        # The offset is so small that the first order is enough.
        depth = (np.radians(radius) - np.radians(90. - pole*pixel_lat)
                 + offset*np.cos(np.radians(pixel_lon - lon)))
        _check(pixels, all_pixels, depth, tol=2e-15)


@pytest.mark.parametrize("nvert", [3, 39, 40, 41, 64])
@pytest.mark.parametrize("size", [2., 100.])
def test_polygon_num_vertices(nvert, size):
    """Test polygons on both sides of the limit for the shared search."""
    nside = 4096
    rng = np.random.RandomState(nvert)
    radius = size*hpgeom.nside_to_resolution(nside)
    for _ in range(10):
        lon, lat = rng.uniform(0., 360.), rng.uniform(-85., 85.)
        vertices = _polygon(lon, lat, radius, nvert)
        candidates = hpgeom.query_circle(nside, lon, lat, 1.1*radius)
        depth = _edge_distance(vertices, *hpgeom.pixel_to_angle(nside, candidates))
        pixels = hpgeom.query_polygon_vec(nside, vertices)
        _check(pixels, candidates, depth)

        inclusive = hpgeom.query_polygon_vec(nside, vertices, inclusive=True)
        boundary = hpgeom.boundaries(nside, candidates, step=4)
        overlap = np.max(
            [_edge_distance(vertices, boundary[0][:, i], boundary[1][:, i]) for i in range(16)],
            axis=0,
        )
        assert np.all(np.isin(pixels, inclusive))
        assert np.all(np.isin(candidates[overlap > 1e-13], inclusive))


def test_large_box():
    """Test a box with so many pixels at the edge that the search is split."""
    nside = 2**16
    lat = (10., 10.01)
    lon = np.linspace(100., 160., 61)
    pixels = hpgeom.query_box(nside, lon[0], lon[-1], *lat)
    parts = [hpgeom.query_box(nside, lon0, lon1, *lat) for lon0, lon1 in zip(lon[:-1], lon[1:])]
    np.testing.assert_array_equal(pixels, np.unique(np.concatenate(parts)))

    pixels = hpgeom.query_box(nside, lon[0], lon[-1], *lat, inclusive=True)
    parts = [hpgeom.query_box(nside, lon0, lon1, *lat, inclusive=True)
             for lon0, lon1 in zip(lon[:-1], lon[1:])]
    assert np.all(np.diff(pixels) > 0)
    # Each part may have a few more pixels that only touch it.
    parts = np.unique(np.concatenate(parts))
    assert np.all(np.isin(pixels, parts))
    assert parts.size - pixels.size < 0.001*pixels.size


def test_large_ellipse():
    """Test an ellipse with so many pixels at the edge that the search is split."""
    nside = 2**16
    lon, lat, semi_major, semi_minor = 200., 0., 25., 0.005
    pixels = hpgeom.query_ellipse(nside, lon, lat, semi_major, semi_minor, 90.)
    candidates = hpgeom.query_box(nside, lon - 25.1, lon + 25.1, lat - 0.006, lat + 0.006)
    major, minor = np.radians(semi_major), np.radians(semi_minor)
    focus = np.degrees(np.arccos(np.cos(major)/np.cos(minor)))
    vec = _vec(*hpgeom.pixel_to_angle(nside, candidates))
    dist = _angle(vec, _vec(lon - focus, lat)) + _angle(vec, _vec(lon + focus, lat))
    _check(pixels, candidates, 2.*major - dist, tol=1e-12)


@pytest.mark.parametrize("inclusive", [True, False])
def test_large_polygon(inclusive):
    """Test a polygon with so many pixels at the edge that the search is split."""
    nside = 2**16
    lon = np.array([20., 70., 70., 20.])
    lat = np.array([-0.005, -0.005, 0.005, 0.005])
    vertices = _vec(lon, lat)
    pixels = hpgeom.query_polygon(nside, lon, lat, inclusive=inclusive)
    candidates = hpgeom.query_box(nside, 19.9, 70.1, -0.01, 0.01)
    depth = _edge_distance(vertices, *hpgeom.pixel_to_angle(nside, candidates))
    if inclusive:
        assert np.all(np.diff(pixels) > 0)
        assert np.all(np.isin(candidates[depth > 1e-13], pixels))
        # All of the pixels have to overlap the polygon, with an allowance for fact.
        assert np.all(np.isin(pixels, candidates[depth > -np.radians(0.0015)]))
    else:
        _check(pixels, candidates, depth)


@pytest.mark.parametrize("fact", [1, 2, 8, 16])
def test_large_inclusive(fact):
    """Test that there are no duplicates when the parts of pixels are split."""
    nside = 2**15
    args = (nside, 0., 60., -0.02, 0.01)
    pixels = hpgeom.query_box(*args, inclusive=True, fact=fact)
    assert np.all(np.diff(pixels) > 0)
    assert np.all(np.isin(hpgeom.query_box(*args), pixels))
    ranges = hpgeom.query_box(*args, inclusive=True, fact=fact, return_pixel_ranges=True)
    # Ranges that touch are joined.
    assert np.all(ranges[1:, 0] > ranges[:-1, 1])


@pytest.mark.parametrize("nside,fact", [(1, 2**18), (2, 2**17), (64, 2**12)])
def test_large_fact(nside, fact):
    """Test inclusive queries that check very small parts of the pixels."""
    exact = hpgeom.query_circle(nside, 10., 20., 30.)
    pixels = hpgeom.query_circle(nside, 10., 20., 30., inclusive=True, fact=fact)
    fewer = hpgeom.query_circle(nside, 10., 20., 30., inclusive=True, fact=4)
    assert np.all(np.isin(exact, pixels))
    assert np.all(np.isin(pixels, fewer))


@pytest.mark.parametrize("nside", [2**4, 2**10, 2**17, 2**25])
@pytest.mark.parametrize("nvert", [4, 40, 64])
def test_polygon_ring_inclusive(nside, nvert):
    """Test that inclusive polygons are the same with nest and ring ordering."""
    rng = np.random.RandomState(nvert)
    radius = 5.*hpgeom.nside_to_resolution(nside)
    for lat in (90., -89.999, 0., 41.8, *rng.uniform(-90., 90., size=10)):
        vertices = _polygon(rng.uniform(0., 360.), lat, radius, nvert)
        for fact in (1, 4):
            kwargs = {'inclusive': True, 'fact': fact}
            pixels = hpgeom.query_polygon_vec(nside, vertices, **kwargs)
            with warnings.catch_warnings():
                # There is only a warning for non-convex polygons.
                warnings.simplefilter("error")
                pixels_ring = hpgeom.query_polygon_vec(nside, vertices, nest=False, **kwargs)
            np.testing.assert_array_equal(
                pixels_ring, np.sort(hpgeom.nest_to_ring(nside, pixels)),
            )


@pytest.mark.parametrize("nside,fact", [(1000, 4), (1024, 3)])
def test_polygon_ring_inclusive_other(nside, fact):
    """Test inclusive polygons that can only be done with ring ordering."""
    lon, lat = np.array([10., 12., 12., 10.]), np.array([20., 20., 21., 21.])
    exact = hpgeom.query_polygon(nside, lon, lat, nest=False)
    pixels = hpgeom.query_polygon(nside, lon, lat, nest=False, inclusive=True, fact=fact)
    boundary = hpgeom.boundaries(nside, pixels, step=8, nest=False)
    depth = np.max([_edge_distance(_vec(lon, lat), boundary[0][:, i], boundary[1][:, i])
                    for i in range(32)], axis=0)
    assert np.all(np.isin(exact, pixels))
    assert np.mean(depth > 0.) > 0.95


@pytest.mark.parametrize("nest", [True, False])
@pytest.mark.parametrize("pole", [-1., 1.])
def test_polygon_near_equator(nest, pole):
    """Test polygons with an edge that is tilted very slightly from the equator."""
    rng = np.random.RandomState(54321)
    for _ in range(100):
        nside = 2**rng.randint(3, 9)
        lon, width = rng.uniform(0., 300.), rng.uniform(20., 60.)
        tilt = np.degrees(10**rng.uniform(-10., -7.))
        pixels = hpgeom.query_polygon(
            nside,
            [lon, lon + width, lon + width, lon],
            pole*np.array([-tilt, tilt, 20., 20.]),
            nest=nest,
        )
        equator = np.arange(hpgeom.nside_to_npixel(nside)//2 - 2*nside,
                            hpgeom.nside_to_npixel(nside)//2 + 2*nside)
        x = hpgeom.pixel_to_angle(nside, equator, nest=False)[0] - lon
        use = (x > 1e-6) & (x < width - 1e-6)
        equator, x = equator[use], x[use]
        if nest:
            equator = hpgeom.ring_to_nest(nside, equator)
        # This is the edge of a great circle near the equator.
        edge = np.radians(tilt)*np.sin(np.radians(x - width/2.))/np.sin(np.radians(width/2.))
        inside = np.isin(equator, pixels)
        assert np.all(inside[edge < -2e-15])
        assert not np.any(inside[edge > 2e-15])
