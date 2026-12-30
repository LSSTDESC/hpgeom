"""Tests of queries which are as small as the pixels at the highest resolutions.

These are sensitive to the loss of precision of the cosine of small angles.
"""
import warnings

import numpy as np
import pytest

import hpgeom


def _candidates(nside, theta, phi, n_iter):
    """Get all pixels around a position, and their (accurate) local offsets.

    The offsets are along the direction of increasing theta and phi, in units
    of the maximum pixel radius.
    """
    pixels = np.atleast_1d(hpgeom.angle_to_pixel(nside, theta, phi, lonlat=False))
    for _ in range(n_iter):
        pixels = np.unique(np.append(pixels, hpgeom.neighbors(nside, pixels).ravel()))
        pixels = pixels[pixels >= 0]
    vec = np.array(hpgeom.pixel_to_vector(nside, pixels)).T
    return pixels, _offsets(nside, theta, phi, vec)


def _offsets(nside, theta, phi, vec):
    pixrad = hpgeom.max_pixel_radius(nside, degrees=False)
    cen = hpgeom.angle_to_vector(theta, phi, lonlat=False)
    e_theta = np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), -np.sin(theta)])
    e_phi = np.array([-np.sin(phi), np.cos(phi), 0.0])
    return ((vec - cen) @ e_theta)/pixrad, ((vec - cen) @ e_phi)/pixrad


def _check(nside, nest, pixels, inside, outside, pixels_query):
    """Check a query, ignoring any pixels that are too close to the boundary."""
    if not nest:
        pixels_query = hpgeom.ring_to_nest(nside, pixels_query)
    assert np.all(np.isin(pixels[inside], pixels_query))
    assert not np.any(np.isin(pixels[outside], pixels_query))
    assert np.all(np.isin(pixels_query, pixels))


POSITIONS = [("mid", 1.0, 2.0), ("mid", 2.2, 0.0), ("pole", 0.0, 0.0), ("pole", 7.3, 4.0),
             ("southpole", 7.3, 4.0)]


def _get_theta(nside, where, theta):
    if where == "mid":
        return theta
    theta = theta*hpgeom.max_pixel_radius(nside, degrees=False)
    return np.pi - theta if where == "southpole" else theta


@pytest.mark.parametrize("order", [20, 25, 27, 29])
@pytest.mark.parametrize("nest", [True, False])
@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("radius", [0.4, 1.7, 6.1])
def test_small_circle(order, nest, position, radius):
    nside = 2**order
    theta, phi = _get_theta(nside, *position[: 2]), position[2]
    pixrad = hpgeom.max_pixel_radius(nside, degrees=False)

    pixels, (x, y) = _candidates(nside, theta, phi, 14)
    dist = np.hypot(x, y)

    pixels_query = hpgeom.query_circle(nside, theta, phi, radius*pixrad, nest=nest, lonlat=False)
    _check(nside, nest, pixels, dist < radius - 1e-3, dist > radius + 1e-3, pixels_query)

    if nest:
        pixels_query = hpgeom.query_ellipse(
            nside, theta, phi, radius*pixrad, radius*pixrad, 0.0, lonlat=False)
        _check(nside, nest, pixels, dist < radius - 1e-3, dist > radius + 1e-3, pixels_query)

    # All pixels with centers in the circle overlap, as does the pixel at the center.
    pixels_query = hpgeom.query_circle(
        nside, theta, phi, radius*pixrad, nest=nest, lonlat=False, inclusive=True,
        fact=min(4, 2**(29 - order)))
    center = pixels == hpgeom.angle_to_pixel(nside, theta, phi, lonlat=False)
    _check(nside, nest, pixels, (dist < radius - 1e-3) | center, dist > radius + 2.0, pixels_query)


@pytest.mark.parametrize("nside", [2**27 + 1, 2**29 - 1])
@pytest.mark.parametrize("theta", [1.0, 1e-8])
def test_small_circle_ring_not_power_of_2(nside, theta):
    radius = 5.0*hpgeom.max_pixel_radius(nside, degrees=False)
    pixels = hpgeom.query_circle(nside, theta, 2.0, radius, nest=False, lonlat=False)
    # The number of pixels should be consistent with the area.
    expected = np.pi*radius**2/hpgeom.nside_to_pixel_area(nside, degrees=False)
    assert abs(pixels.size - expected) < 0.15*expected
    vec = np.array(hpgeom.pixel_to_vector(nside, pixels, nest=False)).T
    dist = np.linalg.norm(vec - hpgeom.angle_to_vector(theta, 2.0, lonlat=False), axis=1)
    assert dist.max() < 1.001*radius


@pytest.mark.parametrize("order", [20, 25, 27, 29])
@pytest.mark.parametrize("nest", [True, False])
@pytest.mark.parametrize("position", [p for p in POSITIONS if p[1] > 0])
@pytest.mark.parametrize("convex", [True, False])
def test_small_polygon(order, nest, position, convex):
    nside = 2**order
    theta, phi = _get_theta(nside, *position[: 2]), position[2]
    pixrad = hpgeom.max_pixel_radius(nside, degrees=False)

    nvert = 5 if convex else 10
    angle = 0.1 + np.linspace(0.0, 2*np.pi, nvert, endpoint=False)
    radius = np.full(nvert, 6.0)
    if not convex:
        radius[::2] = 3.0
    e_theta = np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), -np.sin(theta)])
    e_phi = np.array([-np.sin(phi), np.cos(phi), 0.0])
    vec = hpgeom.angle_to_vector(theta, phi, lonlat=False)
    vec = vec + pixrad*((radius*np.cos(angle))[:, None]*e_theta + (radius*np.sin(angle))[:, None]*e_phi)
    vx, vy = _offsets(nside, theta, phi, vec)

    pixels, (x, y) = _candidates(nside, theta, phi, 14)
    inside = np.zeros(x.size, dtype=bool)
    dist = np.full(x.size, np.inf)
    for i in range(nvert):
        x0, y0, x1, y1 = vx[i - 1], vy[i - 1], vx[i], vy[i]
        crosses = (y0 > y) != (y1 > y)
        inside ^= crosses & (x < x0 + (y - y0)*(x1 - x0)/(y1 - y0))
        frac = ((x - x0)*(x1 - x0) + (y - y0)*(y1 - y0))/((x1 - x0)**2 + (y1 - y0)**2)
        frac = np.clip(frac, 0.0, 1.0)
        dist = np.minimum(dist, np.hypot(x - x0 - frac*(x1 - x0), y - y0 - frac*(y1 - y0)))

    pixels_query = _query_polygon_vec(nside, vec, nest=nest)
    _check(nside, nest, pixels, inside & (dist > 1e-3), ~inside & (dist > 1e-3), pixels_query)

    pixels_query = _query_polygon_vec(
        nside, vec, nest=nest, inclusive=True, fact=min(4, 2**(29 - order)))
    _check(nside, nest, pixels, inside & (dist > 1e-3), ~inside & (dist > 4.0), pixels_query)


def _query_polygon_vec(nside, vec, **kwargs):
    if kwargs["nest"]:
        return hpgeom.query_polygon_vec(nside, vec, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        return hpgeom.query_polygon_vec(nside, vec, **kwargs)


@pytest.mark.parametrize("nside", [2**12, 3000])
@pytest.mark.parametrize("theta_cen", [0.01, 1.0, np.pi/2., 3.1])
@pytest.mark.parametrize("inclusive", [True, False])
def test_polygon_ring_limits(nside, theta_cen, inclusive):
    """The range of rings searched includes all of the polygon, and any pole within it."""
    for size in [0.002, 0.05]:
        angle = np.linspace(0.0, 2*np.pi, 4, endpoint=False) + 0.3
        cen = hpgeom.angle_to_vector(theta_cen, 1.0, lonlat=False)
        e1 = np.cross(cen, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(cen, e1)
        vec = cen + size*(np.cos(angle)[:, None]*e1 + np.sin(angle)[:, None]*e2)
        vec /= np.linalg.norm(vec, axis=1)[:, None]

        pixels_all = hpgeom.query_circle_vec(nside, cen, 1.1*size, nest=False)
        vec_pix = np.array(hpgeom.pixel_to_vector(nside, pixels_all, nest=False)).T
        sides = np.array([vec_pix @ np.cross(vec[i - 1], vec[i]) for i in range(4)])
        expected = pixels_all[np.all(sides > 0, axis=0) | np.all(sides < 0, axis=0)]

        pixels = hpgeom.query_polygon_vec(nside, vec, nest=False, inclusive=inclusive)
        if inclusive:
            assert np.all(np.isin(expected, pixels))
        else:
            np.testing.assert_array_equal(pixels, expected)


@pytest.mark.parametrize("order", [23, 24, 25])
@pytest.mark.parametrize("south", [False, True])
def test_polygon_ring_near_pole(order, south):
    """Test ring polygons close to the poles, where 1 - z*z loses precision."""
    nside = 2**order
    rng = np.random.RandomState(12345)

    for i in range(1000):
        # Make convex polygons in the plane tangent to the pole.
        radius = rng.uniform(2.0, 40.0)/nside
        offset = radius*rng.uniform(0.0, 3.0)
        angles = np.arange(5)*2.*np.pi/5. + rng.uniform(0.0, 1.0, size=5)
        x = offset + radius*np.cos(angles)
        y = radius*np.sin(angles)
        theta = np.hypot(x, y)
        if south:
            theta = np.pi - theta
        phi = np.arctan2(y, x) % (2.*np.pi)

        pixels_nest = hpgeom.query_polygon(nside, theta, phi, lonlat=False)
        pixels_ring = hpgeom.query_polygon(nside, theta, phi, lonlat=False, nest=False)

        np.testing.assert_array_equal(
            pixels_ring,
            np.sort(hpgeom.nest_to_ring(nside, pixels_nest)),
        )


@pytest.mark.parametrize("order", [24, 26, 29])
@pytest.mark.parametrize("south", [False, True])
def test_interpolation_weights_near_pole(order, south):
    nside = 2**order
    rng = np.random.default_rng(12345)
    theta = rng.uniform(0.0, 200.0, size=10000)*hpgeom.max_pixel_radius(nside, degrees=False)
    if south:
        theta = np.pi - theta
    phi = rng.uniform(0.0, 2*np.pi, size=theta.size)
    _, weights = hpgeom.get_interpolation_weights(nside, theta, phi, lonlat=False)
    assert weights.min() > -1e-6
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


@pytest.mark.parametrize("nest", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_angle_to_pixel_face_corner(nest, sign):
    """Test |z| = 2/3 with phi just below 2*pi, where rounding can go past the last face."""
    phi = np.nextafter(2*np.pi, 0.0)
    for theta in np.arccos(sign*2./3.) + np.arange(-3, 4)*1.2e-16:
        for order in range(30):
            pixel = hpgeom.angle_to_pixel(2**order, theta, phi, nest=nest, lonlat=False)
            vec = np.array(hpgeom.pixel_to_vector(2**order, pixel, nest=nest))
            dist = np.linalg.norm(vec - hpgeom.angle_to_vector(theta, phi, lonlat=False))
            assert dist < 1.01*hpgeom.max_pixel_radius(2**order, degrees=False)
