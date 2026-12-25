"""Tests of small queries with nest ordering.

These searches start from the pixel at the center of the shape and its neighbors, and so
are checked against all of the pixels, in particular where pixels have missing neighbors.
"""
import numpy as np
import pytest

import hpgeom


NSIDE = 64
PIXRAD = hpgeom.max_pixel_radius(NSIDE, degrees=False)


def _positions():
    """Get positions at the poles, the corners of the base pixels, and at random."""
    positions = [(0.0, 0.0), (np.pi, 0.0), (0.3*PIXRAD, 1.0), (np.pi - 0.3*PIXRAD, 4.0)]
    corner = np.arccos(2./3.)
    for i in range(4):
        for delta in [-0.1*PIXRAD, 0.0, 0.1*PIXRAD]:
            positions.append((corner + delta, i*np.pi/2.))
            positions.append((np.pi - corner + delta, i*np.pi/2.))
            positions.append((np.pi/2. + delta, (i + 0.5)*np.pi/2.))
    rng = np.random.RandomState(1234)
    theta = np.arccos(rng.uniform(-1.0, 1.0, size=20))
    phi = rng.uniform(0.0, 2.*np.pi, size=20)
    positions.extend(zip(theta, phi))
    return positions


def _angle_to_vector(theta, phi):
    return hpgeom.angle_to_vector(theta, phi, lonlat=False)


def _distance(vec1, vec2):
    return 2.*np.arcsin(np.clip(0.5*np.sqrt(np.sum((vec1 - vec2)**2., axis=-1)), 0.0, 1.0))


def _tangent(theta, phi):
    """Get the directions of increasing theta and phi."""
    e_theta = np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), -np.sin(theta)])
    e_phi = np.array([-np.sin(phi), np.cos(phi), 0.0])
    return e_theta, e_phi


def _check(query, inside, edge, vec_inside):
    """Check a query, ignoring any pixels that are too close to the boundary."""
    for nest in [True, False]:
        pixels = query(nest=nest, inclusive=False)
        if not nest:
            pixels = hpgeom.ring_to_nest(NSIDE, pixels)
        found = np.zeros(len(inside), dtype=bool)
        found[pixels] = True
        np.testing.assert_array_equal(found[~edge], inside[~edge])

        pixels_overlap = hpgeom.vector_to_pixel(NSIDE, *vec_inside.T, nest=nest)
        for fact in [1, 4]:
            pixels_inclusive = query(nest=nest, inclusive=True, fact=fact)
            assert np.all(np.isin(pixels_overlap, pixels_inclusive))


@pytest.fixture(scope="module")
def pixel_vec():
    return np.array(hpgeom.pixel_to_vector(NSIDE, np.arange(12*NSIDE*NSIDE))).T


@pytest.mark.filterwarnings("ignore::ResourceWarning")
@pytest.mark.parametrize("size", [0.1, 0.45, 0.8, 1.5, 3.5, 10.0])
def test_small_circle_ellipse(size, pixel_vec):
    """Test small circles and ellipses."""
    radius = size*PIXRAD
    angles = np.linspace(0.0, 2.*np.pi, 100)
    for theta, phi in _positions():
        cen = _angle_to_vector(theta, phi)
        e_theta, e_phi = _tangent(theta, phi)

        dist = _distance(pixel_vec, cen)
        t = 0.9999*np.tan(radius)
        _check(
            lambda **kwargs: hpgeom.query_circle(NSIDE, theta, phi, radius, lonlat=False, **kwargs),
            dist < radius,
            np.abs(dist - radius) < 1e-10,
            cen + t*np.cos(angles)[:, None]*e_theta + t*np.sin(angles)[:, None]*e_phi,
        )

        # The foci are along the direction of alpha, East of North.
        semi_minor, alpha = 0.4*radius, 0.7
        axis = -np.cos(alpha)*e_theta + np.sin(alpha)*e_phi
        gamma = np.arccos(np.cos(radius)/np.cos(semi_minor))
        dist = (_distance(pixel_vec, np.cos(gamma)*cen + np.sin(gamma)*axis)
                + _distance(pixel_vec, np.cos(gamma)*cen - np.sin(gamma)*axis))
        t = np.linspace(-0.9999, 0.9999, 50)[:, None]*radius
        _check(
            lambda **kwargs: hpgeom.query_ellipse(
                NSIDE, theta, phi, radius, semi_minor, alpha, lonlat=False, **kwargs
            ),
            dist < 2.*radius,
            np.abs(dist - 2.*radius) < 1e-10,
            np.cos(t)*cen + np.sin(t)*axis,
        )


@pytest.mark.filterwarnings("ignore::ResourceWarning")
@pytest.mark.parametrize("size", [0.1, 0.45, 0.8, 1.5, 3.5, 10.0])
def test_small_box(size, pixel_vec):
    """Test small boxes."""
    pixel_theta, pixel_phi = hpgeom.vector_to_angle(pixel_vec, lonlat=False)
    width = size*PIXRAD
    for theta, phi in _positions():
        theta0, theta1 = max(theta - 0.6*width, 0.0), min(theta + 0.4*width, np.pi)
        half_width = min(0.5*width/max(np.sin(theta), 0.1*PIXRAD), 0.45*np.pi)
        phi0, phi1 = (phi - half_width) % (2.*np.pi), (phi + half_width) % (2.*np.pi)

        delta_phi = np.abs((pixel_phi - phi + np.pi) % (2.*np.pi) - np.pi)
        inside = (pixel_theta > theta0) & (pixel_theta < theta1) & (delta_phi < half_width)
        edge = ((np.abs(pixel_theta - theta0) < 1e-10) | (np.abs(pixel_theta - theta1) < 1e-10)
                | (np.abs(delta_phi - half_width) < 1e-10))
        thetas, phis = np.meshgrid(
            np.linspace(theta0 + 1e-8, theta1 - 1e-8, 10),
            phi + 0.9999*np.linspace(-half_width, half_width, 10),
        )
        _check(
            lambda **kwargs: hpgeom.query_box(
                NSIDE, theta0, theta1, phi0, phi1, lonlat=False, **kwargs
            ),
            inside,
            edge,
            _angle_to_vector(thetas.ravel(), phis.ravel() % (2.*np.pi)),
        )


@pytest.mark.parametrize("frame", ["galactic", "ecliptic"])
@pytest.mark.parametrize("size", [0.5, 2.0, 10.0])
def test_small_box_frames(frame, size):
    """Test small boxes in rotated frames, as the intersection of two large boxes."""
    width = np.rad2deg(size*PIXRAD)
    for theta, phi in _positions():
        lon, lat = np.rad2deg(phi), np.clip(90.0 - np.rad2deg(theta), -70.0, 70.0)
        kwargs = {"query_frame": frame, "pixel_frame": "equatorial"}
        zone = hpgeom.query_box(NSIDE, 0.0, 360.0, lat - width, lat + width, **kwargs)
        lune = hpgeom.query_box(NSIDE, lon - width, lon + width, -89.0, 89.0, **kwargs)
        box = hpgeom.query_box(
            NSIDE, lon - width, lon + width, lat - width, lat + width, **kwargs
        )
        np.testing.assert_array_equal(box, np.intersect1d(zone, lune))


@pytest.mark.filterwarnings("ignore::ResourceWarning")
@pytest.mark.parametrize("size", [0.1, 0.45, 0.8, 1.5, 3.5, 10.0])
@pytest.mark.parametrize("convex", [True, False])
def test_small_polygon(size, convex, pixel_vec):
    """Test small convex and non-convex polygons."""
    radius = np.tan(size*PIXRAD)
    angles = np.array([0.3, 2.0, 3.6, 5.0])
    radii = np.array([1.0, 1.0, 1.0, 1.0] if convex else [1.0, 0.9, 0.3, -0.1])
    for theta, phi in _positions():
        cen = _angle_to_vector(theta, phi)
        e_theta, e_phi = _tangent(theta, phi)
        vertices = (cen + radius*(radii*np.cos(angles))[:, None]*e_theta
                    + radius*(radii*np.sin(angles))[:, None]*e_phi)
        vertices /= np.linalg.norm(vertices, axis=1)[:, None]

        # Split the polygon into two triangles; where these overlap is outside of the
        # (non-convex) polygon.
        inside = np.zeros(len(pixel_vec), dtype=bool)
        edge = np.zeros(len(pixel_vec), dtype=bool)
        for index in [[0, 1, 2], [0, 2, 3]]:
            triangle = vertices[index]
            normals = np.cross(triangle, np.roll(triangle, -1, axis=0))
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            normals *= np.sign(np.sum(normals[0]*triangle[2]))
            dist = pixel_vec @ normals.T
            inside ^= np.all(dist > 0.0, axis=1)
            edge |= np.any(np.abs(dist) < 1e-10, axis=1)

        # Check for overlap all along the edges.
        t = np.linspace(0.001, 0.999, 30)[:, None, None]
        vec_inside = (t*vertices + (1.0 - t)*np.roll(vertices, -1, axis=0)).reshape(-1, 3)

        theta_v, phi_v = hpgeom.vector_to_angle(vertices, lonlat=False)
        _check(
            lambda **kwargs: hpgeom.query_polygon(NSIDE, theta_v, phi_v, lonlat=False, **kwargs),
            inside,
            edge,
            vec_inside,
        )
