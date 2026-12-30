"""Test that longitudes in radians are wrapped, as they are in degrees."""
import numpy as np
import pytest

try:
    import healpy as hp
    has_healpy = True
except ImportError:
    has_healpy = False

import hpgeom
import hpgeom.healpy_compat as hpc


TURNS = [-3, -1, 1, 2]


def _angles(n=1000):
    rng = np.random.default_rng(12345)
    return np.arccos(rng.uniform(-1.0, 1.0, n)), rng.uniform(0.01, 2*np.pi - 0.01, n)


@pytest.mark.parametrize("turns", TURNS)
@pytest.mark.parametrize("nest", [False, True])
def test_wrap_arrays(turns, nest):
    theta, phi = _angles()
    phi_off = phi + turns*2*np.pi

    np.testing.assert_array_equal(
        hpgeom.angle_to_pixel(1024, theta, phi_off, nest=nest, lonlat=False),
        hpgeom.angle_to_pixel(1024, theta, phi, nest=nest, lonlat=False),
    )

    pix, wgt = hpgeom.get_interpolation_weights(1024, theta, phi, nest=nest, lonlat=False)
    pix_off, wgt_off = hpgeom.get_interpolation_weights(1024, theta, phi_off, nest=nest, lonlat=False)
    np.testing.assert_array_equal(pix_off, pix)
    np.testing.assert_allclose(wgt_off, wgt, atol=1e-9)

    np.testing.assert_allclose(
        hpgeom.angle_to_vector(theta, phi_off, lonlat=False),
        hpgeom.angle_to_vector(theta, phi, lonlat=False),
        atol=1e-13,
    )


@pytest.mark.parametrize("n_threads", [1, 3])
def test_wrap_threads(n_threads):
    theta = np.full(20_000, 1.0)
    for phi in (-0.1, 2*np.pi + 0.1):
        pixels = hpgeom.angle_to_pixel(
            2048, theta, np.full(20_000, phi), lonlat=False, n_threads=n_threads
        )
        np.testing.assert_array_equal(
            pixels, hpgeom.angle_to_pixel(2048, 1.0, phi % (2*np.pi), lonlat=False)
        )


@pytest.mark.parametrize("turns", TURNS)
@pytest.mark.parametrize("nest", [False, True])
@pytest.mark.parametrize("inclusive", [False, True])
def test_wrap_queries(turns, nest, inclusive):
    off = turns*2*np.pi
    kwargs = {"nest": nest, "inclusive": inclusive, "lonlat": False}

    # These include shapes which cross phi = 0.
    for phi in (0.05, 1.234, 6.2):
        args = (0.1,)
        np.testing.assert_array_equal(
            hpgeom.query_circle(128, 1.0, phi + off, *args, **kwargs),
            hpgeom.query_circle(128, 1.0, phi, *args, **kwargs),
        )
        args = (0.1, 0.05, 0.3)
        np.testing.assert_array_equal(
            hpgeom.query_ellipse(128, 1.0, phi + off, *args, **kwargs),
            hpgeom.query_ellipse(128, 1.0, phi, *args, **kwargs),
        )
        theta = np.array([1.0, 1.1, 1.2])
        phis = phi + np.array([0.0, 0.151, 0.013])
        np.testing.assert_array_equal(
            hpgeom.query_polygon(128, theta, phis + off, **kwargs),
            hpgeom.query_polygon(128, theta, phis % (2*np.pi), **kwargs),
        )
        np.testing.assert_array_equal(
            hpgeom.query_box(128, 1.0, 1.1, phi + off, phi + off + 0.151, **kwargs),
            hpgeom.query_box(128, 1.0, 1.1, phi, (phi + 0.151) % (2*np.pi), **kwargs),
        )


def test_wrap_box_across_zero():
    pixels = hpgeom.query_box(128, 1.0, 1.1, -0.1, 0.2, lonlat=False)
    np.testing.assert_array_equal(
        pixels, hpgeom.query_box(128, 1.0, 1.1, 2*np.pi - 0.1, 0.2, lonlat=False)
    )
    assert pixels.size > 0

    # More than a full circle.
    np.testing.assert_array_equal(
        hpgeom.query_box(128, 1.0, 1.1, 0.1, 3*np.pi, lonlat=False),
        hpgeom.query_box(128, 1.0, 1.1, 0.0, 2*np.pi, lonlat=False),
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_phi_not_finite(bad):
    match = r"longitude \(phi\) = .* is not finite"
    with pytest.raises(ValueError, match=match):
        hpgeom.get_interpolation_weights(64, 1.0, bad, lonlat=False)
    with pytest.raises(ValueError, match=match):
        hpgeom.query_circle(64, 1.0, bad, 0.1, lonlat=False)
    with pytest.raises(ValueError, match=match):
        hpgeom.query_ellipse(64, 1.0, bad, 0.1, 0.05, 0.0, lonlat=False)
    with pytest.raises(ValueError, match=match):
        hpgeom.query_polygon(64, [1.0, 1.1, 1.2], [0.1, bad, 0.1], lonlat=False)
    with pytest.raises(ValueError, match=match):
        hpgeom.query_box(64, 1.0, 1.1, bad, 0.1, lonlat=False)
    with pytest.raises(ValueError, match=match):
        hpgeom.query_box(64, 1.0, 1.1, 0.1, bad, lonlat=False)
    if np.isinf(bad):
        with pytest.raises(ValueError, match=r"Longitude \(phi\) is not finite"):
            hpgeom.angle_to_vector(1.0, bad, lonlat=False)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nest", [False, True])
def test_wrap_healpy_compat(nest):
    theta, _ = _angles()
    phi = np.random.default_rng(54321).uniform(-10.0, 10.0, theta.size)

    np.testing.assert_array_equal(
        hpc.ang2pix(1024, theta, phi, nest=nest), hp.ang2pix(1024, theta, phi, nest=nest)
    )
    np.testing.assert_allclose(hpc.ang2vec(theta, phi), hp.ang2vec(theta, phi), atol=1e-13)
    np.testing.assert_array_equal(
        hpc.get_all_neighbours(1024, theta, phi, nest=nest),
        hp.get_all_neighbours(1024, theta, phi, nest=nest),
    )

    pix, wgt = hpc.get_interp_weights(1024, theta, phi, nest=nest)
    pix_hp, wgt_hp = hp.get_interp_weights(1024, theta, phi, nest=nest)
    order, order_hp = np.argsort(pix, axis=0), np.argsort(pix_hp, axis=0)
    np.testing.assert_array_equal(
        np.take_along_axis(pix, order, 0), np.take_along_axis(pix_hp, order_hp, 0)
    )
    np.testing.assert_allclose(
        np.take_along_axis(wgt, order, 0), np.take_along_axis(wgt_hp, order_hp, 0), atol=1e-9
    )
