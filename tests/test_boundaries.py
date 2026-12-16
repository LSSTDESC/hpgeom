import numpy as np
import pytest

try:
    import healpy as hp
    has_healpy = True
except ImportError:
    has_healpy = False

import hpgeom


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**20, 2**29])
@pytest.mark.parametrize("pixfrac", [0.0, 0.25, 0.5, 0.75])
@pytest.mark.parametrize("step", [1, 4, 8])
@pytest.mark.parametrize("scheme", ["nest", "ring"])
def test_boundaries_single(nside, pixfrac, step, scheme):
    """Test boundaries, single pixel."""
    pix = int(pixfrac*hpgeom.nside_to_npixel(nside))
    if (scheme == "nest"):
        nest = True
    else:
        nest = False

    theta_hpgeom, phi_hpgeom = hpgeom.boundaries(nside, pix, step=step, nest=nest, lonlat=False)
    theta_healpy, phi_healpy = hp.vec2ang(hp.boundaries(nside, pix, step=step, nest=nest).T)

    assert theta_hpgeom.shape == (step*4,)
    assert phi_hpgeom.shape == (step*4,)

    np.testing.assert_array_almost_equal(theta_hpgeom, theta_healpy)
    np.testing.assert_array_almost_equal(phi_hpgeom, phi_healpy)

    lon_hpgeom, lat_hpgeom = hpgeom.boundaries(nside, pix, step=step, nest=nest, lonlat=True, degrees=True)
    lon_healpy, lat_healpy = hp.vec2ang(hp.boundaries(nside, pix, step=step, nest=nest).T, lonlat=True)

    np.testing.assert_array_almost_equal(lon_hpgeom, lon_healpy)
    np.testing.assert_array_almost_equal(lat_hpgeom, lat_healpy)

    lonrad_hpgeom, latrad_hpgeom = hpgeom.boundaries(
        nside,
        pix,
        step=step,
        nest=nest,
        lonlat=True,
        degrees=False
    )
    np.testing.assert_array_almost_equal(lonrad_hpgeom, np.deg2rad(lon_healpy))
    np.testing.assert_array_almost_equal(latrad_hpgeom, np.deg2rad(lat_healpy))


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**10, 2**20])
@pytest.mark.parametrize("pixfrac", [0.25, 0.5])
@pytest.mark.parametrize("step", [1, 4, 8])
@pytest.mark.parametrize("scheme", ["nest", "ring"])
@pytest.mark.parametrize("npix", [1, 5])
def test_boundaries_multiple(nside, pixfrac, step, scheme, npix):
    """Test boundaries, multiple pixels."""
    pixels = np.array([int(pixfrac*hpgeom.nside_to_npixel(nside))]*npix)
    if (scheme == "nest"):
        nest = True
    else:
        nest = False

    theta_hpgeom, phi_hpgeom = hpgeom.boundaries(nside, pixels, step=step, nest=nest, lonlat=False)
    theta_healpy, phi_healpy = hp.vec2ang(hp.boundaries(
        nside,
        pixels,
        step=step,
        nest=nest
    ).transpose([0, 2, 1]))
    theta_healpy = theta_healpy.reshape((npix, step*4))
    phi_healpy = phi_healpy.reshape((npix, step*4))

    assert theta_hpgeom.shape == (npix, step*4,)
    assert phi_hpgeom.shape == (npix, step*4,)

    np.testing.assert_array_almost_equal(theta_hpgeom, theta_healpy)
    np.testing.assert_array_almost_equal(phi_hpgeom, phi_healpy)

    lon_hpgeom, lat_hpgeom = hpgeom.boundaries(nside, pixels, step=step, nest=nest, lonlat=True, degrees=True)
    lon_healpy, lat_healpy = hp.vec2ang(hp.boundaries(
        nside,
        pixels,
        step=step,
        nest=nest,
    ).transpose([0, 2, 1]), lonlat=True)
    lon_healpy = lon_healpy.reshape((npix, step*4))
    lat_healpy = lat_healpy.reshape((npix, step*4))

    np.testing.assert_array_almost_equal(lon_hpgeom, lon_healpy)
    np.testing.assert_array_almost_equal(lat_hpgeom, lat_healpy)

    lonrad_hpgeom, latrad_hpgeom = hpgeom.boundaries(
        nside,
        pixels,
        step=step,
        nest=nest,
        lonlat=True,
        degrees=False
    )
    np.testing.assert_array_almost_equal(lonrad_hpgeom, np.deg2rad(lon_healpy))
    np.testing.assert_array_almost_equal(latrad_hpgeom, np.deg2rad(lat_healpy))


def test_boundaries_multiple_nside():
    """Test boundaries, multiple nside."""
    lon, lat = hpgeom.boundaries([1024, 2048], [100, 200])
    assert lon.shape == (2, 4)
    assert lat.shape == (2, 4)

    lon1, lat1 = hpgeom.boundaries(1024, 100)
    np.testing.assert_array_equal(lon[0, :], lon1)
    np.testing.assert_array_equal(lat[0, :], lat1)
    lon2, lat2 = hpgeom.boundaries(2048, 200)
    np.testing.assert_array_equal(lon[1, :], lon2)
    np.testing.assert_array_equal(lat[1, :], lat2)

    lon3, lat3 = hpgeom.boundaries([1024, 2048], 100)
    assert lon3.shape == (2, 4)
    assert lat3.shape == (2, 4)


@pytest.mark.parametrize("nside", [2**7, 2**10, 2**20])
@pytest.mark.parametrize("step", [1, 4])
@pytest.mark.parametrize("nest", [True, False])
def test_boundaries_near_center(nside, step, nest):
    """Test that every boundary point is close to its pixel center."""
    rng = np.random.default_rng(12345)
    pixels = rng.integers(0, hpgeom.nside_to_npixel(nside), 1_000)

    lon, lat = hpgeom.boundaries(nside, pixels, step=step, nest=nest)
    assert lon.shape == (pixels.size, 4*step)
    assert np.all(np.isfinite(lon))
    assert np.all(np.isfinite(lat))

    lon_center, lat_center = hpgeom.pixel_to_angle(nside, pixels, nest=nest)
    vec = hpgeom.angle_to_vector(lon.ravel(), lat.ravel()).reshape(pixels.size, 4*step, 3)
    vec_center = hpgeom.angle_to_vector(lon_center, lat_center)
    cos_dist = np.clip(np.einsum("ijk,ik->ij", vec, vec_center), -1.0, 1.0)
    dist = np.rad2deg(np.arccos(cos_dist))

    max_radius = hpgeom.max_pixel_radius(nside)
    assert np.all(dist <= max_radius*(1.0 + 1e-6))
    assert np.all(dist > 0.0)


@pytest.mark.parametrize("size", [1_000, 50_001])
@pytest.mark.parametrize("n_threads", [2])
def test_boundaries_threads(size, n_threads):
    nside = 2**15

    pixels = np.arange(size, dtype=np.int64)
    lon_hpgeom_single, lat_hpgeom_single = hpgeom.boundaries(
        nside,
        pixels,
        step=4,
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=1,
    )
    lon_hpgeom, lat_hpgeom = hpgeom.boundaries(
        nside,
        pixels,
        step=4,
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=n_threads,
    )

    np.testing.assert_array_equal(lon_hpgeom, lon_hpgeom_single)
    np.testing.assert_array_equal(lat_hpgeom, lat_hpgeom_single)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_boundaries_zerolength(n_threads):
    """Test boundaries for a zero-length array."""
    lon, lat = hpgeom.boundaries(1024, [], n_threads=n_threads)

    assert len(lon) == 0
    assert len(lat) == 0


@pytest.mark.parametrize("n_threads", [1, 2])
def test_boundaries_bad_inputs(n_threads):
    """Test boundaries with bad inputs."""

    with pytest.raises(ValueError, match=r"nside .* must be positive"):
        hpgeom.boundaries(-1, np.full(20_000, 0), n_threads=n_threads)

    with pytest.raises(ValueError, match=r"Pixel value .* out of range"):
        hpgeom.boundaries(2**10, np.full(20_000, -1), n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must be power of 2"):
        hpgeom.boundaries(2**10 - 2, np.full(20_000, -1), nest=True, n_threads=n_threads)
