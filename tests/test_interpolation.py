import numpy as np
import pytest

try:
    import healpy as hp
    has_healpy = True
except ImportError:
    has_healpy = False

import hpgeom


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29, 2**10 - 100])
def test_interpolation_ring(nside):
    """Test get_interpolation_weights for ring scheme."""
    np.random.seed(12345)

    n_point = 1_000_000

    lon = np.random.uniform(low=0.0, high=360.0, size=n_point)
    lat = np.random.uniform(low=-90.0, high=90.0, size=n_point)

    interp_pix_hpgeom, interp_wgt_hpgeom = hpgeom.get_interpolation_weights(
        nside,
        lon,
        lat,
        nest=False,
        lonlat=True,
        degrees=True,
    )
    assert interp_pix_hpgeom.shape == (n_point, 4)
    assert interp_wgt_hpgeom.shape == (n_point, 4)

    interp_pix_healpy, interp_wgt_healpy = hp.get_interp_weights(
        nside,
        lon,
        lat,
        nest=False,
        lonlat=True,
    )

    np.testing.assert_array_equal(interp_pix_hpgeom, interp_pix_healpy.T)
    np.testing.assert_array_almost_equal(interp_wgt_hpgeom, interp_wgt_healpy.T)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29])
def test_interpolation_nest(nside):
    """Test get_interpolation_weights for nest scheme."""
    np.random.seed(12345)

    n_point = 1_000_000

    lon = np.random.uniform(low=0.0, high=360.0, size=n_point)
    lat = np.random.uniform(low=-90.0, high=90.0, size=n_point)

    interp_pix_hpgeom, interp_wgt_hpgeom = hpgeom.get_interpolation_weights(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
        degrees=True,
    )
    assert interp_pix_hpgeom.shape == (n_point, 4)
    assert interp_wgt_hpgeom.shape == (n_point, 4)

    interp_pix_healpy, interp_wgt_healpy = hp.get_interp_weights(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
    )

    np.testing.assert_array_equal(interp_pix_hpgeom, interp_pix_healpy.T)
    np.testing.assert_array_almost_equal(interp_wgt_hpgeom, interp_wgt_healpy.T)


@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29])
def test_interpolation_scalar(nside):
    """Test get_interpolation_weights for scalars."""
    np.random.seed(12345)

    n_point = 100

    lon = np.random.uniform(low=0.0, high=360.0, size=n_point)
    lat = np.random.uniform(low=-90.0, high=90.0, size=n_point)

    interp_pix, interp_wgt = hpgeom.get_interpolation_weights(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
        degrees=True,
    )

    interp_pix_scalar, interp_wgt_scalar = hpgeom.get_interpolation_weights(
        nside,
        float(lon[0]),
        float(lat[0]),
        nest=True,
        lonlat=True,
        degrees=True,
    )

    assert interp_pix_scalar.shape == (4,)
    assert interp_wgt_scalar.shape == (4,)

    np.testing.assert_array_equal(interp_pix_scalar, interp_pix[0, :])
    np.testing.assert_array_almost_equal(interp_wgt_scalar, interp_wgt[0, :])


@pytest.mark.parametrize("size", [1_000, 100_001])
@pytest.mark.parametrize("n_threads", [2])
def test_interpolation_threads(size, n_threads):
    """Test interpolation, multiple threads."""
    np.random.seed(12345)

    nside = 2**15

    lon = np.random.uniform(low=0.0, high=360.0, size=size)
    lat = np.random.uniform(low=-90.0, high=90.0, size=size)

    interp_pix_single, interp_wgt_single = hpgeom.get_interpolation_weights(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=1,
    )
    interp_pix, interp_wgt = hpgeom.get_interpolation_weights(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=n_threads,
    )

    np.testing.assert_array_equal(interp_pix, interp_pix_single)
    np.testing.assert_array_equal(interp_wgt, interp_wgt_single)


def test_interpolation_multiple_nside():
    """Test interpolation, multiple nside."""
    interp_pix, interp_wgt = hpgeom.get_interpolation_weights(
        [1024, 2048],
        [1.0, 2.0],
        [1.0, 2.0],
    )
    assert interp_pix.shape == (2, 4)
    assert interp_wgt.shape == (2, 4)

    interp_pix1, interp_wgt1 = hpgeom.get_interpolation_weights(1024, 1.0, 1.0)
    np.testing.assert_array_equal(interp_pix[0, :], interp_pix1)
    np.testing.assert_array_equal(interp_wgt[0, :], interp_wgt1)
    interp_pix2, interp_wgt2 = hpgeom.get_interpolation_weights(2048, 2.0, 2.0)
    np.testing.assert_array_equal(interp_pix[1, :], interp_pix2)
    np.testing.assert_array_equal(interp_wgt[1, :], interp_wgt2)

    interp_pix3, interp_wgt3 = hpgeom.get_interpolation_weights([1024, 2048], 1.0, 1.0)
    assert interp_pix3.shape == (2, 4)
    assert interp_wgt3.shape == (2, 4)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_interpolation_zerolength(n_threads):
    """Test interpolation, zero length."""
    interp_pix, interp_wgt = hpgeom.get_interpolation_weights(1024, [], [], n_threads=n_threads)

    assert len(interp_pix) == 0
    assert len(interp_wgt) == 0


@pytest.mark.parametrize("n_threads", [1, 2])
def test_interpolation_mismatched_dims(n_threads):
    """Test get_interpolation_weights when dimensions are mismatched."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=10_000)
    lat = np.random.uniform(low=-90.0, high=90.0, size=10_000)

    with pytest.raises(ValueError, match=r"must have same number of dimensions"):
        hpgeom.get_interpolation_weights([2048, 4096], lon[0], lat, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"must have same number of dimensions"):
        hpgeom.get_interpolation_weights([2048, 4096], lon, lat[0], n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.get_interpolation_weights(2048, lon[0: 5], lat, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.get_interpolation_weights(2048, lon, lat[0: 5], n_threads=n_threads)

    with pytest.raises(ValueError, match=r"array must be at most 1D"):
        hpgeom.get_interpolation_weights(2048, lon.reshape((100, 100)), lat, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"must have same number of dimensions"):
        hpgeom.get_interpolation_weights(2048, lon, lat.reshape((100, 100)), n_threads=n_threads)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_interpolation_bad_nside(n_threads):
    """Test get_interpolation_weights when given a bad nside."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=10_000)
    lat = np.random.uniform(low=-90.0, high=90.0, size=10_000)

    with pytest.raises(ValueError, match=r"nside .* must be positive"):
        hpgeom.get_interpolation_weights(-10, lon, lat, nest=False, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must be positive"):
        hpgeom.get_interpolation_weights(-10, lon, lat, nest=True, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must be power of 2"):
        hpgeom.get_interpolation_weights(2040, lon, lat, nest=True, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must not be greater"):
        hpgeom.get_interpolation_weights(2**30, lon, lat, nest=True, n_threads=n_threads)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_interpolation_bad_coords(n_threads):
    """Test get_interpolation_weights when given bad coords."""
    with pytest.raises(ValueError, match=r"lat .* out of range"):
        # Dec out of range
        hpgeom.get_interpolation_weights(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, 100.0),
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"lat .* out of range"):
        # Dec out of range
        hpgeom.get_interpolation_weights(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, -100.0),
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"colatitude \(theta\) .* out of range"):
        # theta out of range
        hpgeom.get_interpolation_weights(
            2048,
            np.full(20_000, -0.1),
            np.full(20_000, 0.0),
            lonlat=False,
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"colatitude \(theta\) .* out of range"):
        # theta out of range
        hpgeom.get_interpolation_weights(
            2048,
            np.full(20_000, np.pi + 0.1),
            np.full(20_000, 0.0),
            lonlat=False,
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"longitude \(phi\) .* out of range"):
        # phi out of range
        hpgeom.get_interpolation_weights(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, -0.1),
            lonlat=False,
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"longitude \(phi\) .* out of range"):
        # phi out of range
        hpgeom.get_interpolation_weights(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, 2*np.pi + 0.1),
            lonlat=False,
            n_threads=n_threads,
        )


@pytest.mark.parametrize("nside", [1, 4, 32, 1024, 100])
def test_interpolation_weights_phi_two_pi(nside):
    """Test that phi = 2*pi gives the same interpolation as phi = 0."""
    # The centers of all the rings, and in between.
    ring = np.arange(1, 4*nside)
    z = np.where(
        ring < nside,
        1 - ring**2/(3*nside**2),
        np.where(ring > 3*nside, (4*nside - ring)**2/(3*nside**2) - 1, 4/3 - 2*ring/(3*nside)),
    )
    theta = np.arccos(z)
    theta = np.concatenate((theta, 0.5*(theta[1:] + theta[: -1])))

    pixels0, weights0 = hpgeom.get_interpolation_weights(
        nside, theta, np.zeros_like(theta), nest=False, lonlat=False
    )
    pixels1, weights1 = hpgeom.get_interpolation_weights(
        nside, theta, np.full_like(theta, 2*np.pi), nest=False, lonlat=False
    )

    # Rounding may shift which pixels have zero weight, so compare interpolated values.
    m = np.random.default_rng(12345).uniform(size=hpgeom.nside_to_npixel(nside))
    np.testing.assert_allclose(
        np.sum(m[pixels1]*weights1, axis=1),
        np.sum(m[pixels0]*weights0, axis=1),
        atol=1e-10,
    )
