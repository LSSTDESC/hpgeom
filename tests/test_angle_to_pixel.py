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
def test_angle_to_pixel_ring(nside):
    """Test angle_to_pixel for ring scheme."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=1_000_000)
    lat = np.random.uniform(low=-90.0, high=90.0, size=1_000_000)

    pix_hpgeom = hpgeom.angle_to_pixel(nside, lon, lat, nest=False, lonlat=True, degrees=True)
    pix_healpy = hp.ang2pix(nside, lon, lat, nest=False, lonlat=True)

    np.testing.assert_array_equal(pix_hpgeom, pix_healpy)

    pix_hpgeom = hpgeom.angle_to_pixel(
        nside,
        np.deg2rad(lon),
        np.deg2rad(lat),
        nest=False,
        lonlat=True,
        degrees=False
    )

    np.testing.assert_array_equal(pix_hpgeom, pix_healpy)

    phi = np.deg2rad(lon)
    theta = -np.deg2rad(lat) + np.pi/2.

    pix_hpgeom = hpgeom.angle_to_pixel(nside, theta, phi, nest=False, lonlat=False)
    pix_healpy = hp.ang2pix(nside, theta, phi, nest=False, lonlat=False)

    np.testing.assert_array_equal(pix_hpgeom, pix_healpy)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29])
def test_angle_to_pixel_nest(nside):
    """Test angle_to_pixel for nest scheme."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=1_000_000)
    lat = np.random.uniform(low=-90.0, high=90.0, size=1_000_000)

    pix_hpgeom = hpgeom.angle_to_pixel(nside, lon, lat, nest=True, lonlat=True, degrees=True)
    pix_healpy = hp.ang2pix(nside, lon, lat, nest=True, lonlat=True)

    np.testing.assert_array_equal(pix_hpgeom, pix_healpy)

    pix_hpgeom = hpgeom.angle_to_pixel(
        nside,
        np.deg2rad(lon),
        np.deg2rad(lat),
        nest=True,
        lonlat=True,
        degrees=False
    )

    np.testing.assert_array_equal(pix_hpgeom, pix_healpy)

    theta, phi = hpgeom.lonlat_to_thetaphi(lon, lat)

    pix_hpgeom = hpgeom.angle_to_pixel(nside, theta, phi, nest=True, lonlat=False)
    pix_healpy = hp.ang2pix(nside, theta, phi, nest=True, lonlat=False)

    np.testing.assert_array_equal(pix_hpgeom, pix_healpy)


@pytest.mark.parametrize("size", [1_000, 10_000_001])
@pytest.mark.parametrize("n_threads", [2])
def test_angle_to_pixel_threads(size, n_threads):
    """Test angle_to_pixel multi-threaded."""
    np.random.seed(12345)

    nside = 2**15

    lon = np.random.uniform(low=0.0, high=360.0, size=size)
    lat = np.random.uniform(low=-90.0, high=90.0, size=size)

    pix_hpgeom_single = hpgeom.angle_to_pixel(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=1,
    )
    pix_hpgeom = hpgeom.angle_to_pixel(
        nside,
        lon,
        lat,
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=n_threads,
    )

    np.testing.assert_array_equal(pix_hpgeom, pix_hpgeom_single)


@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29])
@pytest.mark.parametrize("n_threads", [1, 2])
def test_angle_to_pixel_scalar(nside, n_threads):
    """Test angle_to_pixel for scalars."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=100)
    lat = np.random.uniform(low=-90.0, high=90.0, size=100)

    pix_arr = hpgeom.angle_to_pixel(nside, lon, lat, nest=True, lonlat=True, degrees=True)

    pix_scalar1 = hpgeom.angle_to_pixel(
        nside,
        lon[0],
        lat[0],
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=n_threads,
    )

    assert pix_scalar1 == pix_arr[0]
    assert not isinstance(pix_scalar1, np.ndarray)

    pix_scalar2 = hpgeom.angle_to_pixel(
        nside,
        float(lon[0]),
        float(lat[0]),
        nest=True,
        lonlat=True,
        degrees=True,
        n_threads=n_threads,
    )

    assert not isinstance(pix_scalar2, np.ndarray)
    assert pix_scalar2 == pix_arr[0]


@pytest.mark.parametrize("n_threads", [1, 2])
def test_angle_to_pixel_zerolength(n_threads):
    """Test angle_to_pixel for a zero-length lon/lat array."""
    pix = hpgeom.angle_to_pixel(1024, [], [], n_threads=n_threads)

    assert len(pix) == 0


@pytest.mark.parametrize("n_threads", [1, 2])
def test_angle_to_pixel_mismatched_dims(n_threads):
    """Test angle_to_pixel errors when dimensions are mismatched."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=100)
    lat = np.random.uniform(low=-90.0, high=90.0, size=100)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.angle_to_pixel([2048, 4096], lon[0], lat, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.angle_to_pixel([2048, 4096], lon, lat[0], n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.angle_to_pixel(2048, lon[0: 5], lat, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.angle_to_pixel(2048, lon, lat[0: 5], n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.angle_to_pixel(2048, lon.reshape((10, 10)), lat, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"arrays could not be broadcast together"):
        hpgeom.angle_to_pixel(2048, lon, lat.reshape((10, 10)), n_threads=n_threads)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_angle_to_pixel_bad_nside(n_threads):
    """Test angle_to_pixel errors when given a bad nside."""
    np.random.seed(12345)

    lon = np.random.uniform(low=0.0, high=360.0, size=20_000)
    lat = np.random.uniform(low=-90.0, high=90.0, size=20_000)

    with pytest.raises(ValueError, match=r"nside .* must be positive"):
        hpgeom.angle_to_pixel(-10, lon, lat, nest=False, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must be positive"):
        hpgeom.angle_to_pixel(-10, lon, lat, nest=True, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must be power of 2"):
        hpgeom.angle_to_pixel(2040, lon, lat, nest=True, n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must not be greater"):
        hpgeom.angle_to_pixel(2**30, lon, lat, nest=True, n_threads=n_threads)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_angle_to_pixel_bad_coords(n_threads):
    """Test angle_to_pixel errors when given bad coords."""
    with pytest.raises(ValueError, match=r"lat .* out of range"):
        # Dec out of range
        hpgeom.angle_to_pixel(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, 100.0),
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"lat .* out of range"):
        # Dec out of range
        hpgeom.angle_to_pixel(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, -100.0),
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"colatitude \(theta\) .* out of range"):
        # theta out of range
        hpgeom.angle_to_pixel(
            2048,
            np.full(20_000, -0.1),
            np.full(20_000, 0.0),
            lonlat=False,
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"colatitude \(theta\) .* out of range"):
        # theta out of range
        hpgeom.angle_to_pixel(
            2048,
            np.full(20_000, np.pi + 0.1),
            np.full(20_000, 0.0),
            lonlat=False,
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"longitude \(phi\) .* out of range"):
        # phi out of range
        hpgeom.angle_to_pixel(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, -0.1),
            lonlat=False,
            n_threads=n_threads,
        )

    with pytest.raises(ValueError, match=r"longitude \(phi\) .* out of range"):
        # phi out of range
        hpgeom.angle_to_pixel(
            2048,
            np.full(20_000, 0.0),
            np.full(20_000, 2*np.pi + 0.1),
            lonlat=False,
            n_threads=n_threads,
        )


@pytest.mark.parametrize("nside", [2**10, 2**20, 2**25, 2**29])
@pytest.mark.parametrize("nest", [True, False])
def test_angle_to_pixel_near_poles(nside, nest):
    """Test that pixels right around the poles round-trip."""
    npixel = hpgeom.nside_to_npixel(nside)
    pixels = np.concatenate((np.arange(20_000), npixel - 1 - np.arange(20_000)))
    if nest:
        pixels = hpgeom.ring_to_nest(nside, pixels)

    theta, phi = hpgeom.pixel_to_angle(nside, pixels, nest=nest, lonlat=False)
    np.testing.assert_array_equal(
        hpgeom.angle_to_pixel(nside, theta, phi, nest=nest, lonlat=False),
        pixels,
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_angle_to_pixel_not_finite(bad):
    """Test that non-finite angles raise."""
    for degrees in [True, False]:
        with pytest.raises(ValueError, match=r"lon = .* is not finite"):
            hpgeom.angle_to_pixel(1024, bad, 0.0, degrees=degrees)
        with pytest.raises(ValueError, match=r"lat = .* out of range"):
            hpgeom.angle_to_pixel(1024, 0.0, bad, degrees=degrees)

    with pytest.raises(ValueError, match=r"colatitude \(theta\) = .* out of range"):
        hpgeom.angle_to_pixel(1024, bad, 0.0, lonlat=False)
    with pytest.raises(ValueError, match=r"longitude \(phi\) = .* out of range"):
        hpgeom.angle_to_pixel(1024, 0.0, bad, lonlat=False)


@pytest.mark.parametrize("n_threads", [1, 3])
def test_angle_to_pixel_array_layouts(n_threads):
    """Test broadcasting and memory layouts, for arrays larger than the iterator buffer."""
    rng = np.random.default_rng(12345)
    lon = rng.uniform(0.0, 360.0, size=(150, 200))
    lat = rng.uniform(-90.0, 90.0, size=(150, 200))
    nside = 2**rng.integers(0, 29, size=200)

    # Compute one nside at a time for reference.
    pixels_ref = np.zeros(lon.shape, dtype=np.int64)
    for i in range(nside.size):
        pixels_ref[:, i] = hpgeom.angle_to_pixel(nside[i], lon[:, i].copy(), lat[:, i].copy())

    for lon_in, lat_in in [(lon, lat),
                           (np.asfortranarray(lon), lat),
                           (np.repeat(lon, 2, axis=1)[:, ::2], lat[::-1, :][::-1, :])]:
        pixels = hpgeom.angle_to_pixel(nside, lon_in, lat_in, n_threads=n_threads)
        np.testing.assert_array_equal(pixels, pixels_ref)

    # Broadcast a scalar and a column.
    pixels = hpgeom.angle_to_pixel(nside, lon[:, : 1], 10.0, n_threads=n_threads)
    pixels_ref = hpgeom.angle_to_pixel(
        np.tile(nside, (150, 1)), np.repeat(lon[:, : 1], 200, axis=1), np.full((150, 200), 10.0)
    )
    np.testing.assert_array_equal(pixels, pixels_ref)
