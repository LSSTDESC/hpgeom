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
def test_nside_to_npixel(nside):
    """Test nside_to_npixel."""
    npixel_hpgeom = hpgeom.nside_to_npixel(nside)
    npixel_healpy = hp.nside2npix(nside)

    assert (npixel_hpgeom == npixel_healpy)

    npixel_hpgeom = hpgeom.nside_to_npixel(np.array([nside, nside]))
    npixel_healpy = hp.nside2npix(np.array([nside, nside]))

    np.testing.assert_array_equal(npixel_hpgeom, npixel_healpy)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**20, 2**29])
def test_npixel_to_nside(nside):
    """Test npixel_to_nside."""
    npixel = 12*nside*nside

    nside_hpgeom = hpgeom.npixel_to_nside(npixel)
    nside_healpy = hp.npix2nside(npixel)

    assert (nside_hpgeom == nside_healpy)

    nside_hpgeom = hpgeom.npixel_to_nside(np.array([npixel, npixel]))

    np.testing.assert_array_equal(nside_hpgeom, nside)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**20, 2**29])
def test_nside_to_pixel_area(nside):
    """Test nside_to_pixel_area."""
    pixel_area_hpgeom = hpgeom.nside_to_pixel_area(nside)
    pixel_area_healpy = hp.nside2pixarea(nside, degrees=True)

    assert (pixel_area_hpgeom == pixel_area_healpy)

    pixel_area_hpgeom = hpgeom.nside_to_pixel_area(nside, degrees=False)
    pixel_area_healpy = hp.nside2pixarea(nside, degrees=False)

    assert (pixel_area_hpgeom == pixel_area_healpy)

    pixel_area_hpgeom_arr = hpgeom.nside_to_pixel_area(np.array([nside, nside]))

    np.testing.assert_array_equal(pixel_area_hpgeom_arr, hpgeom.nside_to_pixel_area(nside))


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**20, 2**29])
def test_nside_to_resolution(nside):
    """Test nside_to_resolution."""
    resolution_hpgeom = hpgeom.nside_to_resolution(nside)
    resolution_healpy = np.rad2deg(hp.nside2resol(nside))

    assert (resolution_hpgeom == resolution_healpy)

    resolution_hpgeom = hpgeom.nside_to_resolution(nside, units='radians')
    resolution_healpy = hp.nside2resol(nside)

    assert (resolution_hpgeom == resolution_healpy)

    resolution_hpgeom = hpgeom.nside_to_resolution(nside, units='arcminutes')
    resolution_healpy = np.rad2deg(hp.nside2resol(nside))*60.

    assert (resolution_hpgeom == resolution_healpy)

    resolution_hpgeom = hpgeom.nside_to_resolution(nside, units='arcseconds')
    resolution_healpy = np.rad2deg(hp.nside2resol(nside))*60.*60.

    assert (resolution_hpgeom == resolution_healpy)

    resolution_hpgeom_arr = hpgeom.nside_to_resolution(np.array([nside, nside]))

    np.testing.assert_array_almost_equal(resolution_hpgeom_arr, hpgeom.nside_to_resolution(nside))


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**20, 2**29])
def test_nside_to_order(nside):
    """Test nside_to_order."""
    order_hpgeom = hpgeom.nside_to_order(nside)
    order_healpy = hp.nside2order(nside)

    assert (order_hpgeom == order_healpy)

    order_hpgeom_arr = hpgeom.nside_to_order(np.array([nside, nside]))

    np.testing.assert_array_equal(order_hpgeom_arr, order_hpgeom)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("order", [0, 5, 10, 20, 29])
def test_order_to_nside(order):
    """Test order_to_nside."""
    nside_hpgeom = hpgeom.order_to_nside(order)
    nside_healpy = hp.order2nside(order)

    assert (nside_hpgeom == nside_healpy)

    nside_hpgeom_arr = hpgeom.order_to_nside(np.array([order, order]))

    np.testing.assert_array_equal(nside_hpgeom_arr, nside_hpgeom)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**5, 2**10])
@pytest.mark.parametrize("ring_to_nest", [False, True])
def test_reorder(nside, ring_to_nest):
    """Test reorder."""
    npix = hpgeom.nside_to_npixel(nside)
    map_in = np.arange(npix)

    map_out_hpgeom = hpgeom.reorder(map_in, ring_to_nest=ring_to_nest)

    if (ring_to_nest):
        map_out_healpy = hp.reorder(map_in, r2n=True)
    else:
        map_out_healpy = hp.reorder(map_in, n2r=True)

    np.testing.assert_array_equal(map_out_hpgeom, map_out_healpy)


def test_bad_nsides():
    """Test raising when bad nsides given."""

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_npixel(-1)

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_npixel(2**30)

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_npixel(np.array([1024, -1]))

    with pytest.raises(ValueError, match=r"Illegal npixel"):
        hpgeom.npixel_to_nside(-1)

    with pytest.raises(ValueError, match=r"Illegal npixel"):
        hpgeom.npixel_to_nside(10000)

    with pytest.raises(ValueError, match=r"Illegal npixel"):
        hpgeom.npixel_to_nside(np.array([-1, 12*1024*1024]))

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_pixel_area(2**30)

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_pixel_area(np.array([-1, 1024]))

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_resolution(2**30)

    with pytest.raises(ValueError, match=r"Illegal nside value"):
        hpgeom.nside_to_resolution(np.array([-1, 1024]))


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
def test_nside_to_npixel_small_dtypes(dtype):
    """Test that smaller integer types do not overflow."""
    nsides = [2**14, 2**20, 2**29]
    npixels = [12*nside*nside for nside in nsides]

    np.testing.assert_array_equal(hpgeom.nside_to_npixel(np.array(nsides, dtype=dtype)), npixels)
    for nside, npixel in zip(nsides, npixels):
        assert hpgeom.nside_to_npixel(dtype(nside)) == npixel


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_array_like_inputs(container):
    """Test that lists, tuples, and arrays all work, including those of length 1."""
    for orders in ([3], [0, 5, 29]):
        nsides = [2**order for order in orders]
        npixels = [12*nside**2 for nside in nsides]

        for func, values, expected in (
            (hpgeom.order_to_nside, orders, nsides),
            (hpgeom.nside_to_order, nsides, orders),
            (hpgeom.nside_to_npixel, nsides, npixels),
            (hpgeom.npixel_to_nside, npixels, nsides),
        ):
            result = func(container(values))
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.int64
            np.testing.assert_array_equal(result, expected)
            assert func(values[0]) == expected[0]
            assert np.ndim(func(values[0])) == 0

        for func in (hpgeom.nside_to_pixel_area, hpgeom.nside_to_resolution):
            result = func(container(nsides))
            assert isinstance(result, np.ndarray)
            np.testing.assert_array_equal(result, [func(nside) for nside in nsides])


def test_angle_conversion_lists():
    """Test that angle conversions work with lists."""
    lon, lat = [0.0, 45.0, -10.0], [-90.0, 0.0, 30.0]
    for degrees in [True, False]:
        if not degrees:
            lon, lat = np.deg2rad(lon).tolist(), np.deg2rad(lat).tolist()
        theta, phi = hpgeom.lonlat_to_thetaphi(lon, lat, degrees=degrees)
        theta2, phi2 = hpgeom.lonlat_to_thetaphi(np.array(lon), np.array(lat), degrees=degrees)
        np.testing.assert_array_equal(theta, theta2)
        np.testing.assert_array_equal(phi, phi2)

        lon1, lat1 = hpgeom.thetaphi_to_lonlat(theta.tolist(), phi.tolist(), degrees=degrees)
        lon2, lat2 = hpgeom.thetaphi_to_lonlat(theta, phi, degrees=degrees)
        np.testing.assert_array_equal(lon1, lon2)
        np.testing.assert_array_equal(lat1, lat2)


def test_non_integer_inputs():
    """Test that values which are not integers raise."""
    for bad in (1.5, [1, 1.5], np.array([1.5])):
        for func in (
            hpgeom.nside_to_npixel,
            hpgeom.nside_to_pixel_area,
            hpgeom.nside_to_resolution,
        ):
            with pytest.raises(ValueError, match="must be an integer"):
                func(bad)
        with pytest.raises(ValueError, match="must be integer"):
            hpgeom.order_to_nside(bad)

    for func in (hpgeom.nside_to_npixel, hpgeom.npixel_to_nside, hpgeom.order_to_nside):
        with pytest.raises(ValueError):
            func(np.nan)

    assert hpgeom.nside_to_npixel(2.0) == 48
