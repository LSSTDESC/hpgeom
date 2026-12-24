"""Tests of invalid or extreme inputs."""
import numpy as np
import pytest

import hpgeom


@pytest.mark.parametrize("fact", [2**30, 2**40, 2**58, 2**62])
@pytest.mark.parametrize("nside", [64, 2**24])
@pytest.mark.parametrize("nest", [True, False])
def test_fact_too_large(nside, fact, nest):
    kwargs = {"inclusive": True, "fact": fact}
    with pytest.raises((ValueError, OverflowError)):
        hpgeom.query_circle(nside, 1.0, 1.0, 1e-4, nest=nest, **kwargs)
    with pytest.raises((ValueError, OverflowError)):
        hpgeom.query_box(nside, 1.0, 1.0001, 1.0, 1.0001, **kwargs)
    with pytest.raises((ValueError, OverflowError)):
        hpgeom.query_ellipse(nside, 1.0, 1.0, 1e-4, 1e-4, 0.0, **kwargs)
    with pytest.raises((ValueError, OverflowError)):
        hpgeom.query_polygon(nside, [1.0, 1.0001, 1.0], [1.0, 1.0, 1.0001], nest=nest, **kwargs)


def test_boundaries_step_too_large():
    with pytest.raises(ValueError, match="step is too large"):
        hpgeom.boundaries(64, 5, step=2**62)


@pytest.mark.parametrize("vec", [(np.nan, 0.0, 1.0), (np.inf, 0.0, 0.0), (0.0, 0.0, 0.0),
                                 (1e200, 0.0, 1e200)])
@pytest.mark.parametrize("nest", [True, False])
def test_vector_to_pixel_bad_vector(vec, nest):
    with pytest.raises(ValueError, match="must be finite and have non-zero length"):
        hpgeom.vector_to_pixel(64, *vec, nest=nest)


@pytest.mark.parametrize("theta", [0.0, 1e-12, 1e-8, 1e-6, 1e-4, 1.0])
def test_vector_to_angle_precision(theta):
    for theta_ in (theta, np.pi - theta):
        vec = hpgeom.angle_to_vector(theta_, 1.0, lonlat=False)
        theta_out, _ = hpgeom.vector_to_angle(vec, lonlat=False)
        np.testing.assert_allclose(theta_out, theta_, rtol=0, atol=1e-15)


def test_vector_to_angle_integers():
    lon, lat = hpgeom.vector_to_angle(np.array([[0, 60000, 60000]], dtype=np.int32))
    np.testing.assert_allclose(lon, 90.0)
    np.testing.assert_allclose(lat, 45.0)
    lon, lat = hpgeom.vector_to_angle([0, 1, 1])
    np.testing.assert_allclose(lat, 45.0)


def test_vector_to_angle_zero():
    theta, _ = hpgeom.vector_to_angle([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], lonlat=False)
    np.testing.assert_array_equal(theta, [np.nan, 0.0])


def test_npixel_to_nside_large():
    for order in range(30):
        npixel = 12*2**(2*order)
        assert hpgeom.npixel_to_nside(npixel) == 2**order
        for bad in (npixel - 1, npixel + 1, npixel + 12*(order > 0) + (order == 0)):
            with pytest.raises(ValueError):
                hpgeom.npixel_to_nside(bad)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.int64])
def test_order_to_nside_dtypes(dtype):
    orders = np.arange(30, dtype=dtype)
    np.testing.assert_array_equal(hpgeom.order_to_nside(orders), [2**i for i in range(30)])
    assert hpgeom.order_to_nside(dtype(29)) == 2**29


def test_upgrade_too_large():
    with pytest.raises(ValueError, match="nside_upgrade must be <="):
        hpgeom.upgrade_pixel_ranges(64, [[40000, 40001]], 2**34)
    with pytest.raises(ValueError, match="nside_upgrade must be <="):
        hpgeom.upgrade_pixels(64, [40000], 2**30)


def test_intersection_overlapping_input():
    """Each input may have overlapping, repeated, or unsorted ranges."""
    ranges = np.array([[0, 10], [5, 15]])
    result = hpgeom.pixel_ranges_intersection([ranges, np.array([[20, 30]])])
    assert result.shape == (0, 2)
    result = hpgeom.pixel_ranges_intersection([ranges, np.array([[0, 30]])])
    np.testing.assert_array_equal(result, [[0, 15]])

    rng = np.random.default_rng(12345)
    for _ in range(100):
        inputs = []
        expected = np.ones(120, dtype=bool)
        for _ in range(rng.integers(1, 4)):
            start = rng.integers(0, 100, size=rng.integers(1, 8))
            inputs.append(np.stack([start, start + rng.integers(0, 20, size=start.size)], axis=1))
            mask = np.zeros(120, dtype=bool)
            for lo, hi in inputs[-1]:
                mask[lo: hi] = True
            expected &= mask
        result = hpgeom.pixel_ranges_intersection(inputs)
        np.testing.assert_array_equal(hpgeom.pixel_ranges_to_pixels(result), np.where(expected)[0])
