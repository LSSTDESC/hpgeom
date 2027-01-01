"""Tests of the vectorized kernels, which are selected for the cpu when hpgeom is imported.

The results must be exactly the same for all of the kernels, for any arrangement of the input,
and on all platforms and with all compilers.
"""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import hpgeom
from hpgeom import _hpgeom

KERNELS = _hpgeom._get_kernels()[1]
NSIDES_POW2 = [2**0, 2**1, 2**2, 2**10, 2**17, 2**24, 2**26, 2**28, 2**29]
NSIDES_OTHER = [3, 5, 100, 12345, 2**20 + 1, 2**26 - 1, 2**28 + 3, 2**29 - 1]
UNITS = [
    {'lonlat': True, 'degrees': True},
    {'lonlat': True, 'degrees': False},
    {'lonlat': False},
]


@pytest.fixture
def restore_kernels():
    yield
    _hpgeom._set_kernels(None)


def _integers(n, seed):
    """Get pseudo-random 52-bit integers, which are the same with any version of numpy."""
    x = np.arange(1, n + 1, dtype=np.uint64) + np.uint64(seed * 1_000_003)
    for mult, shift in ((0xbf58476d1ce4e5b9, 30), (0x94d049bb133111eb, 27)):
        x = (x ^ (x >> np.uint64(shift))) * np.uint64(mult)
    return (x ^ (x >> np.uint64(31))) >> np.uint64(12)


def _make_inputs(nside, n=3000):
    """Make inputs which do not depend on the math library, as they are exact."""
    npixel = 12*nside*nside
    pixels = (_integers(n, 1) << np.uint64(10)) % np.uint64(npixel)
    pixels = pixels.astype(np.int64)
    # Use more pixels close to the poles, and at the edges of the polar caps.
    m = n//6
    offset = _integers(m, 2).astype(np.int64) % min(npixel, 10_000)
    pixels[:m] = offset
    pixels[m: 2*m] = npixel - 1 - offset
    ncap = 2*nside*(nside - 1)
    pixels[2*m: 2*m + 20] = np.clip(ncap + np.arange(-10, 10), 0, npixel - 1)
    pixels[2*m + 20: 2*m + 40] = np.clip(npixel - ncap + np.arange(-10, 10), 0, npixel - 1)

    unit = [_integers(n, seed).astype(np.float64)*2.0**-52 for seed in (3, 4, 5)]
    lon = unit[0]*1024.0 - 512.0
    lon[-5:] = [-1e6, 1e10, 721.0, -720.0, 720.0]
    lat = unit[1]*180.0 - 90.0
    lat[:m] = 90.0 - unit[1][:m]*2.0**-10
    lat[m: 2*m] = -90.0 + unit[1][m: 2*m]*2.0**-20
    lat[2*m: 2*m + 2] = [90.0, -90.0]
    xyz = [4.0*u - 2.0 for u in unit]
    xyz[0][:m] *= 2.0**-20
    xyz[1][:m] *= 2.0**-20
    xyz[0][m], xyz[1][m], xyz[2][m] = 0.0, 0.0, 1.0
    xyz[0][m + 1], xyz[1][m + 1], xyz[2][m + 1] = -1.0, 0.0, 0.0

    angles = {
        (True, True): (lon, lat),
        (True, False): (lon*2.0**-6, lat*2.0**-6),
        (False, True): (lat*2.0**-6 + 1.5, lon*2.0**-6),
    }
    return pixels, angles, xyz


def _run_all(nside):
    """Run all of the functions that use the kernels."""
    pixels, angles, xyz = _make_inputs(nside)
    results = {}
    for nest in ([True, False] if nside in NSIDES_POW2 else [False]):
        for units in UNITS:
            a, b = angles[(units['lonlat'], units.get('degrees', True))]
            key = (nest, *units.values())
            results[('angle_to_pixel', *key)] = hpgeom.angle_to_pixel(
                nside, a, b, nest=nest, **units)
            results[('pixel_to_angle', *key)] = np.array(
                hpgeom.pixel_to_angle(nside, pixels, nest=nest, **units))
        results[('vector_to_pixel', nest)] = hpgeom.vector_to_pixel(nside, *xyz, nest=nest)
        results[('pixel_to_vector', nest)] = np.array(
            hpgeom.pixel_to_vector(nside, pixels, nest=nest))
    if nside in NSIDES_POW2:
        results[('nest_to_ring',)] = hpgeom.nest_to_ring(nside, pixels)
        results[('ring_to_nest',)] = hpgeom.ring_to_nest(nside, pixels)
    return results


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("kernels", KERNELS[1:])
@pytest.mark.parametrize("nside", NSIDES_POW2 + NSIDES_OTHER)
def test_kernels_identical(kernels, nside, restore_kernels):
    """Test that all kernels give exactly the same results."""
    _hpgeom._set_kernels('baseline')
    expected = _run_all(nside)
    _hpgeom._set_kernels(kernels)
    assert _hpgeom._get_kernels()[0] == kernels
    for key, result in _run_all(nside).items():
        assert result.tobytes() == expected[key].tobytes(), key


# These only need to be updated if the kernels are changed on purpose.
REFERENCE = {
    1: ('14a62db16584', 'ae2f4799c44e'),
    2: ('4674c74585f1', 'aaed50457f0a'),
    4: ('da3eabc79355', 'a61b2a2fdfe0'),
    1024: ('33c8c0fe33d5', '65aceb77d40a'),
    131072: ('5b00d57f060d', '25d824048d55'),
    16777216: ('1fe00aaf5beb', '900c4bc4988d'),
    67108864: ('88e2c17532fe', '0289612ee647'),
    268435456: ('1903c1bc2b2a', '997ea79da8f5'),
    536870912: ('3dac690532ac', 'f135a121e428'),
    3: ('9ad33bbbc388', 'c2c844511773'),
    5: ('f9d8f8019c6e', 'f2bd5dc3d85f'),
    100: ('017c4c268365', '9a0628a52803'),
    12345: ('3724d046e936', '54e97c461b63'),
    1048577: ('54d3ed3c7efb', '974fa38957ce'),
    67108863: ('a42578a6b1dd', 'acfbf56e83b0'),
    268435459: ('6e425edd78cc', '69f20f351c36'),
    536870911: ('8bfd6c447cf7', 'c2dd1410fea1'),
}


@pytest.mark.parametrize("nside", NSIDES_POW2 + NSIDES_OTHER)
def test_kernels_reference(nside):
    """Test that the results are exactly the same on all platforms."""
    pixel_hash, float_hash = hashlib.md5(), hashlib.md5()
    for result in _run_all(nside).values():
        if result.dtype.kind == 'i':
            pixel_hash.update(result.astype('<i8').tobytes())
        else:
            float_hash.update(result.astype('<f8').tobytes())
    assert (pixel_hash.hexdigest()[:12], float_hash.hexdigest()[:12]) == REFERENCE[nside]


@pytest.mark.parametrize("nside", [2**10, 2**29, 3, 2**29 - 1])
def test_kernels_arrangement(nside):
    """Test that the results do not depend on how the values are arranged."""
    nest = nside in NSIDES_POW2
    pixels, angles, xyz = _make_inputs(nside, n=1200)
    lon, lat = angles[(True, True)]
    functions = [
        (hpgeom.angle_to_pixel, (lon, lat), {'nest': nest}),
        (hpgeom.pixel_to_angle, (pixels,), {'nest': nest}),
        (hpgeom.vector_to_pixel, xyz, {'nest': nest}),
        (hpgeom.pixel_to_vector, (pixels,), {'nest': nest}),
    ]
    if nest:
        functions += [(hpgeom.nest_to_ring, (pixels,), {}), (hpgeom.ring_to_nest, (pixels,), {})]

    for func, args, kwargs in functions:
        def run(nside, *args):
            return np.array(func(nside, *args, **kwargs))

        expected = run(nside, *args)
        # One at a time.
        single = [run(nside, *(arg[i] for arg in args)) for i in range(0, 1200, 7)]
        np.testing.assert_array_equal(np.array(single).T, expected[..., ::7])
        # Different sizes, around the size of the blocks.
        for n in (1, 2, 3, 7, 255, 256, 257, 511, 513):
            np.testing.assert_array_equal(run(nside, *(arg[5: 5 + n] for arg in args)),
                                          expected[..., 5: 5 + n])
        # Other memory layouts.
        np.testing.assert_array_equal(run(nside, *(arg[::-3] for arg in args)),
                                      expected[..., ::-3])
        shape = expected.shape[:-1] + (30, 40)
        np.testing.assert_array_equal(
            run(nside, *(np.asfortranarray(arg.reshape(30, 40)) for arg in args)),
            expected.reshape(shape))
        np.testing.assert_array_equal(
            run(np.full((40, 1), nside), *(arg.reshape(30, 40).T for arg in args)),
            np.swapaxes(expected.reshape(shape), -1, -2))
        # An array of nside, with runs of different lengths.
        nsides = np.full(1200, nside)
        other = _integers(1200, 9) % np.uint64(3) == 0
        other[600:] = False
        nsides[other] = 4 if nest else 7
        valid = [np.where(other, arg % (12*16), arg) if arg.dtype.kind == 'i' else arg
                 for arg in args]
        np.testing.assert_array_equal(run(nsides, *valid)[..., ~other], expected[..., ~other])
        np.testing.assert_array_equal(run(nsides, *valid)[..., other],
                                      run(nsides[other][0], *(arg[other] for arg in valid)))


@pytest.mark.parametrize("nside", NSIDES_POW2)
def test_kernels_nest_ring_consistent(nside):
    """Test that coordinates are exactly the same from nest and ring pixels."""
    pixels = _make_inputs(nside)[0]
    ring_pixels = hpgeom.nest_to_ring(nside, pixels)
    np.testing.assert_array_equal(hpgeom.ring_to_nest(nside, ring_pixels), pixels)
    for units in UNITS:
        np.testing.assert_array_equal(
            hpgeom.pixel_to_angle(nside, pixels, **units),
            hpgeom.pixel_to_angle(nside, ring_pixels, nest=False, **units))
    np.testing.assert_array_equal(hpgeom.pixel_to_vector(nside, pixels),
                                  hpgeom.pixel_to_vector(nside, ring_pixels, nest=False))


@pytest.mark.parametrize("nside", NSIDES_POW2 + NSIDES_OTHER)
def test_kernels_roundtrip(nside):
    """Test that the center of each pixel is in that pixel."""
    pixels = _make_inputs(nside)[0]
    for nest in ([True, False] if nside in NSIDES_POW2 else [False]):
        for units in UNITS:
            a, b = hpgeom.pixel_to_angle(nside, pixels, nest=nest, **units)
            np.testing.assert_array_equal(
                hpgeom.angle_to_pixel(nside, a, b, nest=nest, **units), pixels)
        xyz = hpgeom.pixel_to_vector(nside, pixels, nest=nest)
        np.testing.assert_array_equal(hpgeom.vector_to_pixel(nside, *xyz, nest=nest), pixels)


@pytest.mark.parametrize("index", [0, 1, 255, 256, 300])
def test_kernels_bad_values(index):
    """Test that one bad value anywhere in the input is found."""
    good = np.full(301, 1.0)
    for value in (np.nan, np.inf, -91.0, 91.0):
        bad = good.copy()
        bad[index] = value
        with pytest.raises(ValueError):
            hpgeom.angle_to_pixel(64, good, bad)
        with pytest.raises(ValueError):
            hpgeom.angle_to_pixel(64, bad, good, lonlat=False)
    for value in (np.nan, -np.inf):
        bad = good.copy()
        bad[index] = value
        with pytest.raises(ValueError):
            hpgeom.angle_to_pixel(64, bad, good)
        with pytest.raises(ValueError, match="must be finite and have non-zero length"):
            hpgeom.vector_to_pixel(64, good, bad, good)
    for value in (-1, 12*64**2):
        bad = np.ones(301, dtype=np.int64)
        bad[index] = value
        for func in (hpgeom.pixel_to_angle, hpgeom.pixel_to_vector, hpgeom.nest_to_ring,
                     hpgeom.ring_to_nest):
            with pytest.raises(ValueError, match="out of range"):
                func(64, bad)


@pytest.mark.thread_unsafe
def test_select_kernels(restore_kernels):
    """Test selecting the kernels."""
    assert KERNELS[0] == 'baseline'
    for kernels in KERNELS:
        _hpgeom._set_kernels(kernels)
        assert _hpgeom._get_kernels() == (kernels, KERNELS)
    _hpgeom._set_kernels(None)
    assert _hpgeom._get_kernels()[0] == KERNELS[-1]

    with pytest.raises(ValueError, match="not available"):
        _hpgeom._set_kernels('other')
    assert _hpgeom._get_kernels()[0] == KERNELS[-1]


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("kernels", [*KERNELS, '', 'other'])
def test_kernels_environment(kernels):
    """Test selecting the kernels with an environment variable."""
    process = subprocess.run(
        [sys.executable, '-c',
         'from hpgeom import _hpgeom; print(_hpgeom._get_kernels()[0])'],
        env={**os.environ, 'HPGEOM_KERNELS': kernels}, capture_output=True, text=True)
    if kernels == 'other':
        assert process.returncode != 0
        assert 'HPGEOM_KERNELS is set to "other"' in process.stderr
    else:
        assert process.stdout.strip() == (kernels or KERNELS[-1])
