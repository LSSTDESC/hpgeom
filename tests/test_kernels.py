"""Tests that the results are exactly the same on all platforms and with all compilers.

This is also the case for all of the vectorized kernels, which are selected for the cpu when
hpgeom is imported, and for any arrangement of the input.
"""
import hashlib
import os
import re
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


def _run_vectors():
    """Run the conversions between angles and vectors."""
    _, angles, xyz = _make_inputs(1)
    vec = np.array(xyz).T
    # These would overflow or underflow if they were squared.
    vec[-3:] = [[2.0**600, -2.0**601, 2.0**599], [2.0**-700, 2.0**-699, 1.0], [0.0, 0.0, -1.0]]
    results = {}
    for units in UNITS:
        a, b = angles[(units['lonlat'], units.get('degrees', True))]
        key = tuple(units.values())
        results[('angle_to_vector', *key)] = hpgeom.angle_to_vector(a, b, **units)
        results[('vector_to_angle', *key)] = np.array(hpgeom.vector_to_angle(vec, **units))
    return results


def _run_scalar(nside):
    """Run the functions that do not use the kernels, except for the queries."""
    pixels, angles, _ = _make_inputs(nside, n=600)
    lon, lat = angles[(True, True)]
    results = {('max_pixel_radius',): np.atleast_1d(hpgeom.max_pixel_radius(nside))}
    for nest in ([True, False] if nside in NSIDES_POW2 else [False]):
        results[('boundaries', nest)] = np.array(
            hpgeom.boundaries(nside, pixels, step=2, nest=nest))
        pix, weights = hpgeom.get_interpolation_weights(nside, lon, lat, nest=nest)
        results[('interpolation pixels', nest)] = pix
        results[('interpolation weights', nest)] = weights
    return results


def _run_queries(shape, order, nest):
    """Run many queries, for shapes of 0.3 to 20 pixels, and concatenate the results."""
    nside = 2**order
    if not nest and order % 2 and shape in ('circle', 'convex polygon'):
        # The other shapes need a power of 2.
        nside += 1
    n = 200
    u = [_integers(n, 10 + seed).astype(np.float64)*2.0**-52 for seed in range(6)]
    lon = np.round(u[0]*360.0, 3)
    lat = np.round(u[1]*179.0 - 89.5, 3)
    lat[:20] = [90.0, -90.0]*10
    # Use some round numbers, so that there are pixel centers on the edges.
    lon[20:60] = np.round(lon[20:60]/22.5)*22.5
    lat[20:60] = np.round(lat[20:60]/15.0)*15.0
    size = np.minimum(60.0/nside*(0.3 + 20.0*u[2]**2), 40.0)
    frames = ['equatorial', 'galactic', 'ecliptic']
    results = []
    for i in range(n):
        kwargs = {'nest': nest, 'inclusive': bool(i % 2), 'fact': 2 if order > 26 else 4}
        if nest:
            kwargs['query_frame'] = frames[i % 3]
        if shape == 'circle':
            pix = hpgeom.query_circle(nside, lon[i], lat[i], size[i], **kwargs)
        elif shape == 'ellipse':
            pix = hpgeom.query_ellipse(nside, lon[i], lat[i], size[i], size[i]*(0.2 + 0.8*u[3][i]),
                                       360.0*u[4][i], **kwargs)
        elif shape == 'box':
            width = min(size[i]*(1.0 + abs(lat[i])/10.0), 350.0)
            lat0 = max(lat[i] - size[i], -90.0)
            pix = hpgeom.query_box(nside, lon[i], lon[i] + width, lat0,
                                   min(lat0 + size[i], 90.0), **kwargs)
        else:
            # Points around a circle, which are sorted by angle.
            cen = hpgeom.angle_to_vector(lon[i], lat[i])
            if abs(cen[2]) > 0.5:
                north = np.array([-cen[2], 0.0, cen[0]])
            else:
                north = np.array([cen[1], -cen[0], 0.0])
            north /= np.sqrt(north[0]**2 + north[1]**2 + north[2]**2)
            east = np.array([cen[1]*north[2] - cen[2]*north[1], cen[2]*north[0] - cen[0]*north[2],
                             cen[0]*north[1] - cen[1]*north[0]])
            radius = size[i]/60.0
            xy = [(1.0, 0.1), (0.3, 0.9), (-0.7, 0.6), (-0.9, -0.4), (0.2, -1.0)]
            if shape == 'non-convex polygon':
                xy[2] = (-0.1, 0.1)
            vec = np.array([cen + radius*(x*north + y*east) for x, y in xy])
            a, b = hpgeom.vector_to_angle(vec)
            pix = hpgeom.query_polygon(nside, a, b, **kwargs)
        results.append(pix)
    return np.concatenate([np.append(pix, -1) for pix in results])


def _hash(results):
    """Hash the integer and float results."""
    pixel_hash, float_hash = hashlib.md5(), hashlib.md5()
    for result in results:
        if result.dtype.kind == 'i':
            pixel_hash.update(result.astype('<i8').tobytes())
        else:
            # The bits of NaN are not always the same.
            float_hash.update(np.where(np.isnan(result), 0.0, result).astype('<f8').tobytes())
    return pixel_hash.hexdigest()[:12], float_hash.hexdigest()[:12]


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("kernels", KERNELS[1:])
@pytest.mark.parametrize("nside", NSIDES_POW2 + NSIDES_OTHER)
def test_kernels_identical(kernels, nside, restore_kernels):
    """Test that all kernels give exactly the same results."""
    _hpgeom._set_kernels('baseline')
    expected = {**_run_all(nside), **_run_vectors()}
    _hpgeom._set_kernels(kernels)
    assert _hpgeom._get_kernels()[0] == kernels
    for key, result in {**_run_all(nside), **_run_vectors()}.items():
        assert result.tobytes() == expected[key].tobytes(), key


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("kernels", KERNELS[1:])
@pytest.mark.parametrize("shape", ["circle", "ellipse", "box", "convex polygon"])
@pytest.mark.parametrize("order", [3, 10, 20, 26])
def test_query_kernels_identical(kernels, shape, order, restore_kernels):
    """Test that all kernels give exactly the same results for queries."""
    _hpgeom._set_kernels('baseline')
    expected = _run_queries(shape, order, True)
    _hpgeom._set_kernels(kernels)
    np.testing.assert_array_equal(_run_queries(shape, order, True), expected)


# These only need to be updated if the kernels are changed on purpose.
REFERENCE = {
    1: ('14a62db16584', 'ae2f4799c44e'),
    2: ('4674c74585f1', 'aaed50457f0a'),
    4: ('da3eabc79355', 'a61b2a2fdfe0'),
    1024: ('33c8c0fe33d5', '272d7d0c56a6'),
    131072: ('5b00d57f060d', '33130736ed07'),
    16777216: ('1fe00aaf5beb', '556f31dc46ea'),
    67108864: ('88e2c17532fe', '98fb4b4d429a'),
    268435456: ('1903c1bc2b2a', 'b5bde63b5f94'),
    536870912: ('3dac690532ac', 'cc60fc41c0e1'),
    3: ('9ad33bbbc388', 'c2c844511773'),
    5: ('f9d8f8019c6e', 'f2bd5dc3d85f'),
    100: ('017c4c268365', 'fc9d07a7bdf8'),
    12345: ('3724d046e936', 'db35cf710cc8'),
    1048577: ('54d3ed3c7efb', '868270cce563'),
    67108863: ('a42578a6b1dd', '2ae7789ba178'),
    268435459: ('6e425edd78cc', '661f51cf406c'),
    536870911: ('8bfd6c447cf7', '92b27fd8faa1'),
}


@pytest.mark.parametrize("nside", NSIDES_POW2 + NSIDES_OTHER)
def test_kernels_reference(nside):
    """Test that the results are exactly the same on all platforms."""
    assert _hash(_run_all(nside).values()) == REFERENCE[nside]


SCALAR_REFERENCE = {
    1: ('d2b54a65da5a', 'c171e30af1ad'),
    2: ('3a7c17278616', 'c9d93444b5df'),
    4: ('a5ef6922445c', '4c0ed319d1dd'),
    1024: ('e05a4a6954b4', '00d0fd2f6b7d'),
    131072: ('41e1631a74b7', 'd749aa545da6'),
    16777216: ('57ed05eb70a0', 'c96560204ac9'),
    67108864: ('4a29740168e4', '202bf9edcd18'),
    268435456: ('451b3330594f', 'ed50e60a2444'),
    536870912: ('5fc5a04b144d', 'dc2ecd0c757b'),
    3: ('cf813dcf3800', '87c709c8ec25'),
    5: ('d1a065f44a92', 'a4ddece7d0d9'),
    100: ('c61c64ec2ac6', '2671db79aa95'),
    12345: ('e15564f85a25', '50d9788c81a0'),
    1048577: ('0c811bde22a2', '8d5d536ac882'),
    67108863: ('2a92bef38297', 'abae89e3549e'),
    268435459: ('2df3e831f22b', '7af6cced4c86'),
    536870911: ('f32fba6c3f8c', '4c1af0f987e9'),
}


@pytest.mark.parametrize("nside", NSIDES_POW2 + NSIDES_OTHER)
def test_scalar_reference(nside):
    """Test that the other array functions are exactly the same on all platforms."""
    assert _hash(_run_scalar(nside).values()) == SCALAR_REFERENCE[nside]


def test_vectors_reference():
    """Test that conversions between angles and vectors are the same on all platforms."""
    assert _hash(_run_vectors().values())[1] == '181f98111ac1'


QUERY_REFERENCE = {
    ('circle', 3, True): '156a8e5a0d63',
    ('circle', 3, False): '58f34513ab30',
    ('circle', 10, True): '668029679b1e',
    ('circle', 10, False): 'd5d12d88070c',
    ('circle', 11, True): '4c621c2d1d9c',
    ('circle', 11, False): 'e6318b0e5b27',
    ('circle', 20, True): 'a12f4fb6c0eb',
    ('circle', 20, False): '01f18b53ad3d',
    ('circle', 26, True): '03206b728ee4',
    ('circle', 26, False): 'e0284411d58c',
    ('ellipse', 3, True): '20f3cf2435c8',
    ('ellipse', 3, False): '9b05c60d104d',
    ('ellipse', 10, True): 'b2b566659f96',
    ('ellipse', 10, False): '9d1fb9de750d',
    ('ellipse', 11, True): '521b4da62a48',
    ('ellipse', 11, False): '0980a5e84200',
    ('ellipse', 20, True): '15d427c72d07',
    ('ellipse', 20, False): '2e833dce7be1',
    ('ellipse', 26, True): '5284a53dae92',
    ('ellipse', 26, False): '80bbb222b8ba',
    ('box', 3, True): 'e59d1649a7be',
    ('box', 3, False): 'b3cdd4382015',
    ('box', 10, True): '45530dcebf3a',
    ('box', 10, False): '4f922ce257b2',
    ('box', 11, True): 'ac5a4e4b0520',
    ('box', 11, False): '3e80b4ef72d8',
    ('box', 20, True): 'f5c88821aa08',
    ('box', 20, False): 'c053e96384dc',
    ('box', 26, True): 'dfc627f9ef12',
    ('box', 26, False): '796c2e4e36e7',
    ('convex polygon', 3, True): '0517e35119c0',
    ('convex polygon', 3, False): 'b5ba8caa7886',
    ('convex polygon', 10, True): 'dd499c428c9c',
    ('convex polygon', 10, False): '725f9144f5d6',
    ('convex polygon', 11, True): '8a25b58ddcf2',
    ('convex polygon', 11, False): '7ee906bdd593',
    ('convex polygon', 20, True): '0c04a7e25a43',
    ('convex polygon', 20, False): 'a8093117a63e',
    ('convex polygon', 26, True): '1a464581808f',
    ('convex polygon', 26, False): 'ab337d9e546e',
    ('non-convex polygon', 3, True): '86735d9675ac',
    ('non-convex polygon', 3, False): '733436a240ff',
    ('non-convex polygon', 10, True): '3b89cc1c620e',
    ('non-convex polygon', 10, False): '783067fd9c90',
    ('non-convex polygon', 11, True): '064c802d9227',
    ('non-convex polygon', 11, False): '56abd1307f72',
    ('non-convex polygon', 20, True): '6eb6fbf074e8',
    ('non-convex polygon', 20, False): 'd581798a3999',
    ('non-convex polygon', 26, True): '63483927f993',
    ('non-convex polygon', 26, False): '7580bcc05c55',
}


@pytest.mark.parametrize("shape,order,nest", list(QUERY_REFERENCE))
def test_query_reference(shape, order, nest):
    """Test that the queries are exactly the same on all platforms."""
    assert _hash([_run_queries(shape, order, nest)])[0] == QUERY_REFERENCE[(shape, order, nest)]


def test_no_libm():
    """Test that functions which depend on the platform are not used in the C code."""
    source = os.path.join(os.path.dirname(__file__), '..', 'hpgeom')
    names = [name for name in os.listdir(source) if name.endswith(('.c', '.h'))]
    assert 'healpix_geom.c' in names
    for name in names:
        with open(os.path.join(source, name)) as f:
            code = re.sub(r'/\*.*?\*/|//[^\n]*|"(\\.|[^"\\])*"', '', f.read(), flags=re.S)
        used = re.findall(r'\b(?:a?sin|a?cos|a?tan|atan2|sincos|[sct][ioa][nsa]h|hypot|pow|exp|log|'
                          r'log2|log10|cbrt|fma)\(', code)
        assert not used, f'{name} uses {used}'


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


def test_vectors_arrangement():
    """Test that the vector conversions do not depend on how the values are arranged."""
    _, angles, xyz = _make_inputs(1, n=1200)
    lon, lat = angles[(True, True)]
    expected = hpgeom.angle_to_vector(lon, lat)
    for i in range(0, 1200, 7):
        np.testing.assert_array_equal(hpgeom.angle_to_vector(lon[i], lat[i]), expected[i])
    np.testing.assert_array_equal(hpgeom.angle_to_vector(lon[::-3], lat[::-3]), expected[::-3])
    np.testing.assert_array_equal(hpgeom.angle_to_vector(lon.tolist(), lat.tolist()), expected)
    np.testing.assert_array_equal(
        hpgeom.angle_to_vector(lon.reshape(30, 40), lat.reshape(30, 40)),
        expected.reshape(30, 40, 3).transpose(1, 0, 2))
    np.testing.assert_array_equal(hpgeom.angle_to_vector(lon, 10.0),
                                  hpgeom.angle_to_vector(lon, np.full(1200, 10.0)))
    assert hpgeom.angle_to_vector(lon[:0], lat[:0]).shape == (0, 3)

    vec = np.array(xyz).T
    expected = np.array(hpgeom.vector_to_angle(vec))
    for i in range(0, 1200, 7):
        np.testing.assert_array_equal(np.array(hpgeom.vector_to_angle(vec[i]))[:, 0],
                                      expected[:, i])
    np.testing.assert_array_equal(hpgeom.vector_to_angle(vec[::-3]), expected[:, ::-3])
    np.testing.assert_array_equal(hpgeom.vector_to_angle(np.asfortranarray(vec)), expected)


def test_vectors_special():
    """Test the vector conversions for special values."""
    theta, phi = hpgeom.vector_to_angle([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0],
                                         [0.0, -3.0, 0.0], [-1e-200, 0.0, 1.0],
                                         [3e200, 4e200, 0.0]], lonlat=False)
    assert np.isnan(theta[0])
    np.testing.assert_allclose(theta[1:], [0.0, np.pi, np.pi/2, 1e-200, np.pi/2], rtol=1e-15)
    np.testing.assert_allclose(phi, [0.0, 0.0, 0.0, 1.5*np.pi, np.pi, np.arctan(4/3)], rtol=1e-15)
    assert np.all(np.isnan(hpgeom.angle_to_vector(np.nan, 10.0)[:2]))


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
