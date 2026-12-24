import numpy as np
import pytest

try:
    import healpy as hp
    has_healpy = True
except ImportError:
    has_healpy = False

import hpgeom


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10])
def test_ring_to_nest_allpix(nside):
    """Test ring_to_nest for all pixels."""
    ring_pix = np.arange(12*nside*nside)

    nest_pix_hpgeom = hpgeom.ring_to_nest(nside, ring_pix)
    nest_pix_healpy = hp.ring2nest(nside, ring_pix)

    np.testing.assert_array_equal(nest_pix_hpgeom, nest_pix_healpy)


@pytest.mark.skipif(not has_healpy, reason="Skipping test without healpy")
@pytest.mark.parametrize("nside", [2**15, 2**20, 2**25])
def test_ring_to_nest_samplepix(nside):
    """Test ring_to_nest for sampled pixels."""
    np.random.seed(12345)

    ring_pix = np.random.randint(low=0, high=12*nside*nside - 1, size=1_000_000)

    nest_pix_hpgeom = hpgeom.ring_to_nest(nside, ring_pix)
    nest_pix_healpy = hp.ring2nest(nside, ring_pix)

    np.testing.assert_array_equal(nest_pix_hpgeom, nest_pix_healpy)


@pytest.mark.parametrize("size", [1_000, 10_000_001])
@pytest.mark.parametrize("n_threads", [2])
def test_ring_to_nest_threads(size, n_threads):
    """Test ring_to_nest multi-threaded."""
    nside = 2**15

    ring_pix = np.random.randint(low=0, high=12*nside*nside - 1, size=size, dtype=np.int64)

    nest_pix_single = hpgeom.ring_to_nest(nside, ring_pix, n_threads=1)
    nest_pix = hpgeom.ring_to_nest(nside, ring_pix, n_threads=n_threads)

    np.testing.assert_array_equal(nest_pix, nest_pix_single)


@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29])
@pytest.mark.parametrize("n_threads", [1, 2])
def test_ring_to_nest_scalar(nside, n_threads):
    """Test ring_to_nest for scalars."""
    np.random.seed(12345)

    ring_pix = np.random.randint(low=0, high=12*nside*nside-1, size=100, dtype=np.int64)
    nest_arr = hpgeom.ring_to_nest(nside, ring_pix, n_threads=n_threads)
    nest_scalar = hpgeom.ring_to_nest(nside, ring_pix[0], n_threads=n_threads)

    assert nest_scalar == nest_arr[0]
    assert not isinstance(nest_scalar, np.ndarray)

    nest_scalar2 = hpgeom.ring_to_nest(nside, int(ring_pix[0]), n_threads=n_threads)

    assert nest_scalar2 == nest_arr[0]
    assert not isinstance(nest_scalar2, np.ndarray)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_ring_to_nest_zerolength(n_threads):
    """Test ring_to_nest for zero-length."""
    pix = hpgeom.ring_to_nest(1024, [], n_threads=n_threads)

    assert len(pix) == 0


@pytest.mark.parametrize("nside", [2**0, 2**5, 2**10, 2**15, 2**20, 2**25, 2**29])
@pytest.mark.parametrize("n_threads", [1, 2])
def test_ring_to_nest_bad_pix(nside, n_threads):
    """Test ring_to_nest errors when given bad pixel"""

    with pytest.raises(ValueError, match=r"Pixel value .* out of range"):
        hpgeom.ring_to_nest(nside, np.full(20_000, -1), n_threads=n_threads)

    with pytest.raises(ValueError, match=r"Pixel value .* out of range"):
        hpgeom.ring_to_nest(nside, np.full(20_000, 12*nside*nside), n_threads=n_threads)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_ring_to_nest_bad_nside(n_threads):
    """test ring_to_nest errors when given a bad nside."""

    with pytest.raises(ValueError, match=r"nside .* must be positive"):
        hpgeom.ring_to_nest(-10, np.full(20_000, 100), n_threads=n_threads)

    with pytest.raises(ValueError, match=r"nside .* must be power of 2"):
        hpgeom.ring_to_nest(1020, np.full(20_000, 100), n_threads=n_threads)


@pytest.mark.parametrize("nside", [2**25, 2**26, 2**27, 2**28, 2**29])
def test_ring_pixels_ring_edges(nside):
    """Test the first and last pixels of polar-cap rings for large nside."""
    rng = np.random.default_rng(12345)
    ring = np.unique(rng.integers(1, nside, 10_000))

    first = 2*ring*(ring - 1)
    last = 2*ring*(ring + 1) - 1

    # The rings have 4*ring pixels, starting half a pixel from phi=0.
    phi_first = 0.25*np.pi/ring
    phi_last = 2*np.pi - phi_first

    npixel = hpgeom.nside_to_npixel(nside)

    for pixels, phi in [(first, phi_first), (last, phi_last),
                        (npixel - 1 - last, phi_first), (npixel - 1 - first, phi_last)]:
        np.testing.assert_array_equal(
            hpgeom.nest_to_ring(nside, hpgeom.ring_to_nest(nside, pixels)),
            pixels,
        )
        _, phi_pix = hpgeom.pixel_to_angle(nside, pixels, nest=False, lonlat=False)
        np.testing.assert_allclose(phi_pix, phi, rtol=1e-14)
