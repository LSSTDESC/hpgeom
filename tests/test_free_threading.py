import os
import subprocess
import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import hpgeom


FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def _as_tuple(result):
    return result if isinstance(result, tuple) else (result,)


def _results_equal(a, b):
    a = _as_tuple(a)
    b = _as_tuple(b)
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.skipif(not FREE_THREADED, reason="Requires a free-threaded Python build")
def test_import_keeps_gil_disabled():
    """Importing hpgeom does not re-enable the GIL."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHON_GIL"}
    result = subprocess.run(
        [sys.executable, "-c", "import sys, hpgeom; print(sys._is_gil_enabled())"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False", result.stderr


@pytest.mark.parametrize("n_threads", [1, 4])
def test_concurrent_calls(n_threads):
    """Calls made concurrently from many Python threads match serial calls."""
    nside = 1024
    rng = np.random.default_rng(12345)
    lon = rng.uniform(0.0, 360.0, 40_000)
    lat = rng.uniform(-89.0, 89.0, 40_000)
    pix = rng.integers(0, hpgeom.nside_to_npixel(nside), 40_000)
    vec = hpgeom.angle_to_vector(lon, lat)

    calls = [
        lambda: hpgeom.angle_to_pixel(nside, lon, lat, n_threads=n_threads),
        lambda: hpgeom.pixel_to_angle(nside, pix, n_threads=n_threads),
        lambda: hpgeom.nest_to_ring(nside, pix, n_threads=n_threads),
        lambda: hpgeom.ring_to_nest(nside, pix, n_threads=n_threads),
        lambda: hpgeom.neighbors(nside, pix, n_threads=n_threads),
        lambda: hpgeom.boundaries(nside, pix[:10_000], step=2, n_threads=n_threads),
        lambda: hpgeom.vector_to_pixel(nside, vec[:, 0], vec[:, 1], vec[:, 2], n_threads=n_threads),
        lambda: hpgeom.pixel_to_vector(nside, pix, n_threads=n_threads),
        lambda: hpgeom.get_interpolation_weights(nside, lon, lat, n_threads=n_threads),
        lambda: hpgeom.max_pixel_radius(np.full(40_000, nside), n_threads=n_threads),
        lambda: hpgeom.query_circle(nside, 10.0, 20.0, 5.0),
        lambda: hpgeom.query_polygon(nside, [0.0, 10.0, 10.0, 0.0], [0.0, 0.0, 10.0, 10.0]),
    ]
    expected = [call() for call in calls]

    n_py_threads = 8
    barrier = threading.Barrier(n_py_threads, timeout=60)

    def work():
        barrier.wait()
        mismatches = []
        for _ in range(3):
            for index, call in enumerate(calls):
                if not _results_equal(call(), expected[index]):
                    mismatches.append(index)
        return mismatches

    with ThreadPoolExecutor(max_workers=n_py_threads) as pool:
        futures = [pool.submit(work) for _ in range(n_py_threads)]
        mismatches = [index for future in futures for index in future.result()]

    assert mismatches == []
