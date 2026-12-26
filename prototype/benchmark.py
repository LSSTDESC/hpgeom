"""Benchmark the hpgeom array functions and queries, and compare builds.

This only uses the public functions, so it can be run on any version of hpgeom. To compare the
optimization and optimization_vectorized branches on x86-64 linux, first build them:

    repo=git+https://github.com/LSSTDESC/hpgeom
    pip install --no-deps --no-cache-dir --target builds/optimization $repo@optimization
    CFLAGS="-O2 -fPIC -ffp-contract=off -march=x86-64-v3" \\
        pip install --no-deps --no-cache-dir --target builds/avx2 $repo@optimization_vectorized
    CFLAGS="-O2 -fPIC -ffp-contract=off -march=x86-64-v4 -mprefer-vector-width=512" \\
        pip install --no-deps --no-cache-dir --target builds/avx512 $repo@optimization_vectorized

CFLAGS must include -O2 because it replaces the default flags. The avx512 build will crash on
CPUs without AVX-512 (e.g. AMD Milan). Then run each build, on the same node, and compare:

    PYTHONPATH=builds/optimization python benchmark.py -o optimization.json
    PYTHONPATH=builds/avx2 python benchmark.py -o avx2.json
    python benchmark.py --compare optimization.json avx2.json

To only compare the sort used for ring-ordered queries with the numpy sort, use --only Sorting.
This needs the optimization branch or later: before that the queries already used the numpy sort,
and nest_to_ring() had an overhead that makes the comparison misleading.

Times are the fastest of several repeats, in one thread unless noted. Use --threads to also
time multiple threads, e.g. --threads 1,8,32. Run on an otherwise idle node if possible.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import platform
import re
import time
import warnings

import numpy as np

NSIDE = 4096
N_SMALL_QUERIES = 100
SORT_GROUP = f'Sorting ring queries, nside {NSIDE}'
SORT_WIDTHS = (0.3, 1, 3, 10, 30)


def get_info(label):
    """Describe the hpgeom build and the machine."""
    import hpgeom
    from hpgeom import _hpgeom

    with open(_hpgeom.__file__, 'rb') as f:
        vectorized = b'vec_nest_to_vector' in f.read()

    model, flags = platform.processor() or platform.machine(), ''
    if os.path.exists('/proc/cpuinfo'):
        with open('/proc/cpuinfo') as f:
            cpuinfo = f.read()
        if match := re.search(r'model name\s*:\s*(.*)', cpuinfo):
            model = match.group(1)
        if match := re.search(r'(?:flags|Features)\s*:\s*(.*)', cpuinfo):
            flags = match.group(1).split()
        flags = ' '.join(f for f in ('fma', 'avx2', 'avx512f', 'avx512dq') if f in flags)

    return {
        'label': label,
        'hpgeom': getattr(hpgeom, '__version__', 'unknown'),
        'path': os.path.dirname(hpgeom.__file__),
        'vectorized kernels': 'compiled in' if vectorized else 'not compiled in',
        'cpu': model,
        'cpu supports': flags or 'unknown',
        'python': platform.python_version(),
        'numpy': np.__version__,
    }


def make_benchmarks(size, thread_counts):
    """Make a dictionary of (group, name): (function, number of calls in function)."""
    import hpgeom

    benchmarks = {}
    rng = np.random.default_rng(12345)

    def add(group, name, func, n_call=1):
        benchmarks[(group, name)] = (func, n_call)

    # The inputs are rounded so that they do not depend on the math libraries.
    def make_points(n):
        lon = np.round(rng.uniform(0, 360, n), 10)
        lat = np.round(np.rad2deg(np.arcsin(rng.uniform(-1, 1, n))), 10)
        phi, sin_lat, cos_lat = np.deg2rad(lon), np.sin(np.deg2rad(lat)), np.cos(np.deg2rad(lat))
        xyz = [np.round(v, 12) for v in (cos_lat*np.cos(phi), cos_lat*np.sin(phi), sin_lat)]
        return lon, lat, xyz, rng.integers(0, 12*NSIDE**2, n)

    def conversions(lon, lat, xyz, pix, nest, **kw):
        return {
            'angle_to_pixel': lambda: hpgeom.angle_to_pixel(NSIDE, lon, lat, nest=nest, **kw),
            'pixel_to_angle': lambda: hpgeom.pixel_to_angle(NSIDE, pix, nest=nest, **kw),
            'vector_to_pixel': lambda: hpgeom.vector_to_pixel(NSIDE, *xyz, nest=nest, **kw),
            'pixel_to_vector': lambda: hpgeom.pixel_to_vector(NSIDE, pix, nest=nest, **kw),
        }

    points = make_points(size)
    lon, lat, _, pix = points
    group = f'Array functions, {size:,} elements'
    for order, nest in (('nest', True), ('ring', False)):
        for name, func in conversions(*points, nest).items():
            add(group, f'{name}, {order}', func)
        add(group, f'neighbors, {order}', lambda nest=nest: hpgeom.neighbors(NSIDE, pix, nest=nest))
        add(group, f'get_interpolation_weights, {order}',
            lambda nest=nest: hpgeom.get_interpolation_weights(NSIDE, lon, lat, nest=nest))
    add(group, 'nest_to_ring', lambda: hpgeom.nest_to_ring(NSIDE, pix))
    add(group, 'ring_to_nest', lambda: hpgeom.ring_to_nest(NSIDE, pix))

    points_small = make_points(1000)
    for order, nest in (('nest', True), ('ring', False)):
        for name, func in conversions(*points_small, nest).items():
            add('Array functions, 1,000 elements', f'{name}, {order}', func)

    # Shapes for polygons: rectangle, regular polygon, and star.
    def rectangle(a, b, w):
        return [a, a + w, a + w, a], [b, b, b + w, b + w]

    def arrow(a, b, w):
        return [a, a + w, a + w/3, a + w, a], [b, b, b + w/2, b + w, b + w]

    def star(n_vertex, inner, outer):
        t = np.linspace(0, 2*np.pi, n_vertex, endpoint=False)
        r = np.where(np.arange(n_vertex) % 2, inner, outer)
        return np.round(45 + r*np.cos(t), 10), np.round(20 + r*np.sin(t), 10)

    group = f'Large queries, nside {NSIDE}'
    for order, nest in (('nest', True), ('ring', False)):
        for inclusive in (False, True):
            kw = {'nest': nest, 'inclusive': inclusive}
            suffix = order + (', inclusive' if inclusive else '')
            add(group, f'circle, radius 10 deg, {suffix}',
                lambda kw=kw: hpgeom.query_circle(NSIDE, 10, 5, 10, **kw))
            add(group, f'ellipse, 5 x 3 deg, {suffix}',
                lambda kw=kw: hpgeom.query_ellipse(NSIDE, 10, 5, 5, 3, 30, **kw))
            add(group, f'box, 10 x 10 deg, {suffix}',
                lambda kw=kw: hpgeom.query_box(NSIDE, 10, 20, 5, 15, **kw))
            add(group, f'convex polygon, 10 deg, {suffix}',
                lambda kw=kw: hpgeom.query_polygon(NSIDE, *rectangle(10, 5, 10), **kw))
            add(group, f'non-convex polygon, 10 deg, {suffix}',
                lambda kw=kw: hpgeom.query_polygon(NSIDE, *arrow(10, 5, 10), **kw))

    group = 'Polygons with many vertices, radius 5 deg, nest'
    for name, nside, vertices in (
        ('convex, 64 vertices', 4096, star(64, 5, 5)),
        ('convex, 512 vertices', 4096, star(512, 5, 5)),
        ('non-convex, 40 vertices', 4096, star(40, 3, 5)),
        ('non-convex, 2,000 vertices', 1024, star(2000, 4.9, 5)),
        ('non-convex, 10,000 vertices', 1024, star(10000, 4.99, 5)),
    ):
        add(group, f'{name}, nside {nside}',
            lambda n=nside, v=vertices: hpgeom.query_polygon(n, *v))

    centers = list(zip(np.round(rng.uniform(5, 300, N_SMALL_QUERIES), 6).tolist(),
                       np.round(rng.uniform(-75, 70, N_SMALL_QUERIES), 6).tolist()))

    def repeat(func):
        return lambda: np.concatenate([func(a, b) for a, b in centers])

    for nside in (128, 4096, 2**17):
        group = f'Small queries, about 2 pixels across, nside {nside} (per query)'
        width = 2*58.6/nside
        for order, nest in (('nest', True), ('ring', False)):
            for inclusive in (False, True):
                kw = {'nest': nest, 'inclusive': inclusive}
                suffix = order + (', inclusive' if inclusive else '')
                for name, func in {
                    'circle': lambda a, b, n=nside, w=width, kw=kw:
                        hpgeom.query_circle(n, a, b, w, **kw),
                    'ellipse': lambda a, b, n=nside, w=width, kw=kw:
                        hpgeom.query_ellipse(n, a, b, w, w/2, 20, **kw),
                    'box': lambda a, b, n=nside, w=width, kw=kw:
                        hpgeom.query_box(n, a, a + w, b, b + w, **kw),
                    'convex polygon': lambda a, b, n=nside, w=width, kw=kw:
                        hpgeom.query_polygon(n, *rectangle(a, b, w), **kw),
                    'non-convex polygon': lambda a, b, n=nside, w=width, kw=kw:
                        hpgeom.query_polygon(n, *arrow(a, b, w), **kw),
                }.items():
                    add(group, f'{name}, {suffix}', repeat(func), N_SMALL_QUERIES)

    # Large ring-ordered boxes, ellipses and non-convex polygons are nest queries that are
    # converted to ring and sorted. Compare them to the same steps using the numpy sort.
    for width in SORT_WIDTHS:
        box = (NSIDE, 10, 10 + width, 5, 5 + width)
        nest_pix = hpgeom.query_box(*box)
        ring_pix = hpgeom.nest_to_ring(NSIDE, nest_pix)

        def query_with_numpy_sort(box=box):
            pix = hpgeom.nest_to_ring(NSIDE, hpgeom.query_box(*box))
            pix.sort()
            return pix

        for name, func in {
            'ring query': lambda box=box: hpgeom.query_box(*box, nest=False),
            'ring query using numpy sort': query_with_numpy_sort,
            'nest query': lambda box=box: hpgeom.query_box(*box),
            'nest_to_ring': lambda pix=nest_pix: hpgeom.nest_to_ring(NSIDE, pix),
            'numpy sort': lambda pix=ring_pix: np.sort(pix),
        }.items():
            add(SORT_GROUP, f'box, {width} deg: {name}', func)

    def run_queries(func, n_threads, n_query=32):
        def run():
            with ThreadPoolExecutor(n_threads) as executor:
                return np.concatenate(list(executor.map(func, range(n_query))))
        return run

    for n_threads in thread_counts:
        group = f'Threads: {n_threads}'
        for name, func in conversions(*points, True, n_threads=n_threads).items():
            add(group, f'{name}, nest, {size:,} elements', func)
        for name, func in {
            'circle, radius 10 deg, nest': lambda i: hpgeom.query_circle(NSIDE, 10 + i, 5, 10),
            'box, 20 x 20 deg, ring':
                lambda i: hpgeom.query_box(NSIDE, 10 + i, 30 + i, -10, 10, nest=False),
        }.items():
            add(group, f'32 queries: {name}', run_queries(func, n_threads))

    return benchmarks


def run_benchmark(func, n_call, min_time):
    """Return the fastest and median time per call, and a hash of the output."""
    out = func()
    arrays = out if isinstance(out, tuple) else (out,)
    md5 = hashlib.md5()
    for array in arrays:
        md5.update(np.ascontiguousarray(array).tobytes())
    del out, arrays

    start = time.perf_counter()
    func()
    n_repeat = max(1, int(0.002/max(time.perf_counter() - start, 1e-7)))

    times = []
    end = time.perf_counter() + min_time
    while len(times) < 5 or time.perf_counter() < end:
        start = time.perf_counter()
        for _ in range(n_repeat):
            func()
        times.append((time.perf_counter() - start)/n_repeat/n_call)

    return min(times), float(np.median(times)), md5.hexdigest()


def format_time(seconds):
    for scale, unit in ((1, 's'), (1e-3, 'ms'), (1e-6, 'us')):
        if seconds >= scale:
            return f'{seconds/scale:.3g} {unit}' if seconds < 100*scale \
                else f'{seconds/scale:.0f} {unit}'
    return f'{seconds*1e9:.0f} ns'


def print_sort_summary(run):
    """Estimate the time of the sort in hpgeom, and compare it to the numpy sort."""
    def get(width, name):
        return run['results'][f'{SORT_GROUP}|box, {width} deg: {name}']['best']

    print(f'\nSort summary for {run["info"]["label"]}. The hpgeom sort is estimated from ring '
          'query - nest query - nest_to_ring.\n')
    print('|Box|hpgeom sort|numpy sort|Ring query|Ring query using numpy sort|Ratio|')
    print('|---|---:|---:|---:|---:|---:|')
    for width in SORT_WIDTHS:
        try:
            query, numpy_query, nest, convert, numpy_sort = (get(width, name) for name in (
                'ring query', 'ring query using numpy sort', 'nest query', 'nest_to_ring',
                'numpy sort'))
        except KeyError:
            continue
        print(f'|{width} deg|{format_time(max(query - nest - convert, 0))}|'
              f'{format_time(numpy_sort)}|{format_time(query)}|{format_time(numpy_query)}|'
              f'{query/numpy_query:.2f}|')
    print('\nA ratio above 1 means that the query would be faster with the numpy sort. This is not '
          'meaningful for version 1.8.0 or earlier.')


def compare(filenames):
    """Print markdown tables comparing each file to the first one."""
    runs = []
    for filename in filenames:
        with open(filename) as f:
            runs.append(json.load(f))

    for i, run in enumerate(runs):
        print(f'**{run["info"]["label"]}**' + (' (reference)' if i == 0 else ''))
        for key, value in run['info'].items():
            if key != 'label':
                print(f'- {key}: {value}')
        print()
    if len({run['info']['cpu'] for run in runs}) > 1:
        print('WARNING: these were run on different CPUs.\n')

    labels = [run['info']['label'] for run in runs]
    last_group = None
    for key, reference in runs[0]['results'].items():
        group, name = key.split('|')
        if group != last_group:
            print(f'\n### {group}\n')
            print('| |' + '|'.join(labels) + '|'
                  + '|'.join(f'{label} speedup' for label in labels[1:]) + '|Output|')
            print('|---|' + '---:|'*(2*len(labels) - 1) + '---|')
            last_group = group
        results = [run['results'].get(key) for run in runs]
        cells = [format_time(r['best']) if r else '-' for r in results]
        cells += [f'{reference["best"]/r["best"]:.2f}x' if r else '-' for r in results[1:]]
        same = all(r['hash'] == reference['hash'] for r in results if r)
        print(f'|{name}|' + '|'.join(cells) + f'|{"same" if same else "differs"}|')

    for run in runs:
        if any(key.startswith(SORT_GROUP) for key in run['results']):
            print_sort_summary(run)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('-o', '--output', help='JSON file for the results.')
    parser.add_argument('--label', help='Name of this build (default: name of output file).')
    parser.add_argument('--size', type=int, default=1_000_000, help='Size of the large arrays.')
    parser.add_argument('--threads', default='', help='Numbers of threads, e.g. 1,8,32.')
    parser.add_argument('--only', default='', help='Only run names matching this regex.')
    parser.add_argument('--min-time', type=float, default=0.2,
                        help='Minimum time for each benchmark (seconds).')
    parser.add_argument('--compare', nargs='+', metavar='FILE', help='Compare saved results.')
    args = parser.parse_args()

    if args.compare:
        compare(args.compare)
        return

    label = args.label
    if label is None:
        label = os.path.splitext(os.path.basename(args.output))[0] if args.output else 'hpgeom'
    info = get_info(label)
    for key, value in info.items():
        print(f'{key}: {value}')

    # Older versions warn about some polygons.
    warnings.simplefilter('ignore')

    thread_counts = [int(t) for t in args.threads.split(',') if t]
    results = {}
    last_group = None
    for (group, name), (func, n_call) in make_benchmarks(args.size, thread_counts).items():
        if not re.search(args.only, f'{group}|{name}'):
            continue
        if group != last_group:
            print(f'\n{group}')
            last_group = group
        best, median, md5 = run_benchmark(func, n_call, args.min_time)
        results[f'{group}|{name}'] = {'best': best, 'median': median, 'hash': md5}
        print(f'  {name:50s} {format_time(best):>9s}  (median {format_time(median)})', flush=True)

    run = {'info': info, 'results': results}
    if any(key.startswith(SORT_GROUP) for key in results):
        print_sort_summary(run)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(run, f, indent=1)


if __name__ == '__main__':
    main()
