import numpy as np

from ._hpgeom import (
    angle_to_pixel,
    pixel_to_angle,
    query_circle,
    query_polygon,
    query_ellipse,
    query_box,
    nest_to_ring,
    ring_to_nest,
    vector_to_pixel,
    pixel_to_vector,
    boundaries,
    neighbors,
    max_pixel_radius,
    get_interpolation_weights,
    pixel_ranges_to_pixels,
    _thetaphi_to_vector,
    _vector_to_thetaphi,
)

__all__ = [
    'thetaphi_to_lonlat',
    'lonlat_to_thetaphi',
    'angle_to_pixel',
    'pixel_to_angle',
    'query_circle',
    'query_circle_vec',
    'query_polygon',
    'query_polygon_vec',
    'query_ellipse',
    'query_box',
    'lonlat_to_thetaphi',
    'nest_to_ring',
    'ring_to_nest',
    'nside_to_npixel',
    'npixel_to_nside',
    'nside_to_pixel_area',
    'nside_to_resolution',
    'nside_to_order',
    'order_to_nside',
    'angle_to_vector',
    'vector_to_angle',
    'vector_to_pixel',
    'pixel_to_vector',
    'boundaries',
    'neighbors',
    'max_pixel_radius',
    'get_interpolation_weights',
    'pixel_ranges_to_pixels',
    'reorder',
    'upgrade_pixels',
    'upgrade_pixel_ranges',
    'pixel_ranges_union',
    'pixel_ranges_intersection',
    'UNSEEN',
]

UNSEEN = -1.6375e+30
max_nside = 1 << 29


def lonlat_to_thetaphi(lon, lat, degrees=True):
    """Convert longitude/latitude to theta/phi.

    Parameters
    ----------
    lon, lat : `float` or `np.ndarray` (N,)
        Longitude/latitude.
    degrees : `bool`, optional
        If True, longitude and latitude will be in degrees.

    Returns
    -------
    theta, phi : `float` or `np.ndarray` (N,)
        Co-latitude (theta) and longitude (phi) in radians.
    """
    lon = np.asarray(lon)
    lat = np.asarray(lat)

    if degrees:
        lon_ = np.deg2rad(lon % 360.)
        lat_ = np.deg2rad(lat)
    else:
        lon_ = lon % (2.*np.pi)
        lat_ = lat

    if np.any((lat_ < -np.pi/2.) | (lat_ > np.pi/2.)):
        raise ValueError("Latitude out of range.")

    theta = np.pi/2. - lat_
    phi = lon_

    return theta, phi


def thetaphi_to_lonlat(theta, phi, degrees=True):
    """Convert theta/phi to longitude/latitude.

    Parameters
    ----------
    theta, phi : `float` or `np.ndarray` (N,)
        Co-latitude (theta) and longitude (phi) in radians.
    degrees : `bool`, optional
        If True, longitude and latitude will be in degrees.

    Returns
    -------
    lon, lat : `float` or `np.ndarray` (N,)
        Longitude/latitude.
    """
    lon = phi if np.isscalar(phi) else np.asarray(phi)
    lat = -(np.asarray(theta) - np.pi/2.)
    if (degrees):
        lon = np.rad2deg(lon)
        lat = np.rad2deg(lat)

    return lon, lat


def query_circle_vec(nside, vec, radius, inclusive=False, fact=4, nest=True):
    """Returns pixels whose centers lie within the circle defined by vec
    and radius (in radians) if inclusive is False, or which overlap with
    this circle (if inclusive is True).

    Parameters
    ----------
    nside : `int`
        HEALPix nside. Must be power of 2 for nest ordering.
    vec : iterable with 3 elements, `float`
        The coordinates of the unit vector defining the circle center.
    radius : `float`
        The radius (in radians) of the circle.
    inclusive : `bool`, optional
        If False, return the exact set of pixels whose pixel centers lie
        within the circle. If True, return all pixels that overlap with
        the disk. This is an approximation and may return a few extra
        pixels.
    fact : `int`, optional
        Only used when inclusive=True. The overlap test is performed at
        a resolution fact*nside. For nest ordering, fact must be a power
        of 2, and nside*fact must always be <= 2**29.  For ring ordering
        fact may be any positive integer.
    nest : `bool`, optional
        If True, use nest ordering.

    Returns
    -------
    pixels : `np.ndarray` (N,)
        Array of pixels (`np.int64`) which cover the circle.
    """
    if len(vec) != 3:
        raise ValueError("vec must be 3 elements.")

    theta, phi = vector_to_angle(vec, lonlat=False)

    return query_circle(
        nside,
        theta[0],
        phi[0],
        radius,
        inclusive=inclusive,
        fact=fact,
        nest=nest,
        lonlat=False,
    )


def query_polygon_vec(
    nside,
    vertices,
    inclusive=False,
    fact=4,
    nest=True,
    query_frame="equatorial",
    pixel_frame="equatorial",
    return_pixel_ranges=False,
):
    """
    Returns pixels whose centers lie within the simple polygon defined
    by vertices (if inclusive is False), or which overlap with the polygon
    (if inclusive is True).

    Parameters
    ----------
    nside : `int`
        HEALPix nside. Must be power of 2 for nest ordering.
    vertices : `np.ndarray` (N, 3)
        Vertex array containing the vertices of the polygon.
    inclusive : `bool`, optional
        If False, return the exact set of pixels whose pixel centers lie
        within the polygon; if True, return all pixels that overlap with the polygon,
        and maybe a few more.
    fact : `int`, optional
        Only used when inclusive=True. The overlapping test will be done at
        the resolution fact*nside. For NESTED ordering, fact must be a power of 2, less than 2**30,
        else it can be any positive integer.
    nest: `bool`, optional
        Use nest ordering scheme?
    query_frame : `str`, optional
        Coordinate frame for the query. May be ``equatorial``/``icrs``/``c``
        or ``galactic``/``g`` or ``ecliptic``/``barycentricmeanecliptic``/``e``.
    pixel_frame : `str`, optional
        Coordinate frame for the output pixels. Same options as query_frame.
    return_pixel_ranges : `bool`, optional
        Return an array of pixel ranges instead of a list of pixels.
        The ranges will be sorted, and each range is of the form [lo, high).
        This option is only compatible with nest ordering.

    Raises
    ------
    ValueError
        If vertices are out of range.
    RuntimeError
        If polygon does not have at least 3 vertices, or polygon is not simple (edges cross),
        or polygon is non-convex and nside is not a power of 2, or there is an internal error.

    Notes
    -----
    Polygon edges are great circles. Polygons may be non-convex (but must be
    simple/non-crossing). Non-convex polygons are always computed with nest
    ordering, and if ring ordering is specified a ResourceWarning will be
    emitted. The interior of a polygon is the smaller of the two bounded
    regions so the vertex ordering does not matter.
    This method is more efficient with nest ordering.
    For inclusive=True, the algorithm may return some pixels which do not overlap
    with the polygon. Higher fact values result in fewer false positives at the
    expense of increased run time.
    """
    theta, phi = vector_to_angle(vertices, lonlat=False)

    return query_polygon(
        nside,
        theta,
        phi,
        inclusive=inclusive,
        fact=fact,
        nest=nest,
        lonlat=False,
        query_frame=query_frame,
        pixel_frame=pixel_frame,
        return_pixel_ranges=return_pixel_ranges,
    )


def _to_int64(value, message):
    """Convert to 64-bit integers, which also avoids overflows of smaller types.

    Parameters
    ----------
    value : `int` or `np.ndarray` (N,) or `list` [`int`]
        Value(s) to convert; these must be within the range of 64-bit integers.
    message : `str`
        Message to raise if any values are not integers.

    Returns
    -------
    value : `np.ndarray`
        Array with the dimensions of the input, with 0 dimensions for a scalar.

    Raises
    ------
    ValueError if any values are not integers.
    """
    value = np.asarray(value)
    value_int = value.astype(np.int64)
    if np.any(value_int != value):
        raise ValueError(message)
    return value_int


def nside_to_npixel(nside):
    """Return the number of pixels given an nside.

    Parameters
    ----------
    nside : `int` or `np.ndarray` (N,) or `list` [`int`]
        HEALPix nside.

    Returns
    -------
    npixel : `int` or `np.ndarray` (N,)
        Number of pixels associated with that nside.
    """
    _nside = np.asarray(nside)
    if not np.all((_nside >= 0) & (_nside <= max_nside)):
        raise ValueError("Illegal nside value (must be 0 <= nside <= 2**29)")
    _nside = _to_int64(_nside, "Illegal nside value (must be an integer)")

    npixel = 12*_nside*_nside
    return int(npixel) if isinstance(nside, int) else npixel


def npixel_to_nside(npixel):
    """Return the nside given a number of pixels.

    Parameters
    ----------
    npixel : `int` or `np.ndarray` (N,) or `list` [`int`]
        Number of pixels.

    Returns
    -------
    nside : `int` or `np.ndarray` (N,)
        HEALPix nside associated with that number of pixels.
    """
    _npixel = np.asarray(npixel)
    if not np.all(_npixel > 0):
        raise ValueError("Illegal npixel (must be positive)")
    nside = np.round(np.sqrt(_npixel/12.0)).astype(np.int64)

    # This is checked with integers because large values are not exact as floats.
    if np.any(12*nside*nside != _npixel):
        raise ValueError("Illegal npixel (it must be 12*nside*nside)")

    return int(nside) if np.ndim(nside) == 0 else nside


def nside_to_pixel_area(nside, degrees=True):
    """Return the pixel area given an nside in square degrees or square radians.

    Parameters
    ----------
    nside : `int` or `np.ndarray` (N,) or `list` [`int`]
        HEALPix nside parameter.
    degrees : `bool`, optional
        Return area in square degrees? Otherwise square radians.

    Returns
    -------
    pixel_area : `float` or `np.ndarray` (N,)
        Pixel area in square degrees or square radians.
    """
    pixel_area = 4*np.pi/nside_to_npixel(nside)

    if degrees:
        value = np.rad2deg(np.rad2deg(pixel_area))
    else:
        value = pixel_area

    return value


def nside_to_resolution(nside, units='degrees'):
    """Return the approximate resolution (pixel size in radians, arcseconds, arcminutes,
    or degrees) given an nside.

    Resolution is just the square root of the pixel area, which is an approximation
    given the varying pixel shapes.

    Parameters
    ----------
    nside : `int` or `np.ndarray` (N,) or `list` [`int`]
        HEALPix nside parameter.
    units : `str`, optional
        Units to return.  Valid options are ``radians``, ``degrees``, ``arcminutes``,
        ``arcseconds``.

    Returns
    -------
    resolution : `float` or `np.ndarray` (N,)
        Approximate pixel size in specified units.
    """
    resolution = np.sqrt(nside_to_pixel_area(nside, degrees=False))

    if units == 'radians':
        value = resolution
    elif units == 'degrees':
        value = np.rad2deg(resolution)
    elif units == 'arcminutes':
        value = np.rad2deg(resolution)*60.
    elif units == 'arcseconds':
        value = np.rad2deg(resolution)*60.*60.
    else:
        raise ValueError("Invalid units.  Must be radians, degrees, arcminutes, or arcseconds.")

    return value


def nside_to_order(nside):
    """Return the resolution order for a given nside.

    Parameters
    ----------
    nside : `int` or `np.ndarray` (N,) or `list` [`int`]
        HEALPix nside parameter.

    Returns
    -------
    order : `int` or `np.ndarray` (N,)
        Order corresponding to given nside, such that nside = 2**order.

    Raises
    ------
    ValueError if nside is not valid (must be power of 2 and less than 2**30).
    """
    _nside = np.atleast_1d(nside)
    if np.any((_nside <= 0) | (_nside > max_nside) | ((_nside & (_nside - 1)) != 0)):
        raise ValueError("nside must be postive power of 2, and less than 2**30")

    if (hasattr(nside, '__len__')):
        return np.round(np.log2(nside)).astype(np.int64)
    else:
        return int(np.round(np.log2(nside)))


def order_to_nside(order):
    """Return the nside for a given order.

    Parameters
    ----------
    order : `int` or `np.ndarray` (N,) or `list` [`int`]
        Resolution order.  Will raise ValueError if order is not valid
        (must be 0 to 29 inclusive).

    Returns
    -------
    nside : `int` or `np.ndarray` (N,)
        HEALPix nside corresponding to given order, such that nside = 2**order.
    """
    message = "Order must be integer, 0<=order<=29."
    _order = np.asarray(order)
    if not np.all((_order >= 0) & (_order <= 29)):
        raise ValueError(message)

    nside = 2**_to_int64(_order, message)
    return int(nside) if isinstance(order, int) else nside


def _check_theta_phi(theta, phi):
    """Check that theta/phi are valid; phi may be outside of 0 to 2*pi.

    Parameters
    ----------
    theta : `float` or `np.ndarray` (N,)
        Co-latitude in radians.
    phi : `float` or `np.ndarray` (N,)
        Longitude in radians.

    Raises
    ------
    ValueError if theta or phi is invalid.
    """
    _theta = np.atleast_1d(theta)
    if np.any((_theta < 0.0) | (_theta > np.pi)):
        raise ValueError("Co-latitude (theta) out of range.")
    if np.any(np.isinf(phi)):
        raise ValueError("Longitude (phi) is not finite.")


def angle_to_vector(a, b, lonlat=True, degrees=True):
    """Convert angles to cartesion (x, y, z) unit vectors.

    Parameters
    ----------
    a, b : `float` or `np.ndarray` (N,)
        Longitude/latitude (if lonlat=True) or Co-latitude(theta)/longitude(phi)
        (if lonlat=False). Longitude/latitude will be in degrees if degrees=True
        and in radians if degrees=False. Theta/phi are always in radians.
    lonlat : `bool`, optional
        Use longitude/latitude instead of co-latitude/longitude (radians).
    degrees : `bool`, optional
        If lonlat is True then this sets if the units are degrees or
        radians.

    Returns
    -------
    vec : `np.ndarray` (N, 3) or (3,)
        If a, b are vectors, returns a 2D array with dimensions (N, 3) with
        one vector per row.  If not vectors, a 1D array with dimensions (3,).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if lonlat:
        theta, phi = lonlat_to_thetaphi(a, b, degrees=degrees)
    else:
        _check_theta_phi(a, b)
        theta = a
        phi = b

    theta, phi = np.broadcast_arrays(theta, phi)
    # The numpy trigonometric functions are not the same on all platforms.
    vec = _thetaphi_to_vector(theta.ravel(), phi.ravel())
    return vec.reshape((3, *theta.shape)).transpose()


def vector_to_angle(vec, lonlat=True, degrees=True):
    """Convert cartesian (x, y, z) vectors to angles.

    Parameters
    ----------
    vec : `np.ndarray` (3,) or (N, 3)
        The vectors to convert to angles.
    lonlat : `bool`, optional
        Use longitude/latitude for a, b instead of co-latitude/longitude.
    degrees : `bool`, optional
        If lonlat=True then this sets if the units are degrees or radians.

    Returns
    -------
    a, b : `float` or `np.ndarray` (N,)
        Longitude/latitude (if lonlat=True) or Co-latitude(theta)/longitude(phi)
        (if lonlat=False). Longitude/latitude will be in degrees if degrees=True
        and in radians if degrees=False. Theta/phi are always in radians.
    """
    # In lower precision the angles may round to be out of range.
    vec = np.atleast_1d(vec).reshape(-1, 3).astype(np.float64)
    # The numpy trigonometric functions are not the same on all platforms.
    theta, phi = _vector_to_thetaphi(vec)
    if lonlat:
        return thetaphi_to_lonlat(theta, phi, degrees=degrees)
    else:
        return theta, phi


def reorder(map_in, ring_to_nest=True):
    """Reorder the pixels in a map from ring to nest or nest to ring ordering.

    Parameters
    ----------
    map_in : `np.ndarray`
        Input map to reorder.
    ring_to_nest : `bool`, optional
        If True, convert ring ordering to nest ordering. If False, convert nest
        ordering to ring ordering.

    Returns
    -------
    map_out : `np.ndarray`
        Reordered map.
    """
    from ._hpgeom import nest_to_ring as convert_nest_to_ring

    # Find the nside
    npix = map_in.size
    nside = npixel_to_nside(npix)
    # Confirm that the nside is legal for nest ordering
    _ = nside_to_order(nside)
    if (nside > 128):
        groupsize = npix // 24
    else:
        groupsize = npix

    map_out = np.empty_like(map_in)

    for start in range(0, npix, groupsize):
        group = slice(start, start + groupsize)
        pixels = np.arange(start, start + groupsize)
        if ring_to_nest:
            map_out[group] = map_in[convert_nest_to_ring(nside, pixels)]
        else:
            map_out[convert_nest_to_ring(nside, pixels)] = map_in[group]

    return map_out


def upgrade_pixel_ranges(nside, pixel_ranges, nside_upgrade):
    """Upgrade nest pixel ranges from one resolution to another.

    Parameters
    ----------
    nside : `int`
        HEALPix nside for input pixel ranges.
    pixel_ranges : `np.ndarray` (N, 2)
        Input HEALPix pixel ranges (nest ordering only).
    nside_upgrade : `int`
        Output HEALPix nside, must be >= nside.

    Returns
    -------
    pixel_ranges_upgrade : `np.ndarray` (N, 2)
        Upgraded pixel ranges.

    Raises
    ------
    ValueError
        If nside_upgrade is less than nside, or if either nside is not
        a power of two.
    """
    import numbers

    if not isinstance(nside, numbers.Integral) or not isinstance(nside_upgrade, numbers.Integral):
        raise ValueError("Input nside and nside_upgrade must be integers.")

    if nside_upgrade < nside:
        raise ValueError("The value for nside_upgrade must be >= nside.")
    if nside_upgrade > max_nside:
        raise ValueError("The value for nside_upgrade must be <= 2**29.")

    if (nside & (nside - 1)) > 0:
        raise ValueError("Input nside must be a power of two.")
    if (nside_upgrade & (nside_upgrade - 1)) > 0:
        raise ValueError("Output nside_upgrade must be a power of two.")

    _pixel_ranges = np.atleast_2d(pixel_ranges).astype(np.int64)
    if _pixel_ranges.ndim != 2 or _pixel_ranges.shape[1] != 2:
        raise ValueError("Input pixel_ranges must be of shape (N, 2).")

    # The ranges are half-open, so the end of a range may be equal to npixel.
    if np.any(_pixel_ranges < 0) or np.any(_pixel_ranges > nside_to_npixel(nside)):
        raise ValueError("Input pixels/ranges out of range.")

    bit_shift = 2*int(np.round(np.log2(nside_upgrade / nside)))

    _pixel_ranges <<= bit_shift

    return _pixel_ranges


def upgrade_pixels(nside, pixels, nside_upgrade, nest=True):
    """Upgrade pixels from one resolution to another.

    Parameters
    ----------
    nside : `int`
        HEALPix nside for input pixels.
    pixels : `int` or `np.ndarray` (N,)
        HEALPix pixel numbers.
    nside_upgrade : `int`
        Output HEALPix nside, must be >= nside. This is a complete set
        of higher resolution pixels overlapping the input pixels.
    nest : `bool`, optional
        Use nest ordering scheme? Performance is much better for
        upgrading nest pixels. Note that when nest=False the
        returned pixels will not be sorted.

    Returns
    -------
    pixels_upgrade : `np.ndarray` (M,)
        Upgraded list of pixels.

    Raises
    ------
    ValueError
        If nside_upgrade is less than nside, or if either nside is not
        a power of two.
    """
    # Datatype checks are done in upgrade_pixel_ranges() called below.
    _pixels = np.atleast_1d(pixels).astype(np.int64)

    if not nest:
        _pixels = ring_to_nest(nside, _pixels)

    pixel_ranges = np.vstack((_pixels, _pixels + 1)).T
    pixel_ranges = upgrade_pixel_ranges(nside, pixel_ranges, nside_upgrade)
    pixels_upgrade = pixel_ranges_to_pixels(pixel_ranges)

    if not nest:
        pixels_upgrade = nest_to_ring(nside_upgrade, pixels_upgrade)

    return pixels_upgrade


def pixel_ranges_union(range_list):
    """Combine a list of pixel range sets into a normalized union.

    This routine can efficiently combine the output from multiple
    queries with return_pixel_ranges=True into a unique, normalized
    pixel range that is the union of all the inputs.

    Parameters
    ----------
    range_list : `list` [`np.ndarray`]
        List of pixel ranges, each of which is dimensionality (N,2).
        Each element does not need to have the same N.

    Returns
    -------
    pixel_ranges_union : `np.ndarray` (M,2)
        Normalized union of input pixel ranges.
    """
    # Mixed integer types would otherwise be converted to floating point.
    arrays = [np.asarray(a, dtype=np.int64) for a in range_list]
    # Remove empty lists.
    arrays = [a for a in arrays if a.size]
    if not arrays:
        return np.empty((0, 2), dtype=np.int64)

    all_ranges = np.concatenate(arrays, axis=0)
    order = np.argsort(all_ranges[:, 0], kind="stable")
    sorted_ranges = all_ranges[order]
    starts = sorted_ranges[:, 0]
    ends = sorted_ranges[:, 1]

    running_max_end = np.maximum.accumulate(ends)

    # A new merged interval starts wherever the next range doesn't
    # overlap/touch everything merged so far, using the
    # half-open convention.
    new_group = np.empty(starts.shape[0], dtype=bool)
    new_group[0] = True
    new_group[1:] = starts[1:] > running_max_end[:-1]

    group_end = np.empty_like(new_group)
    group_end[:-1] = new_group[1:]
    group_end[-1] = True

    merged_starts = starts[new_group]
    merged_ends = running_max_end[group_end]

    return np.stack([merged_starts, merged_ends], axis=1)


def pixel_ranges_intersection(range_list):
    """Combine a list of pixel range sets into a normalized intersection.

    This routine can efficiently combine the output from multiple queries
    with return_pixel_ranges=True into a unique, normalized pixel range
    that is the intersection of all the inputs.

    Parameters
    ----------
    range_list : `list` [`np.ndarray`]
        List of pixel ranges, each of which is dimensionality (N,2).
        Each element does not need to have the same N.

    Returns
    -------
    pixel_ranges_intersection : `np.ndarray` (M,2)
        Normalized intersection of input pixel ranges.
    """
    k = len(range_list)
    if k == 0:
        return np.empty((0, 2), dtype=np.int64)

    # Mixed integer types would otherwise be converted to floating point.
    arrays = [np.asarray(a, dtype=np.int64) for a in range_list]
    arrays = [a for a in arrays if a.size]
    if len(arrays) < k:
        # at least one set is empty -> intersection with it is empty
        return np.empty((0, 2), dtype=np.int64)

    # The computation below relies on the ranges of each set being disjoint.
    arrays = [
        pixel_ranges_union([a]) if np.any(a[1:, 0] < a[:-1, 1]) else a
        for a in arrays
    ]

    starts = np.concatenate([a[:, 0] for a in arrays])
    ends = np.concatenate([a[:, 1] for a in arrays])
    positions = np.concatenate([starts, ends])
    deltas = np.concatenate([
        np.ones(starts.shape[0], dtype=np.int64),
        -np.ones(ends.shape[0], dtype=np.int64),
    ])

    order = np.argsort(positions, kind="stable")
    sorted_pos = positions[order]
    sorted_delta = deltas[order]

    unique_pos, first_idx = np.unique(sorted_pos, return_index=True)
    group_delta = np.add.reduceat(sorted_delta, first_idx)
    coverage = np.cumsum(group_delta)

    # segment i = [unique_pos[i], unique_pos[i+1]) has coverage[i]
    in_all = coverage[:-1] == k
    if not np.any(in_all):
        return np.empty((0, 2), dtype=np.int64)

    starts_mask = np.empty(in_all.shape[0], dtype=bool)
    starts_mask[0] = in_all[0]
    starts_mask[1:] = in_all[1:] & ~in_all[:-1]

    ends_mask = np.empty(in_all.shape[0], dtype=bool)
    ends_mask[-1] = in_all[-1]
    ends_mask[:-1] = in_all[:-1] & ~in_all[1:]

    out_starts = unique_pos[:-1][starts_mask]
    out_ends = unique_pos[1:][ends_mask]

    return np.stack([out_starts, out_ends], axis=1)
