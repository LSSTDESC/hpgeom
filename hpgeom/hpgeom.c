/*
 *  Copyright (C) 2022 LSST DESC
 *  Author: Eli Rykoff
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program; if not, write to the Free Software
 *  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 */

#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <numpy/arrayobject.h>
#include <float.h>
#include <stdio.h>

#include "thread_compat.h"
#include "healpix_geom.h"
#include "hpgeom_math.h"
#include "hpgeom_stack.h"
#include "hpgeom_utils.h"
#include "hpgeom_vectorized.h"
#include "frames.h"

typedef struct {
    NpyIter *iter;
    npy_intp start_idx;
    npy_intp end_idx;
    int lonlat;
    int nest;
    int degrees;
    int64_t step;
    void *data0;
    void *data1;
    char err[ERR_SIZE];
    bool failed;
} ThreadData;

// All of the iterators below use NPY_ITER_EXTERNAL_LOOP, so that each call to iternext()
// yields a run of elements (with the given count and strides) rather than a single one.
// The per-element cost of iternext() is otherwise comparable to that of the computations.

// The array conversions work on blocks of values with the same nside, using the vectorized
// kernels (see hpgeom_vectorized.h). Everything goes through the kernels, including single
// values, so that the results do not depend on how the input is arranged.

// The number of values in the block starting at index j, which all have the same nside.
static int get_block_size(const char *nsides, npy_intp stride, npy_intp j, npy_intp count) {
    int n = (count - j < VEC_BLOCK) ? (int)(count - j) : VEC_BLOCK;
    if (stride == 0) return n;
    int64_t nside = *(const int64_t *)(nsides + j * stride);
    int i = 1;
    while (i < n && *(const int64_t *)(nsides + (j + i) * stride) == nside) i++;
    return i;
}

// Update hpx if nside has changed. hpx->nside must initially be 0.
static bool update_nside(healpix_info *hpx, int64_t nside, enum Scheme scheme, char *err) {
    if (nside == hpx->nside && nside != 0) return true;
    if (!hpgeom_check_nside(nside, scheme, err)) return false;
    *hpx = healpix_info_from_nside(nside, scheme);
    return true;
}

// Get n values as a contiguous array, copying them to buffer only if that is necessary.
static const double *gather_double(const char *data, npy_intp stride, int n, double *buffer) {
    if (stride == sizeof(double)) return (const double *)data;
    for (int i = 0; i < n; i++) buffer[i] = *(const double *)(data + i * stride);
    return buffer;
}

static const int64_t *gather_int64(const char *data, npy_intp stride, int n, int64_t *buffer) {
    if (stride == sizeof(int64_t)) return (const int64_t *)data;
    for (int i = 0; i < n; i++) buffer[i] = *(const int64_t *)(data + i * stride);
    return buffer;
}

// Kernels write directly to contiguous output, and otherwise to a buffer that is copied.
static void scatter_double(char *data, npy_intp stride, int n, const double *buffer) {
    if (stride == sizeof(double)) return;
    for (int i = 0; i < n; i++) *(double *)(data + i * stride) = buffer[i];
}

static void scatter_int64(char *data, npy_intp stride, int n, const int64_t *buffer) {
    if (stride == sizeof(int64_t)) return;
    for (int i = 0; i < n; i++) *(int64_t *)(data + i * stride) = buffer[i];
}

#define OUTPUT_DOUBLE(data, stride, buffer) \
    (((stride) == sizeof(double)) ? (double *)(data) : (buffer))
#define OUTPUT_INT64(data, stride, buffer) \
    (((stride) == sizeof(int64_t)) ? (int64_t *)(data) : (buffer))

static int get_angle_units(int lonlat, int degrees) {
    if (!lonlat) return ANGLE_THETAPHI;
    return degrees ? ANGLE_LONLAT_DEG : ANGLE_LONLAT_RAD;
}

// Bring longitudes that are far out of range closer to it, for angle_to_pixel. The others
// are not changed, so that the results do not depend on the other values in the block.
static const double *wrap_block(const double *lon, int units, int n, double *buffer) {
    double period = (units == ANGLE_LONLAT_DEG) ? 360.0 : HPG_TWO_PI;
    for (int i = 0; i < n; i++) {
        buffer[i] = (fabs(lon[i]) > 2.0 * period) ? fmod(lon[i], period) : lon[i];
    }
    return buffer;
}

// Set the message for the first bad value in a block for which the kernels' check failed.
static void set_angle_error(int units, const double *a, const double *b, int n, char *err) {
    double theta, phi;
    for (int i = 0; i < n; i++) {
        if (units == ANGLE_THETAPHI) {
            if (!hpgeom_check_theta_phi(a[i], b[i], err)) return;
        } else if (!hpgeom_lonlat_to_thetaphi(a[i], b[i], &theta, &phi,
                                              units == ANGLE_LONLAT_DEG, err)) {
            return;
        }
    }
    snprintf(err, ERR_SIZE, "Angles are out of range.");
}

static void set_pixel_error(healpix_info *hpx, const int64_t *pix, int n, char *err) {
    for (int i = 0; i < n; i++) {
        if (!hpgeom_check_pixel(hpx, pix[i], err)) return;
    }
    snprintf(err, ERR_SIZE, "Pixels are out of range.");
}

static void set_vector_error(const double *x, const double *y, const double *z, int n,
                             char *err) {
    for (int i = 0; i < n; i++) {
        // This is false if there are any NaNs.
        double norm2 = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        if (!(norm2 >= DBL_MIN && norm2 <= DBL_MAX)) {
            snprintf(err, ERR_SIZE,
                     "vector (%g, %g, %g) must be finite and have non-zero length", x[i], y[i],
                     z[i]);
            return;
        }
    }
    snprintf(err, ERR_SIZE, "Vectors are out of range.");
}

#define NSIDE_DOC_PAR                      \
    "nside : `int` or `np.ndarray` (N,)\n" \
    "    HEALPix nside.  Must be power of 2 for nest ordering.\n"
#define AB_DOC_DESCR                                                                 \
    "    Longitude/latitude (if lonlat=True) or Co-latitude(theta)/longitude(phi)\n" \
    "    (if lonlat=False). Longitude/latitude will be in degrees if degrees=True\n" \
    "    and in radians if degrees=False. Theta/phi are always in radians.\n"

#define AB_DOC_DESCR_WRAP \
    AB_DOC_DESCR          \
    "    Longitudes outside of 0 to 360 degrees (or 0 to 2*pi radians) are wrapped.\n"

#define AB_DOC_PAR "a, b : `float` or `np.ndarray` (N,)\n" AB_DOC_DESCR_WRAP
#define NEST_DOC_PAR            \
    "nest : `bool`, optional\n" \
    "    Use nest ordering scheme?\n"
#define LONLAT_DOC_PAR            \
    "lonlat : `bool`, optional\n" \
    "    Use longitude/latitude for a, b instead of co-latitude/longitude.\n"
#define DEGREES_DOC_PAR            \
    "degrees : `bool`, optional\n" \
    "    If lonlat=True then this sets if the units are degrees or radians.\n"
#define PIX_DOC_PAR                         \
    "pixels : `int` or `np.ndarray` (N,)\n" \
    "    HEALPix pixel numbers.\n"
#define FACT_DOC_PAR                                                         \
    "fact : `int`, optional\n"                                               \
    "    Only used when inclusive=True. The overlap test is performed at\n"  \
    "    a resolution fact*nside. For nest ordering, fact must be a power\n" \
    "    of 2, and nside*fact must always be <= 2**29.  For ring ordering\n" \
    "    fact may be any positive integer.\n"
#define QUERY_FRAME_PAR                                                          \
    "query_frame : `str`, optional\n"                                            \
    "    Coordinate frame for the query. May be ``equatorial``/``icrs``/``c``\n" \
    "    or ``galactic``/``g`` or ``ecliptic``/``barycentricmeanecliptic``\n"    \
    "    /``e``.\n"
#define PIXEL_FRAME_PAR               \
    "pixel_frame : `str`, optional\n" \
    "    Coordinate frame for the output pixels. Same options as query_frame.\n"
#define RETURN_PIXEL_RANGES_PAR                                                  \
    "return_pixel_ranges : `bool`, optional\n"                                   \
    "    Return an array of pixel ranges instead of a list of pixels.\n"         \
    "    The ranges will be sorted, and each range is of the form [lo, high).\n" \
    "    This option is only compatible with nest ordering.\n"
#define N_THREADS_PAR               \
    "n_threads : `int`, optional\n" \
    "    Number of threads to use. Any number < 1 will use 1 thread.\n"

PyDoc_STRVAR(angle_to_pixel_doc,
             "angle_to_pixel(nside, a, b, nest=True, lonlat=True, degrees=True, n_threads=1)\n"
             "--\n\n"
             "Convert angles to pixels.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR AB_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR
                 DEGREES_DOC_PAR N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n" PIX_DOC_PAR
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If angles are out of range, or arrays cannot be broadcast"
             "    together.\n");

// Core processing logic - used by both single and multi-threaded paths
static bool angle_to_pixel_iteration(NpyIter *iter, int lonlat, int nest, int degrees,
                                     npy_intp start_idx, npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    const hpg_kernels *kernels = hpg_active_kernels;
    double abuf[VEC_BLOCK], bbuf[VEC_BLOCK];
    int64_t pixbuf[VEC_BLOCK];
    int units = get_angle_units(lonlat, degrees);
    enum Scheme scheme = nest ? NEST : RING;

    hpx.nside = 0;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count;) {
            int n = get_block_size(dataptrarray[0], strides[0], j, count);
            if (!update_nside(&hpx, *(int64_t *)(dataptrarray[0] + j * strides[0]), scheme,
                              err)) {
                return false;
            }
            const double *a =
                gather_double(dataptrarray[1] + j * strides[1], strides[1], n, abuf);
            const double *b =
                gather_double(dataptrarray[2] + j * strides[2], strides[2], n, bbuf);
            char *out = dataptrarray[3] + j * strides[3];
            int64_t *pix = OUTPUT_INT64(out, strides[3], pixbuf);

            int check = kernels->check_angles(units, a, b, n);
            if (check & ANGLE_BAD) {
                set_angle_error(units, a, b, n, err);
                return false;
            }
            if (check & ANGLE_WRAP) {
                if (lonlat) {
                    a = wrap_block(a, units, n, abuf);
                } else {
                    b = wrap_block(b, units, n, bbuf);
                }
            }

            kernels->angle_to_pixel(hpx.nside, hpx.order, nest, units, a, b, pix, n);
            scatter_int64(out, strides[3], n, pix);
            j += n;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread
static void *angle_to_pixel_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !angle_to_pixel_iteration(td->iter, td->lonlat, td->nest, td->degrees,
                                           td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *angle_to_pixel(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *a_obj = NULL, *b_obj = NULL;
    PyObject *nside_arr = NULL, *a_arr = NULL, *b_arr = NULL;
    PyObject *pix_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int lonlat = 1;
    int nest = 1;
    int degrees = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "a",       "b",         "lonlat",
                             "nest",  "degrees", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|pppi", kwlist, &nside_obj, &a_obj,
                                     &b_obj, &lonlat, &nest, &degrees, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    a_arr = PyArray_FROM_OTF(a_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (a_arr == NULL) goto fail;
    b_arr = PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (b_arr == NULL) goto fail;

    // The input arrays are nside_arr (int64_t), a_arr (double), b_arr (double).
    // The output array is pix_arr (int64_t).
    PyArrayObject *op[4];
    npy_uint32 op_flags[4];
    PyArray_Descr *op_dtypes[4];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)a_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = (PyArrayObject *)b_arr;
    op_flags[2] = NPY_ITER_READONLY;
    op_dtypes[2] = NULL;
    op[3] = NULL;
    op_flags[3] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[3] = PyArray_DescrFromType(NPY_INT64);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(4, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);

    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, a, b arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = lonlat;
            thread_data[t].nest = nest;
            thread_data[t].degrees = degrees;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], angle_to_pixel_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                // We can set the PyErr here since we have the GIL.
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed =
            !angle_to_pixel_iteration(iter, lonlat, nest, degrees, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    // The reference to the automatically generated output array is owned
    // by the iterator, so we must explicitly increase the reference
    // count to keep it after deallocating the iterator. This is also the
    // case for all uses following.
    pix_arr = (PyObject *)NpyIter_GetOperandArray(iter)[3];
    Py_INCREF(pix_arr);

    Py_DECREF(nside_arr);
    Py_DECREF(a_arr);
    Py_DECREF(b_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return PyArray_Return((PyArrayObject *)pix_arr);

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(a_arr);
    Py_XDECREF(b_arr);
    Py_XDECREF(pix_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(pixel_to_angle_doc,
             "pixel_to_angle(nside, pix, nest=True, lonlat=True, degrees=True, n_threads=1)\n"
             "--\n\n"
             "Convert pixels to angles.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR PIX_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR
                 DEGREES_DOC_PAR N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n" AB_DOC_PAR
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If pixel values are out of range, or arrays cannot be broadcast"
             "    together.\n");

// Core processing logic for pixel_to_angle - used by both single and multi-threaded paths
static bool pixel_to_angle_iteration(NpyIter *iter, int lonlat, int nest, int degrees,
                                     npy_intp start_idx, npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    const hpg_kernels *kernels = hpg_active_kernels;
    double abuf[VEC_BLOCK], bbuf[VEC_BLOCK];
    int64_t pixbuf[VEC_BLOCK];
    int units = get_angle_units(lonlat, degrees);
    enum Scheme scheme = nest ? NEST : RING;

    hpx.nside = 0;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count;) {
            int n = get_block_size(dataptrarray[0], strides[0], j, count);
            if (!update_nside(&hpx, *(int64_t *)(dataptrarray[0] + j * strides[0]), scheme,
                              err)) {
                return false;
            }
            const int64_t *pix =
                gather_int64(dataptrarray[1] + j * strides[1], strides[1], n, pixbuf);
            char *outa = dataptrarray[2] + j * strides[2];
            char *outb = dataptrarray[3] + j * strides[3];
            double *a = OUTPUT_DOUBLE(outa, strides[2], abuf);
            double *b = OUTPUT_DOUBLE(outb, strides[3], bbuf);

            if (!kernels->check_pixels(pix, hpx.npix, n)) {
                set_pixel_error(&hpx, pix, n, err);
                return false;
            }

            kernels->pixel_to_angle(hpx.nside, hpx.order, nest, units, pix, a, b, n);
            scatter_double(outa, strides[2], n, a);
            scatter_double(outb, strides[3], n, b);
            j += n;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread
static void *pixel_to_angle_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !pixel_to_angle_iteration(td->iter, td->lonlat, td->nest, td->degrees,
                                           td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *pixel_to_angle(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *pix_obj = NULL;
    PyObject *nside_arr = NULL, *pix_arr = NULL;
    PyObject *a_arr = NULL, *b_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int lonlat = 1;
    int nest = 1;
    int degrees = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "pix", "lonlat", "nest", "degrees", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|pppi", kwlist, &nside_obj, &pix_obj,
                                     &lonlat, &nest, &degrees, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    pix_arr = PyArray_FROM_OTF(pix_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (pix_arr == NULL) goto fail;

    // The input arrays are nside_arr (int64_t), pix_arr (int64_t).
    // The output arrays are a_arr (double), b_arr (double).
    PyArrayObject *op[4];
    npy_uint32 op_flags[4];
    PyArray_Descr *op_dtypes[4];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)pix_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = NULL;
    op_flags[2] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[2] = PyArray_DescrFromType(NPY_DOUBLE);
    op[3] = NULL;
    op_flags[3] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[3] = PyArray_DescrFromType(NPY_DOUBLE);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(4, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, pix arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = lonlat;
            thread_data[t].nest = nest;
            thread_data[t].degrees = degrees;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], pixel_to_angle_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed =
            !pixel_to_angle_iteration(iter, lonlat, nest, degrees, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    a_arr = (PyObject *)NpyIter_GetOperandArray(iter)[2];
    Py_INCREF(a_arr);
    b_arr = (PyObject *)NpyIter_GetOperandArray(iter)[3];
    Py_INCREF(b_arr);

    Py_DECREF(nside_arr);
    Py_DECREF(pix_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    PyObject *retval = PyTuple_New(2);
    PyTuple_SET_ITEM(retval, 0, PyArray_Return((PyArrayObject *)a_arr));
    PyTuple_SET_ITEM(retval, 1, PyArray_Return((PyArrayObject *)b_arr));

    return retval;

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(pix_arr);
    Py_XDECREF(a_arr);
    Py_XDECREF(b_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

// Up to this many runs are converted without allocating memory.
#define SMALL_RUNS 256

// Sort runs by the starting pixel, with a radix sort.  tmp is a work array of the same size;
// returns whichever of the two arrays has the result.
static ring_run *sort_runs(ring_run *runs, ring_run *tmp, size_t n) {
    if (n <= 64) {
        for (size_t i = 1; i < n; i++) {
            ring_run val = runs[i];
            size_t j = i;
            for (; j > 0 && runs[j - 1].start > val.start; j--) runs[j] = runs[j - 1];
            runs[j] = val;
        }
        return runs;
    }
    int64_t lo = runs[0].start, hi = runs[0].start;
    for (size_t i = 1; i < n; i++) {
        if (runs[i].start < lo) lo = runs[i].start;
        if (runs[i].start > hi) hi = runs[i].start;
    }
    ring_run *src = runs, *dst = tmp;
    for (int shift = 0; shift < 64 && ((hi - lo) >> shift) > 0; shift += 11) {
        size_t offsets[2048] = {0};
        for (size_t i = 0; i < n; i++) offsets[((src[i].start - lo) >> shift) & 2047]++;
        size_t total = 0;
        for (int i = 0; i < 2048; i++) {
            size_t count = offsets[i];
            offsets[i] = total;
            total += count;
        }
        for (size_t i = 0; i < n; i++)
            dst[offsets[((src[i].start - lo) >> shift) & 2047]++] = src[i];
        ring_run *swap = src;
        src = dst;
        dst = swap;
    }
    return src;
}

// Fill pix with the sorted ring pixels in the ranges of nest pixels.
// Whole runs are converted and sorted, because there are many fewer of them than pixels.
// Returns false if out of memory.
static bool fill_ring_pixels(healpix_info *hpx, i64rangeset *pixset, int64_t *pix) {
    size_t n_range = pixset->stack->size / 2;
    ring_run stack_runs[2 * SMALL_RUNS];
    size_t n = nest_ranges_count_runs(hpx, pixset->stack->data, n_range);
    ring_run *runs = stack_runs;
    if (n > SMALL_RUNS) {
        runs = malloc(2 * n * sizeof(ring_run));
        if (runs == NULL) return false;
    }
    size_t n_run = nest_ranges_to_ring_runs(hpx, pixset->stack->data, n_range, runs);
    ring_run *sorted = sort_runs(runs, runs + n, n_run);
    for (size_t i = 0; i < n_run; i++) {
        int64_t start = sorted[i].start, size = sorted[i].size;
        for (int64_t j = 0; j < size; j++) *pix++ = start + j;
    }
    if (runs != stack_runs) free(runs);
    return true;
}

static PyObject *create_query_return_arr(struct i64rangeset *pixset, int return_pixel_ranges,
                                         int convert, healpix_info *hpx) {
    // Convenience routine to share code between query returns.

    PyObject *return_arr;

    if (return_pixel_ranges) {
        npy_intp dims[2];
        dims[0] = pixset->stack->size / 2;
        dims[1] = 2;

        return_arr = PyArray_SimpleNew(2, dims, NPY_INT64);
        if (return_arr == NULL) goto fail;
        int64_t *range_data = (int64_t *)PyArray_DATA((PyArrayObject *)return_arr);

        memcpy(range_data, pixset->stack->data, pixset->stack->size * sizeof(int64_t));
    } else {
        size_t npix = i64rangeset_npix(pixset);
        npy_intp dims[1];
        dims[0] = (npy_intp)npix;

        return_arr = PyArray_SimpleNew(1, dims, NPY_INT64);
        if (return_arr == NULL) goto fail;
        int64_t *pix_data = (int64_t *)PyArray_DATA((PyArrayObject *)return_arr);

        bool sorted = true;

        NPY_BEGIN_ALLOW_THREADS

        if (convert) {
            // Convert from nest to ring, and sort the pixels as is expected.
            sorted = fill_ring_pixels(hpx, pixset, pix_data);
        } else {
            i64rangeset_fill_buffer(pixset, npix, pix_data);
        }

        NPY_END_ALLOW_THREADS

        if (!sorted) {
            PyErr_NoMemory();
            goto fail;
        }
    }

    return return_arr;

fail:
    Py_XDECREF(return_arr);

    return NULL;
}

PyDoc_STRVAR(
    query_circle_doc,
    "query_circle(nside, a, b, radius, inclusive=False, fact=4, nest=True, "
    "lonlat=True, degrees=True, query_frame=\"equatorial\", pixel_frame=\"equatorial\", "
    "return_pixel_ranges=False,)\n"
    "--\n\n"
    "Returns pixels whose centers lie within the circle defined by a, b\n"
    "([lon, lat] if lonlat=True otherwise [theta, phi]) and radius (in \n"
    "degrees if lonlat=True and degrees=True, otherwise radians) if\n"
    "inclusive is False, or which overlap with this circle (if inclusive\n"
    "is True). If the ``query_frame`` and ``pixel_frame`` are not the\n"
    "same then the query parameters will be rotated such that the output\n"
    "pixels are in the desired reference frame.\n"
    "\n"
    "Parameters\n"
    "----------\n" NSIDE_DOC_PAR "a, b : `float`\n" AB_DOC_DESCR_WRAP
    "radius : `float`\n"
    "    The radius of the circle. Degrees if degrees=True otherwise radians.\n"
    "inclusive : `bool`, optional\n"
    "    If False, return the exact set of pixels whose pixel centers lie\n"
    "    within the circle. If True, return all pixels that overlap with\n"
    "    the circle. This is an approximation and may return a few extra\n"
    "    pixels.\n" FACT_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR DEGREES_DOC_PAR QUERY_FRAME_PAR
        PIXEL_FRAME_PAR RETURN_PIXEL_RANGES_PAR
    "\n"
    "Returns\n"
    "-------\n"
    "pixels : `np.ndarray` (N,)\n"
    "    Array of pixels (`np.int64`) which cover the circle.\n"
    "    (if return_pixel_ranges is False) or\n"
    "pixel_ranges : `np.ndarray` (M, 2)\n"
    "    Array of pixel ranges, [lo, high), which cover the circle.\n"
    "\n"
    "Raises\n"
    "------\n"
    "ValueError\n"
    "    If position or radius are out of range, or fact is not allowed.\n"
    "RuntimeError\n"
    "    If query_circle has an internal error.\n"
    "\n"
    "Notes\n"
    "-----\n"
    "This method is more efficient with ring ordering.\n"
    "For inclusive=True, the algorithm may return some pixels which do not overlap\n"
    "with the circle. Higher fact values result in fewer false positives at the\n"
    "expense of increased run time.\n");

static PyObject *query_circle(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    int64_t nside;
    double a, b, radius;
    int inclusive = 0;
    long fact = 4;
    int nest = 1;
    int lonlat = 1;
    int degrees = 1;
    const char *query_frame_str = "equatorial";
    const char *pixel_frame_str = "equatorial";
    int return_pixel_ranges = 0;
    static char *kwlist[] = {"nside",     "a",           "b",           "radius",
                             "inclusive", "fact",        "nest",        "lonlat",
                             "degrees",   "query_frame", "pixel_frame", "return_pixel_ranges",
                             NULL};

    char err[ERR_SIZE];
    int status = 1;
    i64rangeset *pixset = NULL;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Lddd|plpppssp", kwlist, &nside, &a, &b,
                                     &radius, &inclusive, &fact, &nest, &lonlat, &degrees,
                                     &query_frame_str, &pixel_frame_str, &return_pixel_ranges))
        goto fail;

    if (return_pixel_ranges & ~nest) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Can only use return_pixel_ranges with nest ordering.");
        goto fail;
    }

    hpg_frame_t query_frame, pixel_frame;
    if (!hpg_frame_from_string(query_frame_str, &query_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown query_frame '%s'.", query_frame_str);
        goto fail;
    }
    if (!hpg_frame_from_string(pixel_frame_str, &pixel_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown pixel_frame '%s'.", pixel_frame_str);
        goto fail;
    }

    double theta, phi;
    if (lonlat) {
        if (!hpgeom_lonlat_to_thetaphi(a, b, &theta, &phi, (bool)degrees, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        if (degrees) {
            radius *= HPG_D2R;
        }
    } else {
        if (!hpgeom_check_theta_phi(a, b, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        theta = a;
        phi = hpgeom_wrap_phi(b);
    }

    if (!hpgeom_check_radius(radius, err)) {
        PyErr_SetString(PyExc_ValueError, err);
        goto fail;
    }

    enum Scheme scheme;
    if (nest) {
        scheme = NEST;
    } else {
        scheme = RING;
    }
    if (!hpgeom_check_nside(nside, scheme, err)) {
        PyErr_SetString(PyExc_ValueError, err);
        goto fail;
    }
    healpix_info hpx = healpix_info_from_nside(nside, scheme);

    pixset = i64rangeset_new(&status, err);
    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    if (!inclusive) {
        fact = 0;
    } else {
        if (!hpgeom_check_fact(&hpx, fact, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

    // Handle rotation if necessary.
    if (!hpg_frame_is_identity(query_frame, pixel_frame)) {
        double R[3][3];

        hpg_frame_rotation(query_frame, pixel_frame, R);
        hpg_rotate_thetaphi(R, theta, phi, &theta, &phi);
    }

    NPY_BEGIN_ALLOW_THREADS

    query_disc(&hpx, theta, phi, radius, fact, pixset, &status, err);

    NPY_END_ALLOW_THREADS

    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    PyObject *return_arr = create_query_return_arr(pixset, return_pixel_ranges, 0, &hpx);

    i64rangeset_delete(pixset);

    return PyArray_Return((PyArrayObject *)return_arr);

fail:
    i64rangeset_delete(pixset);

    return NULL;
}

PyDoc_STRVAR(
    query_polygon_doc,
    "query_polygon(nside, a, b, inclusive=False, fact=4, nest=True, lonlat=True, "
    "degrees=True, query_frame=\"equatorial\", pixel_frame=\"equatorial\", "
    "return_pixel_ranges=False)\n"
    "--\n\n"
    "Returns pixels whose centers lie within the simple polygon defined by the "
    "points in a, b\n"
    "([lon, lat] if lonlat=True, otherwise [theta, phi]) if inclusive is False, or "
    "which overlap\n"
    "with this polygon (if inclusive is True). If the ``query_frame`` and\n"
    "``pixel_frame`` are not the same then the query parameters will be rotated such\n"
    "that the output pixels are in the desired reference frame.\n"
    "\n"
    "Parameters\n"
    "----------\n" NSIDE_DOC_PAR "a, b : `np.ndarray` (N,)\n" AB_DOC_DESCR_WRAP
    "inclusive : `bool`, optional\n"
    "    If False, return the exact set of pixels whose pixel centers lie\n"
    "    within the polygon. If True, return all pixels that overlap with\n"
    "    the polygon. This is an approximation and may return a few extra\n"
    "    pixels.\n" FACT_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR DEGREES_DOC_PAR QUERY_FRAME_PAR
        PIXEL_FRAME_PAR RETURN_PIXEL_RANGES_PAR
    "\n"
    "Returns\n"
    "-------\n"
    "pixels : `np.ndarray` (N,)\n"
    "    Array of pixels (`np.int64`) which cover the polygon.\n"
    "    (if return_pixel_ranges is False) or\n"
    "pixel_ranges : `np.ndarray` (M, 2)\n"
    "    Array of pixel ranges, [lo, high), which cover the polygon.\n"
    "\n"
    "Raises\n"
    "------\n"
    "ValueError\n"
    "    If vertices are out of range.\n"
    "RuntimeError\n"
    "    If polygon does not have at least 3 vertices, or polygon is not simple\n"
    "    (edges cross), or polygon is non-convex and nside is not a power of 2,\n"
    "    or there is an internal error.\n"
    "\n"
    "Notes\n"
    "-----\n"
    "Polygon edges are great circles. Polygons may be non-convex (but must be\n"
    "simple/non-crossing). Non-convex polygons are always computed with nest\n"
    "ordering, and if ring ordering is specified a ResourceWarning will be\n"
    "emitted. The interior of a polygon is the smaller of the two bounded\n"
    "regions so the vertex ordering does not matter.\n"
    "This method is more efficient with nest ordering.\n"
    "For inclusive=True, the algorithm may return some pixels which do not overlap\n"
    "with the polygon. Higher fact values result in fewer false positives at the\n"
    "expense of increased run time.\n");

static PyObject *query_polygon_meth(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    int64_t nside;
    PyObject *a_obj = NULL, *b_obj = NULL;
    PyObject *a_arr = NULL, *b_arr = NULL;
    int inclusive = 0;
    long fact = 4;
    int nest = 1;
    int lonlat = 1;
    int degrees = 1;
    const char *query_frame_str = "equatorial";
    const char *pixel_frame_str = "equatorial";
    int return_pixel_ranges = 0;
    static char *kwlist[] = {"nside",
                             "a",
                             "b",
                             "inclusive",
                             "fact",
                             "nest",
                             "lonlat",
                             "degrees",
                             "query_frame",
                             "pixel_frame",
                             "return_pixel_ranges",
                             NULL};
    char err[ERR_SIZE];
    int status = 1;
    i64rangeset *pixset = NULL;
    pointingarr *vertices = NULL;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "LOO|plpppssp", kwlist, &nside, &a_obj,
                                     &b_obj, &inclusive, &fact, &nest, &lonlat, &degrees,
                                     &query_frame_str, &pixel_frame_str, &return_pixel_ranges))
        goto fail;

    if (return_pixel_ranges & ~nest) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Can only use return_pixel_ranges with nest ordering.");
        goto fail;
    }

    hpg_frame_t query_frame, pixel_frame;
    if (!hpg_frame_from_string(query_frame_str, &query_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown query_frame '%s'.", query_frame_str);
        goto fail;
    }
    if (!hpg_frame_from_string(pixel_frame_str, &pixel_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown pixel_frame '%s'.", pixel_frame_str);
        goto fail;
    }

    a_arr = PyArray_FROM_OTF(a_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (a_arr == NULL) goto fail;
    b_arr = PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (b_arr == NULL) goto fail;

    if (PyArray_NDIM((PyArrayObject *)a_arr) != 1) {
        PyErr_SetString(PyExc_ValueError, "a array must be 1D.");
        goto fail;
    }
    if (PyArray_NDIM((PyArrayObject *)b_arr) != 1) {
        PyErr_SetString(PyExc_ValueError, "b array must be 1D.");
        goto fail;
    }

    npy_intp nvert = PyArray_DIM((PyArrayObject *)a_arr, 0);
    if (PyArray_DIM((PyArrayObject *)b_arr, 0) != nvert) {
        PyErr_SetString(PyExc_ValueError, "a and b arrays must be the same length.");
        goto fail;
    }
    if (nvert < 3) {
        PyErr_SetString(PyExc_RuntimeError, "Polygon must have at least 3 vertices.");
        goto fail;
    }

    vertices = pointingarr_new(nvert, &status, err);
    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    enum Scheme scheme;
    if (nest) {
        scheme = NEST;
    } else {
        scheme = RING;
    }
    if (!hpgeom_check_nside(nside, scheme, err)) {
        PyErr_SetString(PyExc_ValueError, err);
        goto fail;
    }
    healpix_info hpx = healpix_info_from_nside(nside, scheme);

    pixset = i64rangeset_new(&status, err);
    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    if (!inclusive) {
        fact = 0;
    } else {
        if (!hpgeom_check_fact(&hpx, fact, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

    double *a_data = (double *)PyArray_DATA((PyArrayObject *)a_arr);
    double *b_data = (double *)PyArray_DATA((PyArrayObject *)b_arr);

    double theta, phi;
    for (npy_intp i = 0; i < nvert; i++) {
        if (lonlat) {
            if (!hpgeom_lonlat_to_thetaphi(a_data[i], b_data[i], &theta, &phi, (bool)degrees,
                                           err)) {
                PyErr_SetString(PyExc_ValueError, err);
                goto fail;
            }
        } else {
            if (!hpgeom_check_theta_phi(a_data[i], b_data[i], err)) {
                PyErr_SetString(PyExc_ValueError, err);
                goto fail;
            }
            theta = a_data[i];
            phi = hpgeom_wrap_phi(b_data[i]);
        }
        vertices->data[i].theta = theta;
        vertices->data[i].phi = phi;
    }

    // Check for a closed polygon with a small double-precision delta.
    double delta_theta = fabs(vertices->data[nvert - 1].theta - vertices->data[0].theta);
    double delta_phi = fabs(vertices->data[nvert - 1].phi - vertices->data[0].phi);
    if ((delta_theta < 1e-14) && (delta_phi < 1e-14)) {
        // Skip last coord
        vertices->size--;
    }

    // Handle rotation if necessary.
    if (!hpg_frame_is_identity(query_frame, pixel_frame)) {
        double R[3][3];

        hpg_frame_rotation(query_frame, pixel_frame, R);
        for (size_t i = 0; i < vertices->size; i++) {
            hpg_rotate_thetaphi(R, vertices->data[i].theta, vertices->data[i].phi,
                                &vertices->data[i].theta, &vertices->data[i].phi);
        }
    }

    int convert_back_to_ring = 0;
    int warn_nonconvex = 0;
    bool used_nest = false;

    NPY_BEGIN_ALLOW_THREADS

    if (scheme == RING && polygon_needs_nest(&hpx, vertices)) {
        convert_back_to_ring = 1;
        healpix_info hpx2 = healpix_info_from_nside(nside, NEST);
        query_polygon(&hpx2, vertices, fact, pixset, &used_nest, &status, err);
    } else {
        query_polygon(&hpx, vertices, fact, pixset, &used_nest, &status, err);
        convert_back_to_ring = used_nest;
    }

    if ((scheme == RING) && (!status) && (strstr(err, "require nest") != NULL)) {
        if (nside & (nside - 1)) {
            snprintf(err, ERR_SIZE,
                     "Non-convex polygons are only supported if nside is a power of 2.");
        } else {
            convert_back_to_ring = 1;
            warn_nonconvex = 1;
            healpix_info hpx2 = healpix_info_from_nside(nside, NEST);
            status = 1;
            query_polygon(&hpx2, vertices, fact, pixset, &used_nest, &status, err);
        }
    }

    NPY_END_ALLOW_THREADS

    if (warn_nonconvex) {
        PyErr_WarnEx(
            PyExc_ResourceWarning,
            "Non-convex polygon detected, which is only supported with nest ordering. "
            "Result will be converted from nest->ring and sorted",
            0);
    }

    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    PyObject *return_arr =
        create_query_return_arr(pixset, return_pixel_ranges, convert_back_to_ring, &hpx);

    Py_DECREF(a_arr);
    Py_DECREF(b_arr);
    i64rangeset_delete(pixset);
    pointingarr_delete(vertices);

    return PyArray_Return((PyArrayObject *)return_arr);

fail:
    Py_XDECREF(a_arr);
    Py_XDECREF(b_arr);
    i64rangeset_delete(pixset);
    pointingarr_delete(vertices);

    return NULL;
}

PyDoc_STRVAR(query_ellipse_doc,
             "query_ellipse(nside, a, b, semi_major, semi_minor, alpha, inclusive=False, "
             "fact=4, nest=True, lonlat=True, degrees=True, query_frame=\"equatorial\", "
             "pixel_frame=\"equatorial\", return_pixel_ranges=False)\n"
             "--\n\n"
             "Returns pixels whose centers lie within an ellipse if inclusive is False,\n"
             "or which overlap with this ellipse if inclusive is True. The ellipse is\n"
             "defined by a center a, b ([lon, lat] if lonlat=True otherwise [theta, phi]\n"
             "and semi-major and semi-minor axes (in degrees if lonlat=True and\n"
             "degrees=True, otherwise radians). The inclination angle alpha is defined\n"
             "East of North, and is in degrees if lonlat=True and degrees=True,\n"
             "otherwise radians. The shape of the ellipse is defined by the set\n"
             "of points where the sum of the distances from a point to each of the\n"
             "foci add up to less than twice the semi-major axis. If the ``query_frame``\n"
             "and ``pixel_frame`` are not the same then the query parameters will be\n"
             "rotated such that the output pixels are in the desired reference frame.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR "a, b : `float`\n" AB_DOC_DESCR_WRAP
             "semi_major, semi_minor : `float`\n"
             "    The semi-major and semi-minor axes of the ellipse. Degrees if degrees=True\n"
             "    and lonlat=True, otherwise radians. The semi-major axis must be >= the\n"
             "    semi-minor axis.\n"
             "alpha : `float`\n"
             "    Inclination angle, counterclockwise with respect to North. Degrees if\n"
             "    degrees=True and lonlat=True, otherwise radians.\n"
             "inclusive : `bool`, optional\n"
             "    If False, return the exact set of pixels whose pixel centers lie\n"
             "    within the ellipse. If True, return all pixels that overlap with\n"
             "    the ellipse. This is an approximation and may return a few extra\n"
             "    pixels.\n" FACT_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR DEGREES_DOC_PAR
                 QUERY_FRAME_PAR PIXEL_FRAME_PAR RETURN_PIXEL_RANGES_PAR
             "\n"
             "Returns\n"
             "-------\n"
             "pixels : `np.ndarray` (N,)\n"
             "    Array of pixels (`np.int64`) which cover the ellipse.\n"
             "    (if return_pixel_ranges is False) or\n"
             "pixel_ranges : `np.ndarray` (M, 2)\n"
             "    Array of pixel ranges, [lo, high), which cover the ellipse.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If position or semi-major/minor axes are out of range, or fact is \n"
             "    not allowed.\n"
             "RuntimeError\n"
             "    If query_ellipse has an internal error.\n"
             "\n"
             "Notes\n"
             "-----\n"
             "This method runs natively only with nest ordering. If called with ring\n"
             "ordering then a ResourceWarning is emitted and the pixel numbers will be\n"
             "converted to ring and sorted before output.\n"
             "For inclusive=True, the algorithm may return some pixels which do not overlap\n"
             "with the ellipse. Higher fact values result in fewer false positives at the\n"
             "expense of increased run time.\n");

static PyObject *query_ellipse_meth(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    int64_t nside;
    double a, b, semi_major, semi_minor, alpha;
    int inclusive = 0;
    long fact = 4;
    int nest = 1;
    int lonlat = 1;
    int degrees = 1;
    const char *query_frame_str = "equatorial";
    const char *pixel_frame_str = "equatorial";
    int return_pixel_ranges = 0;
    static char *kwlist[] = {"nside",       "a",
                             "b",           "semi_major",
                             "semi_minor",  "alpha",
                             "inclusive",   "fact",
                             "nest",        "lonlat",
                             "degrees",     "query_frame",
                             "pixel_frame", "return_pixel_ranges",
                             NULL};

    char err[ERR_SIZE];
    int status = 1;
    i64rangeset *pixset = NULL;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Lddddd|plpppssp", kwlist, &nside, &a, &b,
                                     &semi_major, &semi_minor, &alpha, &inclusive, &fact,
                                     &nest, &lonlat, &degrees, &query_frame_str,
                                     &pixel_frame_str, &return_pixel_ranges))
        goto fail;

    if (return_pixel_ranges & ~nest) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Can only use return_pixel_ranges with nest ordering.");
        goto fail;
    }

    hpg_frame_t query_frame, pixel_frame;
    if (!hpg_frame_from_string(query_frame_str, &query_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown query_frame '%s'.", query_frame_str);
        goto fail;
    }
    if (!hpg_frame_from_string(pixel_frame_str, &pixel_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown pixel_frame '%s'.", pixel_frame_str);
        goto fail;
    }

    double theta, phi;
    if (lonlat) {
        if (!hpgeom_lonlat_to_thetaphi(a, b, &theta, &phi, (bool)degrees, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        if (degrees) {
            semi_major *= HPG_D2R;
            semi_minor *= HPG_D2R;
            alpha *= HPG_D2R;
        }
    } else {
        if (!hpgeom_check_theta_phi(a, b, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        theta = a;
        phi = hpgeom_wrap_phi(b);
    }

    if (!hpgeom_check_semi(semi_major, semi_minor, err)) {
        PyErr_SetString(PyExc_ValueError, err);
        goto fail;
    }

    if (!nest) {
        PyErr_WarnEx(PyExc_ResourceWarning,
                     "query_ellipse natively supports nest ordering.  Result will be "
                     "converted from nest->ring and sorted",
                     0);
    }

    if (!hpgeom_check_nside(nside, NEST, err)) {
        PyErr_SetString(PyExc_ValueError, err);
        goto fail;
    }
    healpix_info hpx = healpix_info_from_nside(nside, NEST);

    pixset = i64rangeset_new(&status, err);
    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    if (!inclusive) {
        fact = 0;
    } else {
        if (!hpgeom_check_fact(&hpx, fact, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

    // Handle rotation if necessary.
    if (!hpg_frame_is_identity(query_frame, pixel_frame)) {
        double R[3][3];

        hpg_frame_rotation(query_frame, pixel_frame, R);
        alpha = hpg_rotate_position_angle(R, theta, phi, alpha);
        hpg_rotate_thetaphi(R, theta, phi, &theta, &phi);
    }

    NPY_BEGIN_ALLOW_THREADS

    query_ellipse(&hpx, theta, phi, semi_major, semi_minor, alpha, fact, pixset, &status, err);

    NPY_END_ALLOW_THREADS

    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    PyObject *return_arr = create_query_return_arr(pixset, return_pixel_ranges, !nest, &hpx);

    i64rangeset_delete(pixset);

    return PyArray_Return((PyArrayObject *)return_arr);

fail:
    i64rangeset_delete(pixset);

    return NULL;
}

PyDoc_STRVAR(
    query_box_doc,
    "query_box(nside, a0, a1, b0, b1, inclusive=False, fact=4, nest=True, lonlat=True, "
    "degrees=True, query_frame=\"equatorial\", pixel_frame=\"equatorial\", "
    "return_pixel_ranges=False)\n"
    "--\n\n"
    "Returns pixels whose centers lie within a box if inclusive is False,\n"
    "or which overlap with this box if inclusive is True. The box is defined\n"
    "by all the points within [a0, a1] and [b0, b1] ([lon, lat] if lonlat=True\n"
    "otherwise [theta, phi] (in degrees if lonlat=True and degrees=True, otherwise\n"
    "radians). The box will have boundaries in constant longitude/latitude, rather\n"
    "than great circle boundaries as with query_polygon. If a0 > a1 then the box will\n"
    "wrap around 360 degrees. If a1 - a0 >= 360.0 then the box will contain\n"
    "points at all longitudes. A box with zero width or height does not contain or\n"
    "overlap with any pixels, even if inclusive is True. If b0 == 90.0 or -90.0 then\n"
    "the box will be an arc of a circle with the center at the north/south pole.\n"
    "If the ``query_frame`` and\n"
    "``pixel_frame`` are not the same then the query parameters will be rotated such\n"
    "that the output pixels are in the desired reference frame.\n"
    "\n"
    "Parameters\n"
    "----------\n" NSIDE_DOC_PAR "a0, a1, b0, b1 : `float`\n" AB_DOC_DESCR_WRAP
    "inclusive : `bool`, optional\n"
    "    If False, return the exact set of pixels whose pixel centers lie\n"
    "    within the box. If True, return all pixels that overlap with\n"
    "    the box. This is an approximation and may return a few extra\n"
    "    pixels.\n" FACT_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR DEGREES_DOC_PAR QUERY_FRAME_PAR
        PIXEL_FRAME_PAR RETURN_PIXEL_RANGES_PAR
    "\n"
    "Returns\n"
    "-------\n"
    "pixels : `np.ndarray` (N,)\n"
    "    Array of pixels (`np.int64`) which cover the box.\n"
    "    (if return_pixel_ranges is False) or\n"
    "pixel_ranges : `np.ndarray` (M, 2)\n"
    "    Array of pixel ranges, [lo, high), which cover the box.\n"
    "\n"
    "Raises\n"
    "------\n"
    "ValueError\n"
    "    If positions are out of range, or fact is not allowed.\n"
    "RuntimeError\n"
    "    If query_box has an internal error.\n"
    "\n"
    "Notes\n"
    "-----\n"
    "This method runs natively only with nest ordering. If called with ring\n"
    "ordering then a ResourceWarning is emitted and the pixel numbers will be\n"
    "converted to ring and sorted before output.\n"
    "For inclusive=True, the algorithm may return some pixels which do not overlap\n"
    "with the box. Higher fact values result in fewer false positives at the\n"
    "expense of increased run time.\n");

// Does the longitude range cover (at least) the full circle?  The small tolerance allows
// for rounding in the difference.
static bool is_full_circle(double lon0, double lon1, double circle) {
    return (lon1 - lon0) >= circle * (1.0 - 1e-14);
}

// Do the longitudes wrap to the same value, for a range which is not the full circle?  This is
// checked before wrapping, because rounding could then turn it into (almost) the full circle.
static bool is_zero_width(double lon0, double lon1, double circle) {
    return (lon1 <= lon0) && fabs(remainder(lon1 - lon0, circle)) <= circle * 1e-14;
}

static PyObject *query_box_meth(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    int64_t nside;
    double a0, a1, b0, b1;
    int inclusive = 0;
    long fact = 4;
    int nest = 1;
    int lonlat = 1;
    int degrees = 1;
    const char *query_frame_str = "equatorial";
    const char *pixel_frame_str = "equatorial";
    int return_pixel_ranges = 0;
    static char *kwlist[] = {"nside",
                             "a0",
                             "a1",
                             "b0",
                             "b1",
                             "inclusive",
                             "fact",
                             "nest",
                             "lonlat",
                             "degrees",
                             "query_frame",
                             "pixel_frame",
                             "return_pixel_ranges",
                             NULL};

    char err[ERR_SIZE];
    int status = 1;
    i64rangeset *pixset = NULL;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Ldddd|plpppssp", kwlist, &nside, &a0, &a1,
                                     &b0, &b1, &inclusive, &fact, &nest, &lonlat, &degrees,
                                     &query_frame_str, &pixel_frame_str, &return_pixel_ranges))
        goto fail;

    if (return_pixel_ranges & ~nest) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Can only use return_pixel_ranges with nest ordering.");
        goto fail;
    }

    hpg_frame_t query_frame, pixel_frame;
    if (!hpg_frame_from_string(query_frame_str, &query_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown query_frame '%s'.", query_frame_str);
        goto fail;
    }
    if (!hpg_frame_from_string(pixel_frame_str, &pixel_frame)) {
        PyErr_Format(PyExc_ValueError, "Unknown pixel_frame '%s'.", pixel_frame_str);
        goto fail;
    }

    double theta0, theta1, phi0, phi1;
    bool full_lon = false, zero_lon = false;
    if (lonlat) {
        full_lon = is_full_circle(a0, a1, degrees ? 360.0 : HPG_TWO_PI);
        zero_lon = is_zero_width(a0, a1, degrees ? 360.0 : HPG_TWO_PI);
        if (b0 > b1) {
            PyErr_SetString(PyExc_ValueError, "b1/lat1 must be >= b0/lat0.");
            goto fail;
        }
        // Swap theta ordering.
        if (!hpgeom_lonlat_to_thetaphi(a0, b0, &theta1, &phi0, (bool)degrees, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        if (!hpgeom_lonlat_to_thetaphi(a1, b1, &theta0, &phi1, (bool)degrees, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    } else {
        full_lon = is_full_circle(b0, b1, HPG_TWO_PI);
        zero_lon = is_zero_width(b0, b1, HPG_TWO_PI);
        if (a0 > a1) {
            PyErr_SetString(PyExc_ValueError, "a1/colatitude1 must be <= a0/colatitude0.");
            goto fail;
        }
        if (!hpgeom_check_theta_phi(a0, b0, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        theta0 = a0;
        phi0 = hpgeom_wrap_phi(b0);
        if (!hpgeom_check_theta_phi(a1, b1, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
        theta1 = a1;
        phi1 = hpgeom_wrap_phi(b1);
    }

    if (!nest) {
        PyErr_WarnEx(PyExc_ResourceWarning,
                     "query_box natively supports nest ordering.  Result will be "
                     "converted from nest->ring and sorted",
                     0);
    }

    if (!hpgeom_check_nside(nside, NEST, err)) {
        PyErr_SetString(PyExc_ValueError, err);
        goto fail;
    }
    healpix_info hpx = healpix_info_from_nside(nside, NEST);

    pixset = i64rangeset_new(&status, err);
    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    if (!inclusive) {
        fact = 0;
    } else {
        if (!hpgeom_check_fact(&hpx, fact, err)) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

    if (phi0 == phi1 && !full_lon) zero_lon = true;

    // A box without any area does not contain or overlap with any pixels.
    if (theta0 != theta1 && !zero_lon) {
        NPY_BEGIN_ALLOW_THREADS

        double p[3] = {0.0, 0.0, 1.0};
        double n0[3] = {-hpg_sin(phi0), hpg_cos(phi0), 0.0};
        double n1[3] = {-hpg_sin(phi1), hpg_cos(phi1), 0.0};
        double phim = phi0 + 0.5 * fmodulo(phi1 - phi0, HPG_TWO_PI);
        double m[3] = {hpg_cos(phim), hpg_sin(phim), 0.0};
        bool lune_union = (fmodulo(phi1 - phi0, HPG_TWO_PI) > HPG_PI);

        // Handle rotation if necessary.
        if (!hpg_frame_is_identity(query_frame, pixel_frame)) {
            double R[3][3];

            hpg_frame_rotation(query_frame, pixel_frame, R);
            hpg_rotate_vec(R, p, p);
            hpg_rotate_vec(R, n0, n0);
            hpg_rotate_vec(R, n1, n1);
            hpg_rotate_vec(R, m, m);
        }

        query_box_vec(&hpx, p, theta0, theta1, n0, n1, m, lune_union, full_lon,
                      0.5 * fmodulo(phi1 - phi0, HPG_TWO_PI), fact, pixset, &status, err);

        NPY_END_ALLOW_THREADS
    }

    if (!status) {
        PyErr_SetString(PyExc_RuntimeError, err);
        goto fail;
    }

    PyObject *return_arr = create_query_return_arr(pixset, return_pixel_ranges, !nest, &hpx);

    i64rangeset_delete(pixset);

    return PyArray_Return((PyArrayObject *)return_arr);

fail:
    i64rangeset_delete(pixset);

    return NULL;
}

PyDoc_STRVAR(nest_to_ring_doc,
             "nest_to_ring(nside, pix, n_threads=1)\n"
             "--\n\n"
             "Convert pixel number from nest to ring ordering.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR
             "pix : `int` or `np.ndarray` (N,)\n"
             "    The pixel numbers in nest scheme.\n" N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n"
             "pix : `int` or `np.ndarray` (N,)\n"
             "    The pixel numbers in ring scheme.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    Pixel or nside values are out of range.\n");

// Core processing logic for nest_to_ring - used by both single and multi-threaded paths
static bool nest_to_ring_iteration(NpyIter *iter, npy_intp start_idx, npy_intp end_idx,
                                   char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    const hpg_kernels *kernels = hpg_active_kernels;
    int64_t pixbuf[VEC_BLOCK], outbuf[VEC_BLOCK];

    hpx.nside = 0;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count;) {
            int n = get_block_size(dataptrarray[0], strides[0], j, count);
            if (!update_nside(&hpx, *(int64_t *)(dataptrarray[0] + j * strides[0]), NEST,
                              err)) {
                return false;
            }
            const int64_t *pix =
                gather_int64(dataptrarray[1] + j * strides[1], strides[1], n, pixbuf);
            char *out = dataptrarray[2] + j * strides[2];
            int64_t *outpix = OUTPUT_INT64(out, strides[2], outbuf);

            if (!kernels->check_pixels(pix, hpx.npix, n)) {
                set_pixel_error(&hpx, pix, n, err);
                return false;
            }

            kernels->nest_to_ring(hpx.nside, hpx.order, pix, outpix, n);
            scatter_int64(out, strides[2], n, outpix);
            j += n;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread
static void *nest_to_ring_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !nest_to_ring_iteration(td->iter, td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *nest_to_ring(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *nest_pix_obj = NULL;
    PyObject *nside_arr = NULL, *nest_pix_arr = NULL;
    PyObject *ring_pix_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int n_threads = 1;
    static char *kwlist[] = {"nside", "pix", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|i", kwlist, &nside_obj, &nest_pix_obj,
                                     &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    nest_pix_arr =
        PyArray_FROM_OTF(nest_pix_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nest_pix_arr == NULL) goto fail;

    // The input arrays are nside_arr (int64_t) and nest_pix_arr (int64_t).
    // The output array is ring_pix_arr (int64_t).
    PyArrayObject *op[3];
    npy_uint32 op_flags[3];
    PyArray_Descr *op_dtypes[3];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)nest_pix_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = NULL;
    op_flags[2] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[2] = PyArray_DescrFromType(NPY_INT64);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(3, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, pix arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], nest_to_ring_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !nest_to_ring_iteration(iter, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    ring_pix_arr = (PyObject *)NpyIter_GetOperandArray(iter)[2];
    Py_INCREF(ring_pix_arr);

    Py_DECREF(nside_arr);
    Py_DECREF(nest_pix_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return PyArray_Return((PyArrayObject *)ring_pix_arr);

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(nest_pix_arr);
    Py_XDECREF(ring_pix_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(ring_to_nest_doc,
             "ring_to_nest(nside, pix, n_threads=1)\n"
             "--\n\n"
             "Convert pixel number from ring to nest ordering.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR
             "pix : `int` or `np.ndarray` (N,)\n"
             "    The pixel numbers in ring scheme.\n" N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n"
             "pix : `int` or `np.ndarray` (N,)\n"
             "    The pixel numbers in nest scheme.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    Pixel or nside values are out of range.\n");

// Core processing logic for ring_to_nest - used by both single and multi-threaded paths
static bool ring_to_nest_iteration(NpyIter *iter, npy_intp start_idx, npy_intp end_idx,
                                   char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    const hpg_kernels *kernels = hpg_active_kernels;
    int64_t pixbuf[VEC_BLOCK], outbuf[VEC_BLOCK];

    hpx.nside = 0;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count;) {
            int n = get_block_size(dataptrarray[0], strides[0], j, count);
            if (!update_nside(&hpx, *(int64_t *)(dataptrarray[0] + j * strides[0]), NEST,
                              err)) {
                return false;
            }
            const int64_t *pix =
                gather_int64(dataptrarray[1] + j * strides[1], strides[1], n, pixbuf);
            char *out = dataptrarray[2] + j * strides[2];
            int64_t *outpix = OUTPUT_INT64(out, strides[2], outbuf);

            if (!kernels->check_pixels(pix, hpx.npix, n)) {
                set_pixel_error(&hpx, pix, n, err);
                return false;
            }

            if (kernels->ring_to_nest != NULL) {
                kernels->ring_to_nest(hpx.nside, hpx.order, pix, outpix, n);
            } else {
                for (int i = 0; i < n; i++) outpix[i] = ring2nest(&hpx, pix[i]);
            }
            scatter_int64(out, strides[2], n, outpix);
            j += n;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread (reuses ThreadData)
static void *ring_to_nest_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !ring_to_nest_iteration(td->iter, td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *ring_to_nest(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *ring_pix_obj = NULL;
    PyObject *nside_arr = NULL, *ring_pix_arr = NULL;
    PyObject *nest_pix_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int n_threads = 1;
    static char *kwlist[] = {"nside", "pix", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|i", kwlist, &nside_obj, &ring_pix_obj,
                                     &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    ring_pix_arr =
        PyArray_FROM_OTF(ring_pix_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (ring_pix_arr == NULL) goto fail;

    // The input arrays are nside_arr (int64_t) and ring_pix_arr (int64_t).
    // The output array is nest_pix_arr (int64_t).
    PyArrayObject *op[3];
    npy_uint32 op_flags[3];
    PyArray_Descr *op_dtypes[3];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)ring_pix_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = NULL;
    op_flags[2] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[2] = PyArray_DescrFromType(NPY_INT64);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(3, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, pix arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            // These fields aren't used by ring_to_nest_iteration, but we need to
            // initialize them to avoid potential issues
            thread_data[t].lonlat = 0;
            thread_data[t].nest = 0;
            thread_data[t].degrees = 0;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], ring_to_nest_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !ring_to_nest_iteration(iter, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    nest_pix_arr = (PyObject *)NpyIter_GetOperandArray(iter)[2];
    Py_INCREF(nest_pix_arr);

    Py_DECREF(nside_arr);
    Py_DECREF(ring_pix_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return PyArray_Return((PyArrayObject *)nest_pix_arr);

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(ring_pix_arr);
    Py_XDECREF(nest_pix_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(
    boundaries_doc,
    "boundaries(nside, pix, step=1, nest=True, lonlat=True, degrees=True, n_threads=1)\n"
    "--\n\n"
    "Returns an array containing lon/lat or colatitude/longitude to the\n"
    "boundary of the given pixel(s).\n"
    "\n"
    "The returned arrays have the shape (4*step) or (npixel, 4*step).\n"
    "In order to get coordinates for just the corners, specify step=1.\n"
    "\n"
    "Parameters\n"
    "----------\n" NSIDE_DOC_PAR PIX_DOC_PAR
    "step : `int`, optional\n"
    "    Number of steps for each side of the pixel.\n" NEST_DOC_PAR LONLAT_DOC_PAR
        DEGREES_DOC_PAR N_THREADS_PAR
    "\n"
    "Returns\n"
    "-------\n"
    "a, b : `np.ndarray` (4*step,) or (N, 4*step,)\n" AB_DOC_DESCR
    "\n"
    "Raises\n"
    "------\n"
    "ValueError\n"
    "    If pixel values are out of range, or nside, pix arrays are not\n"
    "    compatible, or step is not positive.\n");

// Core processing logic for boundaries - used by both single and multi-threaded paths
static bool boundaries_iteration(NpyIter *iter, int lonlat, int nest, int degrees,
                                 int64_t step, double *as, double *bs, npy_intp start_idx,
                                 npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    int64_t last_nside = -1;
    bool started = false;
    enum Scheme scheme = nest ? NEST : RING;
    pointingarr *ptg_arr = NULL;
    int status;

    // Allocate pointingarr for this thread
    ptg_arr = pointingarr_new(4 * step, &status, err);
    if (!status) {
        return false;
    }

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        pointingarr_delete(ptg_arr);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        pointingarr_delete(ptg_arr);
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;
        npy_intp start = NpyIter_GetIterIndex(iter);

        for (npy_intp j = 0; j < count; j++) {
            int64_t *nside = (int64_t *)(dataptrarray[0] + j * strides[0]);
            int64_t *pix = (int64_t *)(dataptrarray[1] + j * strides[1]);

            // Re-initialize healpix_info when nside changes
            if ((!started) || (*nside != last_nside)) {
                if (!hpgeom_check_nside(*nside, scheme, err)) {
                    pointingarr_delete(ptg_arr);
                    return false;
                }
                hpx = healpix_info_from_nside(*nside, scheme);
                last_nside = *nside;
                started = true;
            }

            if (!hpgeom_check_pixel(&hpx, *pix, err)) {
                pointingarr_delete(ptg_arr);
                return false;
            }

            boundaries(&hpx, *pix, step, ptg_arr, &status);
            if (!status) {
                snprintf(err, ERR_SIZE, "boundaries() failed");
                pointingarr_delete(ptg_arr);
                return false;
            }

            for (size_t i = 0; i < ptg_arr->size; i++) {
                size_t index = ptg_arr->size * (start + j) + i;
                if (lonlat) {
                    // We can skip error checking since theta/phi will always be
                    // within range on output.
                    hpgeom_thetaphi_to_lonlat(ptg_arr->data[i].theta, ptg_arr->data[i].phi,
                                              &as[index], &bs[index], (bool)degrees, false,
                                              err);
                } else {
                    as[index] = ptg_arr->data[i].theta;
                    bs[index] = ptg_arr->data[i].phi;
                }
            }
        }
    } while (iternext(iter));

    pointingarr_delete(ptg_arr);
    return true;
}

// Worker function for each thread
static void *boundaries_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !boundaries_iteration(td->iter, td->lonlat, td->nest, td->degrees, td->step,
                                       (double *)td->data0, (double *)td->data1, td->start_idx,
                                       td->end_idx, td->err);
    return NULL;
}

static PyObject *boundaries_meth(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *pix_obj = NULL;
    PyObject *nside_arr = NULL, *pix_arr = NULL;
    PyObject *a_arr = NULL, *b_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int lonlat = 1;
    int nest = 1;
    int degrees = 1;
    long long step = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "pix",     "step",      "lonlat",
                             "nest",  "degrees", "n_threads", NULL};

    double *as = NULL, *bs = NULL;
    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|Lpppi", kwlist, &nside_obj, &pix_obj,
                                     &step, &lonlat, &nest, &degrees, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    pix_arr = PyArray_FROM_OTF(pix_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (pix_arr == NULL) goto fail;

    if (step < 1) {
        PyErr_SetString(PyExc_ValueError, "step must be positive.");
        goto fail;
    }
    if (step > INT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "step is too large.");
        goto fail;
    }

    if (PyArray_NDIM((PyArrayObject *)pix_arr) > 1) {
        PyErr_SetString(PyExc_ValueError, "pix array must be at most 1D.");
        goto fail;
    }

    // The input arrays are nside_arr (int64_t) and pix_arr (int64_t).
    // We are allocating our own output arrays.
    PyArrayObject *op[2];
    npy_uint32 op_flags[2];
    PyArray_Descr *op_dtypes[2];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)pix_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(2, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, pix arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);
    int ndims = NpyIter_GetNDim(iter);

    // Allocate output arrays
    if (ndims == 0) {
        npy_intp dims[1];
        dims[0] = 4 * step;
        a_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
        if (a_arr == NULL) goto fail;
        b_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
        if (b_arr == NULL) goto fail;
    } else {
        npy_intp dims[2];
        dims[0] = iter_size;
        dims[1] = 4 * step;
        a_arr = PyArray_SimpleNew(2, dims, NPY_FLOAT64);
        if (a_arr == NULL) goto fail;
        b_arr = PyArray_SimpleNew(2, dims, NPY_FLOAT64);
        if (b_arr == NULL) goto fail;
    }
    as = (double *)PyArray_DATA((PyArrayObject *)a_arr);
    bs = (double *)PyArray_DATA((PyArrayObject *)b_arr);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < (MIN_CHUNK_SIZE / step)) {
            n_threads = iter_size / (MIN_CHUNK_SIZE / step);
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = lonlat;
            thread_data[t].nest = nest;
            thread_data[t].degrees = degrees;
            thread_data[t].step = step;
            thread_data[t].data0 = (void *)as;
            thread_data[t].data1 = (void *)bs;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], boundaries_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !boundaries_iteration(iter, lonlat, nest, degrees, step, as, bs, 0,
                                            iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    Py_DECREF(nside_arr);
    Py_DECREF(pix_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    PyObject *retval = PyTuple_New(2);
    PyTuple_SET_ITEM(retval, 0, PyArray_Return((PyArrayObject *)a_arr));
    PyTuple_SET_ITEM(retval, 1, PyArray_Return((PyArrayObject *)b_arr));

    return retval;

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(pix_arr);
    Py_XDECREF(a_arr);
    Py_XDECREF(b_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(vector_to_pixel_doc,
             "vector_to_pixel(nside, x, y, z, nest=True, n_threads=1)\n"
             "--\n\n"
             "Convert vectors to pixels.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR
             "x : `float` or `np.ndarray` (N,)\n"
             "    x coordinates for vectors.\n"
             "y : `float` or `np.ndarray` (N,)\n"
             "    y coordinates for vectors.\n"
             "z : `float` or `np.ndarray` (N,)\n"
             "    z coordinates for vectors.\n" NEST_DOC_PAR N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n" PIX_DOC_PAR
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If vectors are not finite or have zero length, or arrays cannot be\n"
             "    broadcast together.\n");

// Core processing logic for vector_to_pixel - used by both single and multi-threaded paths
static bool vector_to_pixel_iteration(NpyIter *iter, int nest, npy_intp start_idx,
                                      npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    const hpg_kernels *kernels = hpg_active_kernels;
    double xbuf[VEC_BLOCK], ybuf[VEC_BLOCK], zbuf[VEC_BLOCK];
    int64_t pixbuf[VEC_BLOCK];
    enum Scheme scheme = nest ? NEST : RING;

    hpx.nside = 0;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count;) {
            int n = get_block_size(dataptrarray[0], strides[0], j, count);
            if (!update_nside(&hpx, *(int64_t *)(dataptrarray[0] + j * strides[0]), scheme,
                              err)) {
                return false;
            }
            const double *x =
                gather_double(dataptrarray[1] + j * strides[1], strides[1], n, xbuf);
            const double *y =
                gather_double(dataptrarray[2] + j * strides[2], strides[2], n, ybuf);
            const double *z =
                gather_double(dataptrarray[3] + j * strides[3], strides[3], n, zbuf);
            char *out = dataptrarray[4] + j * strides[4];
            int64_t *pix = OUTPUT_INT64(out, strides[4], pixbuf);

            if (!kernels->check_vectors(x, y, z, n)) {
                set_vector_error(x, y, z, n, err);
                return false;
            }

            kernels->vector_to_pixel(hpx.nside, hpx.order, nest, x, y, z, pix, n);
            scatter_int64(out, strides[4], n, pix);
            j += n;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread (reuses ThreadData)
static void *vector_to_pixel_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed =
        !vector_to_pixel_iteration(td->iter, td->nest, td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *vector_to_pixel(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *x_obj = NULL, *y_obj = NULL, *z_obj = NULL;
    PyObject *nside_arr = NULL, *x_arr = NULL, *y_arr = NULL, *z_arr = NULL;
    PyObject *pix_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int nest = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "x", "y", "z", "nest", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOO|pi", kwlist, &nside_obj, &x_obj,
                                     &y_obj, &z_obj, &nest, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    x_arr = PyArray_FROM_OTF(x_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (x_arr == NULL) goto fail;
    y_arr = PyArray_FROM_OTF(y_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (y_arr == NULL) goto fail;
    z_arr = PyArray_FROM_OTF(z_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (z_arr == NULL) goto fail;

    // The input arrays are nside_arr (int64_t), x_arr (double), y_arr (double),
    // z_arr (double).
    // The output array is pix_arr (int64_t).
    PyArrayObject *op[5];
    npy_uint32 op_flags[5];
    PyArray_Descr *op_dtypes[5];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)x_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = (PyArrayObject *)y_arr;
    op_flags[2] = NPY_ITER_READONLY;
    op_dtypes[2] = NULL;
    op[3] = (PyArrayObject *)z_arr;
    op_flags[3] = NPY_ITER_READONLY;
    op_dtypes[3] = NULL;
    op[4] = NULL;
    op_flags[4] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[4] = PyArray_DescrFromType(NPY_INT64);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(5, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, x, y, z arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = 0;  // Unused
            thread_data[t].nest = nest;
            thread_data[t].degrees = 0;  // Unused
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], vector_to_pixel_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !vector_to_pixel_iteration(iter, nest, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    pix_arr = (PyObject *)NpyIter_GetOperandArray(iter)[4];
    Py_INCREF(pix_arr);

    Py_DECREF(nside_arr);
    Py_DECREF(x_arr);
    Py_DECREF(y_arr);
    Py_DECREF(z_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return PyArray_Return((PyArrayObject *)pix_arr);

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(x_arr);
    Py_XDECREF(y_arr);
    Py_XDECREF(z_arr);
    Py_XDECREF(pix_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(pixel_to_vector_doc,
             "pixel_to_vector(nside, pix, nest=True, n_threads=1)\n"
             "--\n\n"
             "Convert pixels to vectors.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR PIX_DOC_PAR NEST_DOC_PAR N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n"
             "x : `float` or `np.ndarray` (N,)\n"
             "    x coordinates for vectors.\n"
             "y : `float` or `np.ndarray` (N,)\n"
             "    y coordinates for vectors.\n"
             "z : `float` or `np.ndarray` (N,)\n"
             "    z coordinates for vectors.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If pixel values are out of range, or nside and pix arrays are not\n"
             "    compatible.\n");

// Core processing logic for pixel_to_vector - used by both single and multi-threaded paths
static bool pixel_to_vector_iteration(NpyIter *iter, int nest, npy_intp start_idx,
                                      npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    const hpg_kernels *kernels = hpg_active_kernels;
    double xbuf[VEC_BLOCK], ybuf[VEC_BLOCK], zbuf[VEC_BLOCK];
    int64_t pixbuf[VEC_BLOCK];
    enum Scheme scheme = nest ? NEST : RING;

    hpx.nside = 0;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count;) {
            int n = get_block_size(dataptrarray[0], strides[0], j, count);
            if (!update_nside(&hpx, *(int64_t *)(dataptrarray[0] + j * strides[0]), scheme,
                              err)) {
                return false;
            }
            const int64_t *pix =
                gather_int64(dataptrarray[1] + j * strides[1], strides[1], n, pixbuf);
            char *outx = dataptrarray[2] + j * strides[2];
            char *outy = dataptrarray[3] + j * strides[3];
            char *outz = dataptrarray[4] + j * strides[4];
            double *x = OUTPUT_DOUBLE(outx, strides[2], xbuf);
            double *y = OUTPUT_DOUBLE(outy, strides[3], ybuf);
            double *z = OUTPUT_DOUBLE(outz, strides[4], zbuf);

            if (!kernels->check_pixels(pix, hpx.npix, n)) {
                set_pixel_error(&hpx, pix, n, err);
                return false;
            }

            kernels->pixel_to_vector(hpx.nside, hpx.order, nest, pix, x, y, z, n);
            scatter_double(outx, strides[2], n, x);
            scatter_double(outy, strides[3], n, y);
            scatter_double(outz, strides[4], n, z);
            j += n;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread (reuses ThreadData)
static void *pixel_to_vector_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed =
        !pixel_to_vector_iteration(td->iter, td->nest, td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *pixel_to_vector(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *pix_obj = NULL;
    PyObject *nside_arr = NULL, *pix_arr = NULL;
    PyObject *x_arr = NULL, *y_arr = NULL, *z_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int nest = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "pix", "nest", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|pi", kwlist, &nside_obj, &pix_obj,
                                     &nest, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    pix_arr = PyArray_FROM_OTF(pix_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (pix_arr == NULL) goto fail;

    // The input arrays are nside_arr (int64_t), pix_arr (int64_t).
    // The output arrays are x_arr (double), y_arr (double), z_arr (double).
    PyArrayObject *op[5];
    npy_uint32 op_flags[5];
    PyArray_Descr *op_dtypes[5];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)pix_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = NULL;
    op_flags[2] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[2] = PyArray_DescrFromType(NPY_DOUBLE);
    op[3] = NULL;
    op_flags[3] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[3] = PyArray_DescrFromType(NPY_DOUBLE);
    op[4] = NULL;
    op_flags[4] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[4] = PyArray_DescrFromType(NPY_DOUBLE);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(5, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, pix arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = 0;  // Unused
            thread_data[t].nest = nest;
            thread_data[t].degrees = 0;  // Unused
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], pixel_to_vector_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !pixel_to_vector_iteration(iter, nest, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    x_arr = (PyObject *)NpyIter_GetOperandArray(iter)[2];
    Py_INCREF(x_arr);
    y_arr = (PyObject *)NpyIter_GetOperandArray(iter)[3];
    Py_INCREF(y_arr);
    z_arr = (PyObject *)NpyIter_GetOperandArray(iter)[4];
    Py_INCREF(z_arr);

    Py_DECREF(nside_arr);
    Py_DECREF(pix_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    PyObject *retval = PyTuple_New(3);
    PyTuple_SET_ITEM(retval, 0, PyArray_Return((PyArrayObject *)x_arr));
    PyTuple_SET_ITEM(retval, 1, PyArray_Return((PyArrayObject *)y_arr));
    PyTuple_SET_ITEM(retval, 2, PyArray_Return((PyArrayObject *)z_arr));

    return retval;

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(x_arr);
    Py_XDECREF(y_arr);
    Py_XDECREF(z_arr);
    Py_XDECREF(pix_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(neighbors_doc,
             "neighbors(nside, pix, nest=True, n_threads=1)\n"
             "--\n\n"
             "Return 8 nearest neighbors for given pixels.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR PIX_DOC_PAR NEST_DOC_PAR N_THREADS_PAR
             "\n"
             "Returns\n"
             "-------\n"
             "neighbor_pixels : `np.ndarray` (8,) or (N, 8)\n"
             "    Pixel numbers of the SW, W, NW, N, NE, E, SE, and S neighbors.\n"
             "    If a neighbor does not exist (as can be the case for W, N, E, and S)\n"
             "    the corresponding pixel number will be -1.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If pixel is out of range, or nside, pix arrays are not compatible.\n");

// Core processing logic for neighbors - used by both single and multi-threaded paths
static bool neighbors_iteration(NpyIter *iter, int nest, int64_t *neighbor_pixels,
                                npy_intp start_idx, npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    int64_t last_nside = -1;
    bool started = false;
    enum Scheme scheme = nest ? NEST : RING;
    i64stack *neigh = NULL;
    int status;

    // Allocate i64stack for this thread
    neigh = i64stack_new(8, &status, err);
    if (!status) {
        return false;
    }
    i64stack_resize(neigh, 8, &status, err);
    if (!status) {
        i64stack_delete(neigh);
        return false;
    }

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        i64stack_delete(neigh);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        i64stack_delete(neigh);
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;
        npy_intp start = NpyIter_GetIterIndex(iter);

        for (npy_intp j = 0; j < count; j++) {
            int64_t *nside = (int64_t *)(dataptrarray[0] + j * strides[0]);
            int64_t *pix = (int64_t *)(dataptrarray[1] + j * strides[1]);

            // Re-initialize healpix_info when nside changes
            if ((!started) || (*nside != last_nside)) {
                if (!hpgeom_check_nside(*nside, scheme, err)) {
                    i64stack_delete(neigh);
                    return false;
                }
                hpx = healpix_info_from_nside(*nside, scheme);
                last_nside = *nside;
                started = true;
            }

            if (!hpgeom_check_pixel(&hpx, *pix, err)) {
                i64stack_delete(neigh);
                return false;
            }

            neighbors(&hpx, *pix, neigh, &status, err);
            if (!status) {
                i64stack_delete(neigh);
                return false;
            }

            for (size_t i = 0; i < neigh->size; i++) {
                size_t index = neigh->size * (start + j) + i;
                neighbor_pixels[index] = neigh->data[i];
            }
        }
    } while (iternext(iter));

    i64stack_delete(neigh);
    return true;
}

// Worker function for each thread
static void *neighbors_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !neighbors_iteration(td->iter, td->nest, (int64_t *)td->data0, td->start_idx,
                                      td->end_idx, td->err);
    return NULL;
}

static PyObject *neighbors_meth(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *pix_obj = NULL;
    PyObject *nside_arr = NULL, *pix_arr = NULL;
    PyObject *neighbor_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int nest = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "pix", "nest", "n_threads", NULL};

    int64_t *neighbor_pixels = NULL;
    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|pi", kwlist, &nside_obj, &pix_obj,
                                     &nest, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    pix_arr = PyArray_FROM_OTF(pix_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (pix_arr == NULL) goto fail;

    if (PyArray_NDIM((PyArrayObject *)pix_arr) > 1) {
        PyErr_SetString(PyExc_ValueError, "pix array must be at most 1D.");
        goto fail;
    }
    if (PyArray_NDIM((PyArrayObject *)nside_arr) > 1) {
        PyErr_SetString(PyExc_ValueError, "nside array must be at most 1D.");
        goto fail;
    }

    // The input arrays are nside_arr (int64_t) and pix_arr (int64_t).
    // We are allocating our own output arrays.
    PyArrayObject *op[2];
    npy_uint32 op_flags[2];
    PyArray_Descr *op_dtypes[2];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)pix_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(2, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, pix arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);
    int ndims = NpyIter_GetNDim(iter);

    // Allocate output array
    if (ndims == 0) {
        npy_intp dims[1];
        dims[0] = 8;
        neighbor_arr = PyArray_SimpleNew(1, dims, NPY_INT64);
    } else {
        npy_intp dims[2];
        dims[0] = iter_size;
        dims[1] = 8;
        neighbor_arr = PyArray_SimpleNew(2, dims, NPY_INT64);
    }
    if (neighbor_arr == NULL) goto fail;
    neighbor_pixels = (int64_t *)PyArray_DATA((PyArrayObject *)neighbor_arr);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].nest = nest;
            thread_data[t].data0 = (void *)neighbor_pixels;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], neighbors_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !neighbors_iteration(iter, nest, neighbor_pixels, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    Py_DECREF(nside_arr);
    Py_DECREF(pix_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return PyArray_Return((PyArrayObject *)neighbor_arr);

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(pix_arr);
    Py_XDECREF(neighbor_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(max_pixel_radius_doc,
             "max_pixel_radius(nside, degrees=True, n_threads=1)\n"
             "--\n\n"
             "Compute maximum angular distance between any pixel center and its corners.\n"
             "\n"
             "Parameters\n"
             "----------\n" NSIDE_DOC_PAR N_THREADS_PAR
             "degrees : `bool`, optional\n"
             "    If True, returns pixel radius in degrees, otherwise radians.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "radii : `np.ndarray` (N, ) or `float`\n"
             "    Angular distance(s) (in degrees or radians).\n");

// Core processing logic for max_pixel_radius - used by both single and multi-threaded paths
static bool max_pixel_radius_iteration(NpyIter *iter, int degrees, npy_intp start_idx,
                                       npy_intp end_idx, char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    healpix_info hpx;
    int64_t last_nside = -1;
    bool started = false;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;

        for (npy_intp j = 0; j < count; j++) {
            int64_t *nside = (int64_t *)(dataptrarray[0] + j * strides[0]);
            double *pixrad = (double *)(dataptrarray[1] + j * strides[1]);

            // Re-initialize healpix_info when nside changes
            if ((!started) || (*nside != last_nside)) {
                if (!hpgeom_check_nside(*nside, RING, err)) {
                    return false;
                }
                hpx = healpix_info_from_nside(*nside, RING);
                last_nside = *nside;
                started = true;
            }

            *pixrad = max_pixrad(&hpx);
            if (degrees) *pixrad *= HPG_R2D;
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread (reuses ThreadData)
static void *max_pixel_radius_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !max_pixel_radius_iteration(td->iter, td->degrees, td->start_idx, td->end_idx,
                                             td->err);
    return NULL;
}

static PyObject *max_pixel_radius(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL;
    PyObject *nside_arr = NULL;
    PyObject *pixrad_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int degrees = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "degrees", "n_threads", NULL};

    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|pi", kwlist, &nside_obj, &degrees,
                                     &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;

    // The input array is nside_arr (int64_t).
    // The output array is pixrad_arr (double).
    PyArrayObject *op[2];
    npy_uint32 op_flags[2];
    PyArray_Descr *op_dtypes[2];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = NULL;
    op_flags[1] = NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE;
    op_dtypes[1] = PyArray_DescrFromType(NPY_DOUBLE);

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(2, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError, "nside array could not be processed.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = 0;  // Unused
            thread_data[t].nest = 0;    // Unused
            thread_data[t].degrees = degrees;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], max_pixel_radius_worker, &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path: set to the full range 0, iter_size.
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !max_pixel_radius_iteration(iter, degrees, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    pixrad_arr = (PyObject *)NpyIter_GetOperandArray(iter)[1];
    Py_INCREF(pixrad_arr);

    Py_DECREF(nside_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return PyArray_Return((PyArrayObject *)pixrad_arr);

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(pixrad_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(
    get_interpolation_weights_doc,
    "get_interpolation_weights(nside, a, b, nest=True, lonlat=True, degrees=True, "
    "n_threads=1)\n"
    "--\n\n"
    "Return the 4 closest pixels and weights to perform bilinear interpolation along\n"
    "latitude and longitude.\n"
    "\n"
    "Parameters\n"
    "----------\n" NSIDE_DOC_PAR AB_DOC_PAR NEST_DOC_PAR LONLAT_DOC_PAR
        DEGREES_DOC_PAR N_THREADS_PAR
    "\n"
    "Returns\n"
    "-------\n"
    "pixels : `np.ndarray` (N, 4)\n"
    "    Array of pixels (`np.int64`), each set of 4 can be used to do bilinear\n"
    "    interpolation of a map.\n"
    "weights : `np.ndarray` (N, 4)\n"
    "    Array of weiaghts (`np.float64`), each set of 4 corresponds with the pixels.\n");

// Core processing logic for get_interpolation_weights - used by both single and multi-threaded
// paths
static bool get_interpolation_weights_iteration(NpyIter *iter, int lonlat, int nest,
                                                int degrees, int64_t *pixels, double *weights,
                                                npy_intp start_idx, npy_intp end_idx,
                                                char *err) {
    NpyIter_IterNextFunc *iternext;
    char **dataptrarray;
    npy_intp *strides, *countptr;
    char *errmsg;
    double theta, phi;
    healpix_info hpx;
    int64_t last_nside = -1;
    bool started = false;
    enum Scheme scheme = nest ? NEST : RING;

    // For ranged iteration, reset to the specified range
    if (NpyIter_ResetToIterIndexRange(iter, start_idx, end_idx, &errmsg) != NPY_SUCCEED) {
        snprintf(err, ERR_SIZE, "%s", errmsg);
        return false;
    }

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) {
        snprintf(err, ERR_SIZE, "Failed to get iterator next function");
        return false;
    }

    dataptrarray = NpyIter_GetDataPtrArray(iter);
    strides = NpyIter_GetInnerStrideArray(iter);
    countptr = NpyIter_GetInnerLoopSizePtr(iter);

    do {
        npy_intp count = *countptr;
        npy_intp start = NpyIter_GetIterIndex(iter);

        for (npy_intp j = 0; j < count; j++) {
            int64_t *nside = (int64_t *)(dataptrarray[0] + j * strides[0]);
            double *a = (double *)(dataptrarray[1] + j * strides[1]);
            double *b = (double *)(dataptrarray[2] + j * strides[2]);

            // Re-initialize healpix_info when nside changes
            if ((!started) || (*nside != last_nside)) {
                if (!hpgeom_check_nside(*nside, scheme, err)) {
                    return false;
                }
                hpx = healpix_info_from_nside(*nside, scheme);
                last_nside = *nside;
                started = true;
            }

            // Convert angles
            if (lonlat) {
                if (!hpgeom_lonlat_to_thetaphi(*a, *b, &theta, &phi, (bool)degrees, err)) {
                    return false;
                }
            } else {
                if (!hpgeom_check_theta_phi(*a, *b, err)) {
                    return false;
                }
                theta = *a;
                phi = hpgeom_wrap_phi(*b);
            }

            // Get current index and compute interpolation weights
            size_t index = 4 * (start + j);
            get_interpol(&hpx, theta, phi, &pixels[index], &weights[index]);
        }
    } while (iternext(iter));

    return true;
}

// Worker function for each thread
static void *get_interpolation_weights_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    td->failed = !get_interpolation_weights_iteration(
        td->iter, td->lonlat, td->nest, td->degrees, (int64_t *)td->data0, (double *)td->data1,
        td->start_idx, td->end_idx, td->err);
    return NULL;
}

static PyObject *get_interpolation_weights(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *nside_obj = NULL, *a_obj = NULL, *b_obj = NULL;
    PyObject *nside_arr = NULL, *a_arr = NULL, *b_arr = NULL;
    PyObject *pix_arr = NULL;
    PyObject *wgt_arr = NULL;

    NpyIter *iter = NULL;
    thread_handle_t *threads = NULL;
    ThreadData *thread_data = NULL;

    int lonlat = 1;
    int nest = 1;
    int degrees = 1;
    int n_threads = 1;
    static char *kwlist[] = {"nside", "a",       "b",         "lonlat",
                             "nest",  "degrees", "n_threads", NULL};

    int64_t *pixels = NULL;
    double *weights = NULL;
    char err[ERR_SIZE];
    bool loop_failed = false;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|pppi", kwlist, &nside_obj, &a_obj,
                                     &b_obj, &lonlat, &nest, &degrees, &n_threads))
        goto fail;

    nside_arr =
        PyArray_FROM_OTF(nside_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (nside_arr == NULL) goto fail;
    a_arr = PyArray_FROM_OTF(a_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (a_arr == NULL) goto fail;
    b_arr = PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (b_arr == NULL) goto fail;

    if (PyArray_NDIM((PyArrayObject *)a_arr) > 1) {
        PyErr_SetString(PyExc_ValueError, "a array must be at most 1D.");
        goto fail;
    }
    if (PyArray_NDIM((PyArrayObject *)a_arr) != PyArray_NDIM((PyArrayObject *)b_arr)) {
        PyErr_SetString(PyExc_ValueError,
                        "a and b arrays must have same number of dimensions.");
        goto fail;
    }

    // The input arrays are nside_arr (int64_t), a_arr (double), and b_arr (double).
    // We are allocating our own output arrays.
    PyArrayObject *op[3];
    npy_uint32 op_flags[3];
    PyArray_Descr *op_dtypes[3];

    op[0] = (PyArrayObject *)nside_arr;
    op_flags[0] = NPY_ITER_READONLY;
    op_dtypes[0] = NULL;
    op[1] = (PyArrayObject *)a_arr;
    op_flags[1] = NPY_ITER_READONLY;
    op_dtypes[1] = NULL;
    op[2] = (PyArrayObject *)b_arr;
    op_flags[2] = NPY_ITER_READONLY;
    op_dtypes[2] = NULL;

    npy_uint32 iter_flags =
        NPY_ITER_ZEROSIZE_OK | NPY_ITER_RANGED | NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP;
    if (n_threads > 1) {
        iter_flags |= NPY_ITER_DELAY_BUFALLOC;
    }

    iter = NpyIter_MultiNew(3, op, iter_flags, NPY_KEEPORDER, NPY_NO_CASTING, op_flags,
                            op_dtypes);
    if (iter == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "nside, a, b arrays could not be broadcast together.");
        goto fail;
    }

    npy_intp iter_size = NpyIter_GetIterSize(iter);
    int ndims = NpyIter_GetNDim(iter);

    // Allocate output arrays
    if (ndims == 0) {
        npy_intp dims[1];
        dims[0] = 4;
        pix_arr = PyArray_SimpleNew(1, dims, NPY_INT64);
        if (pix_arr == NULL) goto fail;
        wgt_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
        if (wgt_arr == NULL) goto fail;
    } else {
        npy_intp dims[2];
        dims[0] = iter_size;
        dims[1] = 4;
        pix_arr = PyArray_SimpleNew(2, dims, NPY_INT64);
        if (pix_arr == NULL) goto fail;
        wgt_arr = PyArray_SimpleNew(2, dims, NPY_FLOAT64);
        if (wgt_arr == NULL) goto fail;
    }
    pixels = (int64_t *)PyArray_DATA((PyArrayObject *)pix_arr);
    weights = (double *)PyArray_DATA((PyArrayObject *)wgt_arr);

    if (iter_size == 0) {
        goto cleanup;
    }

    if (n_threads > 1) {
        // Don't use threading if chunks would be too small
        if (iter_size / n_threads < MIN_CHUNK_SIZE) {
            n_threads = iter_size / MIN_CHUNK_SIZE;
        }
    }

    if (n_threads > 1) {
        // Multi-threaded path
        if (n_threads > iter_size) {
            n_threads = iter_size;
        }

        threads = malloc(n_threads * sizeof(thread_handle_t));
        thread_data = calloc(n_threads, sizeof(ThreadData));

        if (threads == NULL || thread_data == NULL) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate thread resources");
            goto fail;
        }

        // Create iterator copies (with GIL held)
        thread_data[0].iter = iter;
        for (int t = 1; t < n_threads; t++) {
            thread_data[t].iter = NpyIter_Copy(iter);
            if (thread_data[t].iter == NULL) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to copy iterator for threading");
                goto fail;
            }
        }

        // Divide work among threads
        npy_intp chunk_size = iter_size / n_threads;
        npy_intp remainder = iter_size % n_threads;
        bool thread_creation_failed = false;
        int n_started = 0;

        for (int t = 0; t < n_threads; t++) {
            thread_data[t].start_idx = t * chunk_size + (t < remainder ? t : remainder);
            thread_data[t].end_idx =
                thread_data[t].start_idx + chunk_size + (t < remainder ? 1 : 0);
            thread_data[t].lonlat = lonlat;
            thread_data[t].nest = nest;
            thread_data[t].degrees = degrees;
            thread_data[t].data0 = (void *)pixels;
            thread_data[t].data1 = (void *)weights;
            thread_data[t].failed = false;
            thread_data[t].err[0] = '\0';
        }

        NPY_BEGIN_ALLOW_THREADS

        for (int t = 0; t < n_threads; t++) {
            if (thread_create(&threads[t], get_interpolation_weights_worker,
                              &thread_data[t]) != 0) {
                thread_creation_failed = true;
                snprintf(thread_data[t].err, ERR_SIZE, "Failed to create thread %d", t);
                break;
            }
            n_started++;
        }

        for (int t = 0; t < n_started; t++) {
            thread_join(threads[t]);
        }

        NPY_END_ALLOW_THREADS

        if (thread_creation_failed) {
            PyErr_SetString(PyExc_RuntimeError, thread_data[n_started].err);
            goto fail;
        }

        // Check for errors
        for (int t = 0; t < n_threads; t++) {
            if (thread_data[t].failed) {
                PyErr_SetString(PyExc_ValueError, thread_data[t].err);
                goto fail;
            }
        }

    } else {
        // Single-threaded path
        NPY_BEGIN_ALLOW_THREADS

        loop_failed = !get_interpolation_weights_iteration(iter, lonlat, nest, degrees, pixels,
                                                           weights, 0, iter_size, err);

        NPY_END_ALLOW_THREADS

        if (loop_failed) {
            PyErr_SetString(PyExc_ValueError, err);
            goto fail;
        }
    }

cleanup:
    Py_DECREF(nside_arr);
    Py_DECREF(a_arr);
    Py_DECREF(b_arr);
    if (NpyIter_Deallocate(iter) != NPY_SUCCEED) {
        iter = NULL;
        goto fail;
    }
    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    PyObject *retval = PyTuple_New(2);
    PyTuple_SET_ITEM(retval, 0, PyArray_Return((PyArrayObject *)pix_arr));
    PyTuple_SET_ITEM(retval, 1, PyArray_Return((PyArrayObject *)wgt_arr));

    return retval;

fail:
    Py_XDECREF(nside_arr);
    Py_XDECREF(a_arr);
    Py_XDECREF(b_arr);
    Py_XDECREF(pix_arr);
    Py_XDECREF(wgt_arr);
    if (iter != NULL) {
        NpyIter_Deallocate(iter);
    }

    if (thread_data != NULL) {
        for (int t = 1; t < n_threads; t++) {
            if (thread_data[t].iter != NULL) {
                NpyIter_Deallocate(thread_data[t].iter);
            }
        }
        free(thread_data);
    }
    if (threads != NULL) free(threads);

    return NULL;
}

PyDoc_STRVAR(pixel_ranges_to_pixels_doc,
             "pixel_ranges_to_pixels(pixel_ranges, inclusive=False)\n"
             "--\n\n"
             "Convert (M, 2) array of pixel ranges to an array of pixels.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "pixel_ranges : `np.ndarray` (M, 2)\n"
             "    Array of pixel ranges, [lo, high) (if inclusive=False) or\n"
             "    [lo, high] (if inclusive=True).\n"
             "\n"
             "Returns\n"
             "-------\n"
             "pixels : `np.ndarray` (N,)\n"
             "    Array of pixels.\n");

static PyObject *pixel_ranges_to_pixels(PyObject *dummy, PyObject *args, PyObject *kwargs) {
    PyObject *pixel_ranges_obj = NULL;
    PyObject *pixel_ranges_arr = NULL;
    PyObject *pix_arr = NULL;
    int inclusive = 0;
    static char *kwlist[] = {"pixel_ranges", "inclusive", NULL};
    NpyIter *iter = NULL;
    NpyIter_IterNextFunc *iternext;
    char **dataptr;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|p", kwlist, &pixel_ranges_obj,
                                     &inclusive))
        goto fail;

    pixel_ranges_arr = PyArray_FROM_OTF(pixel_ranges_obj, NPY_INT64,
                                        NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSUREARRAY);
    if (pixel_ranges_arr == NULL) goto fail;

    if ((PyArray_NDIM((PyArrayObject *)pixel_ranges_arr) != 2) ||
        (PyArray_DIM((PyArrayObject *)pixel_ranges_arr, 1) != 2)) {
        PyErr_SetString(PyExc_ValueError, "pixel_ranges must be 2D, with shape (M, 2).");
        goto fail;
    }

    if (PyArray_SIZE((PyArrayObject *)pixel_ranges_arr) == 0) {
        npy_intp dims[1];
        dims[0] = 0;

        pix_arr = PyArray_SimpleNew(1, dims, NPY_INT64);
        if (pix_arr == NULL) goto fail;

        goto succeed;
    }

    iter = NpyIter_New((PyArrayObject *)pixel_ranges_arr,
                       NPY_ITER_READONLY | NPY_ITER_MULTI_INDEX, NPY_KEEPORDER, NPY_NO_CASTING,
                       NULL);
    if (iter == NULL) goto fail;
    // We don't want to iterate over the second axis.
    if (NpyIter_RemoveAxis(iter, 1) == NPY_FAIL) goto fail;

    iternext = NpyIter_GetIterNext(iter, NULL);
    if (iternext == NULL) goto fail;

    dataptr = NpyIter_GetDataPtrArray(iter);

    // We first loop over to count the number of pixels in the output,
    // and check that the pixel_ranges are valid.
    npy_intp dims[1];
    dims[0] = 0;

    // Check for zero-size before entering loop.
    if (NpyIter_GetIterSize(iter) > 0) {
        do {
            int64_t *data = (int64_t *)*dataptr;

            if (*(data + 1) < *data) {
                PyErr_SetString(PyExc_ValueError,
                                "pixel_ranges[:, 0] must all be <= pixel_ranges[:, 1]");
                goto fail;
            }

            dims[0] += (*(data + 1) - *data) + inclusive;
        } while (iternext(iter));
    }

    // Create the output array
    pix_arr = PyArray_SimpleNew(1, dims, NPY_INT64);
    if (pix_arr == NULL) goto fail;

    int64_t *pix_data = (int64_t *)PyArray_DATA((PyArrayObject *)pix_arr);

    // Reset the iterator and loop to expand pixels.
    if (NpyIter_Reset(iter, NULL) == NPY_FAIL) goto fail;

    size_t counter = 0;

    // Check for zero-size before entering loop.
    if (NpyIter_GetIterSize(iter) > 0) {
        do {
            int64_t *data = (int64_t *)*dataptr;

            for (int64_t pix = *data; pix < (*(data + 1) + inclusive); pix++) {
                pix_data[counter++] = pix;
            }
        } while (iternext(iter));
    }

succeed:

    Py_DECREF(pixel_ranges_arr);
    if (iter != NULL) NpyIter_Deallocate(iter);

    return PyArray_Return((PyArrayObject *)pix_arr);

fail:
    Py_XDECREF(pixel_ranges_arr);
    if (iter != NULL) NpyIter_Deallocate(iter);
    Py_XDECREF(pix_arr);

    return NULL;
}

PyDoc_STRVAR(thetaphi_to_vector_doc,
             "_thetaphi_to_vector(theta, phi)\n"
             "--\n\n"
             "Convert one-dimensional arrays of co-latitude/longitude (in radians) to unit\n"
             "vectors. There are no checks that theta is in range.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "vec : `np.ndarray` (3, N)\n");

static PyObject *thetaphi_to_vector_meth(PyObject *dummy, PyObject *args) {
    PyObject *theta_obj = NULL, *phi_obj = NULL;
    PyArrayObject *theta_arr = NULL, *phi_arr = NULL, *vec_arr = NULL;

    if (!PyArg_ParseTuple(args, "OO", &theta_obj, &phi_obj)) return NULL;
    theta_arr =
        (PyArrayObject *)PyArray_FROMANY(theta_obj, NPY_DOUBLE, 1, 1, NPY_ARRAY_IN_ARRAY);
    if (theta_arr == NULL) goto fail;
    phi_arr = (PyArrayObject *)PyArray_FROMANY(phi_obj, NPY_DOUBLE, 1, 1, NPY_ARRAY_IN_ARRAY);
    if (phi_arr == NULL) goto fail;
    npy_intp size = PyArray_DIM(theta_arr, 0);
    if (PyArray_DIM(phi_arr, 0) != size) {
        PyErr_SetString(PyExc_ValueError, "theta and phi must have the same size.");
        goto fail;
    }
    npy_intp dims[2] = {3, size};
    vec_arr = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (vec_arr == NULL) goto fail;

    const double *theta = (const double *)PyArray_DATA(theta_arr);
    const double *phi = (const double *)PyArray_DATA(phi_arr);
    double *x = (double *)PyArray_DATA(vec_arr);
    const hpg_kernels *kernels = hpg_active_kernels;

    Py_BEGIN_ALLOW_THREADS;
    for (npy_intp j = 0; j < size; j += VEC_BLOCK) {
        int n = (size - j < VEC_BLOCK) ? (int)(size - j) : VEC_BLOCK;
        double buffer[VEC_BLOCK];
        const double *p = wrap_block(phi + j, ANGLE_THETAPHI, n, buffer);
        kernels->angle_to_vector(theta + j, p, x + j, x + size + j, x + 2 * size + j, n);
    }
    Py_END_ALLOW_THREADS;

    Py_DECREF(theta_arr);
    Py_DECREF(phi_arr);
    return (PyObject *)vec_arr;

fail:
    Py_XDECREF(theta_arr);
    Py_XDECREF(phi_arr);
    return NULL;
}

PyDoc_STRVAR(vector_to_thetaphi_doc,
             "_vector_to_thetaphi(vec)\n"
             "--\n\n"
             "Convert vectors, as an array (N, 3), to co-latitude/longitude in radians.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "theta, phi : `np.ndarray` (N,)\n"
             "    Theta is NaN for vectors with zero length.\n");

static PyObject *vector_to_thetaphi_meth(PyObject *dummy, PyObject *args) {
    PyObject *vec_obj = NULL;
    PyArrayObject *vec_arr = NULL, *theta_arr = NULL, *phi_arr = NULL;

    if (!PyArg_ParseTuple(args, "O", &vec_obj)) return NULL;
    vec_arr = (PyArrayObject *)PyArray_FROMANY(vec_obj, NPY_DOUBLE, 2, 2, NPY_ARRAY_IN_ARRAY);
    if (vec_arr == NULL) goto fail;
    if (PyArray_DIM(vec_arr, 1) != 3) {
        PyErr_SetString(PyExc_ValueError, "vec must have 3 columns.");
        goto fail;
    }
    npy_intp size = PyArray_DIM(vec_arr, 0);
    theta_arr = (PyArrayObject *)PyArray_SimpleNew(1, &size, NPY_DOUBLE);
    if (theta_arr == NULL) goto fail;
    phi_arr = (PyArrayObject *)PyArray_SimpleNew(1, &size, NPY_DOUBLE);
    if (phi_arr == NULL) goto fail;

    const double *vec = (const double *)PyArray_DATA(vec_arr);
    double *theta = (double *)PyArray_DATA(theta_arr), *phi = (double *)PyArray_DATA(phi_arr);
    const hpg_kernels *kernels = hpg_active_kernels;

    Py_BEGIN_ALLOW_THREADS;
    for (npy_intp j = 0; j < size; j += VEC_BLOCK) {
        int n = (size - j < VEC_BLOCK) ? (int)(size - j) : VEC_BLOCK;
        double x[VEC_BLOCK], y[VEC_BLOCK], z[VEC_BLOCK];
        for (int i = 0; i < n; i++) {
            x[i] = vec[3 * (j + i)];
            y[i] = vec[3 * (j + i) + 1];
            z[i] = vec[3 * (j + i) + 2];
        }
        kernels->vector_to_angle(x, y, z, theta + j, phi + j, n);
    }
    Py_END_ALLOW_THREADS;

    Py_DECREF(vec_arr);
    return Py_BuildValue("NN", theta_arr, phi_arr);

fail:
    Py_XDECREF(vec_arr);
    Py_XDECREF(theta_arr);
    return NULL;
}

PyDoc_STRVAR(get_kernels_doc,
             "_get_kernels()\n"
             "--\n\n"
             "Get the vectorized kernels that are used for the array conversions.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "active : `str`\n"
             "    Name of the kernels in use.\n"
             "available : `tuple` [`str`]\n"
             "    Names of the kernels that this cpu supports, from slowest to fastest.\n");

static PyObject *get_kernels_meth(PyObject *dummy, PyObject *args) {
    int n = 0;
    while (hpg_kernels_name(n) != NULL) n++;

    PyObject *available = PyTuple_New(n);
    if (available == NULL) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject *name = PyUnicode_FromString(hpg_kernels_name(i));
        if (name == NULL) {
            Py_DECREF(available);
            return NULL;
        }
        PyTuple_SET_ITEM(available, i, name);
    }
    return Py_BuildValue("sN", hpg_active_kernels->name, available);
}

PyDoc_STRVAR(set_kernels_doc,
             "_set_kernels(name)\n"
             "--\n\n"
             "Select the vectorized kernels to use. All of them give identical results, so\n"
             "this is only meant for testing. It must not be called while other threads are\n"
             "using hpgeom.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "name : `str` or `None`\n"
             "    Name of the kernels, or `None` for the best ones for this cpu.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    If there are no such kernels or the cpu does not support them.\n");

static PyObject *set_kernels_meth(PyObject *dummy, PyObject *args) {
    const char *name = NULL;
    if (!PyArg_ParseTuple(args, "z", &name)) return NULL;
    if (!hpg_select_kernels(name)) {
        PyErr_Format(PyExc_ValueError, "Kernels \"%s\" are not available on this cpu.", name);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyMethodDef hpgeom_methods[] = {
    {"angle_to_pixel", (PyCFunction)(void (*)(void))angle_to_pixel,
     METH_VARARGS | METH_KEYWORDS, angle_to_pixel_doc},
    {"pixel_to_angle", (PyCFunction)(void (*)(void))pixel_to_angle,
     METH_VARARGS | METH_KEYWORDS, pixel_to_angle_doc},
    {"query_circle", (PyCFunction)(void (*)(void))query_circle, METH_VARARGS | METH_KEYWORDS,
     query_circle_doc},
    {"query_polygon", (PyCFunction)(void (*)(void))query_polygon_meth,
     METH_VARARGS | METH_KEYWORDS, query_polygon_doc},
    {"query_ellipse", (PyCFunction)(void (*)(void))query_ellipse_meth,
     METH_VARARGS | METH_KEYWORDS, query_ellipse_doc},
    {"query_box", (PyCFunction)(void (*)(void))query_box_meth, METH_VARARGS | METH_KEYWORDS,
     query_box_doc},
    {"nest_to_ring", (PyCFunction)(void (*)(void))nest_to_ring, METH_VARARGS | METH_KEYWORDS,
     nest_to_ring_doc},
    {"ring_to_nest", (PyCFunction)(void (*)(void))ring_to_nest, METH_VARARGS | METH_KEYWORDS,
     ring_to_nest_doc},
    {"boundaries", (PyCFunction)(void (*)(void))boundaries_meth, METH_VARARGS | METH_KEYWORDS,
     boundaries_doc},
    {"vector_to_pixel", (PyCFunction)(void (*)(void))vector_to_pixel,
     METH_VARARGS | METH_KEYWORDS, vector_to_pixel_doc},
    {"pixel_to_vector", (PyCFunction)(void (*)(void))pixel_to_vector,
     METH_VARARGS | METH_KEYWORDS, pixel_to_vector_doc},
    {"neighbors", (PyCFunction)(void (*)(void))neighbors_meth, METH_VARARGS | METH_KEYWORDS,
     neighbors_doc},
    {"max_pixel_radius", (PyCFunction)(void (*)(void))max_pixel_radius,
     METH_VARARGS | METH_KEYWORDS, max_pixel_radius_doc},
    {"get_interpolation_weights", (PyCFunction)(void (*)(void))get_interpolation_weights,
     METH_VARARGS | METH_KEYWORDS, get_interpolation_weights_doc},
    {"pixel_ranges_to_pixels", (PyCFunction)(void (*)(void))pixel_ranges_to_pixels,
     METH_VARARGS | METH_KEYWORDS, pixel_ranges_to_pixels_doc},
    {"_thetaphi_to_vector", thetaphi_to_vector_meth, METH_VARARGS, thetaphi_to_vector_doc},
    {"_vector_to_thetaphi", vector_to_thetaphi_meth, METH_VARARGS, vector_to_thetaphi_doc},
    {"_get_kernels", get_kernels_meth, METH_NOARGS, get_kernels_doc},
    {"_set_kernels", set_kernels_meth, METH_VARARGS, set_kernels_doc},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef hpgeom_module = {PyModuleDef_HEAD_INIT, "_hpgeom", NULL, -1,
                                           hpgeom_methods};

PyMODINIT_FUNC PyInit__hpgeom(void) {
    import_array();
    healpix_geom_init();

    // This can be used to force one of the kernels, for testing.
    const char *name = getenv("HPGEOM_KERNELS");
    if (name != NULL && name[0] == '\0') name = NULL;
    if (!hpg_select_kernels(name)) {
        PyErr_Format(PyExc_ImportError,
                     "HPGEOM_KERNELS is set to \"%s\", which is not available on this cpu.",
                     name);
        return NULL;
    }

    PyObject *m = PyModule_Create(&hpgeom_module);
#ifdef Py_GIL_DISABLED
    // The only mutable global state is the choice of kernels, which is made above (and is
    // only changed for testing), and the worker threads only touch their own iterator
    // copies, so the module does not need the GIL.
    if (m != NULL && PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(m);
        return NULL;
    }
#endif
    return m;
}
