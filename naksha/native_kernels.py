"""ctypes bridge to the native C++/OpenMP/SIMD refinement kernels.

If the native DLL is unavailable the caller falls back to the existing
NumPy/SciPy implementation. No classification is skipped on fallback.
"""
import ctypes
from pathlib import Path
from threading import Lock
import numpy as np
from . import threads

_LOCK = Lock()
_DLL = None
_TRIED = False
_ERROR = ''
_STATS = dict(pca_calls=0, project_calls=0, pole_calls=0, slc_calls=0,
              ransac_calls=0, ransac_line_calls=0, catenary_calls=0)

_P = ctypes.POINTER
_D = ctypes.c_double
_I32 = ctypes.c_int32
_I64 = ctypes.c_int64


def _library_path():
    suffix = '.dll' if __import__('os').name == 'nt' else '.so'
    return Path(__file__).resolve().with_name('naksha_refine_native' + suffix)


def _bind(dll):
    if hasattr(dll, 'nk_sgf_recover'):
        grid = _P(_D)
        mask = _P(ctypes.c_uint8)
        dll.nk_sgf_recover.argtypes = [grid, _I64, _D, _D, _D, grid, grid, grid,
            _D, grid, mask, _I32, _I32, mask, _D, _D, _I32]
        dll.nk_sgf_recover.restype = None
    dll.nk_refine_version.argtypes = []
    dll.nk_refine_version.restype = ctypes.c_int
    dll.nk_pca_batch.argtypes = [_P(_D), _I64, _P(_I32), _I32, _I32, _P(_D), _P(_D)]
    dll.nk_pca_batch.restype = ctypes.c_int
    if hasattr(dll, 'nk_roof_pca'):
        dll.nk_roof_pca.argtypes = dll.nk_pca_batch.argtypes
        dll.nk_roof_pca.restype = ctypes.c_int
    dll.nk_pole_project.argtypes = [_P(_D), _I64, _P(_D), _P(_D), _P(_D), _P(_D)]
    dll.nk_pole_project.restype = ctypes.c_int
    dll.nk_project_model.argtypes = [
        _P(_D), _I64, _I32, _P(_D), _D, _D, _D,
        _P(_D), _P(_D), _P(_D), _P(_D)]
    dll.nk_project_model.restype = ctypes.c_int
    dll.nk_slc_components.argtypes = [
        _P(_D), _P(_D), _I64, _P(_I32), _P(_I32), _I64,
        _D, _D, _D, _P(_I32)]
    dll.nk_slc_components.restype = ctypes.c_int
    dll.nk_ransac_quadratic.argtypes = [
        _P(_D), _P(_D), _I64, _D, _I32, ctypes.c_uint64, _P(_D), _P(_I32)]
    dll.nk_ransac_quadratic.restype = ctypes.c_int
    try:
        dll.nk_ransac_line.argtypes = [
            _P(_D), _I64, _D, _I32, ctypes.c_uint64, _P(_D), _P(_D), _P(_I32)]
        dll.nk_ransac_line.restype = ctypes.c_int
    except AttributeError:
        pass
    if hasattr(dll, 'nk_extract_segments'):
        dll.nk_extract_segments.argtypes = [
            _P(_D), _P(_D), _P(ctypes.c_uint8), _I64, _P(_I32), _I32,
            _D, _D, _D, _D, _I32, _D, _I32, _P(_D), _P(_I32)]
        dll.nk_extract_segments.restype = ctypes.c_int
        dll.nk_point_segments.argtypes = [
            _P(_D), _I64, _P(_D), _I32, _P(_I32), _P(_D), _P(_D)]
        dll.nk_point_segments.restype = ctypes.c_int
    if hasattr(dll, 'nk_local_tin'):
        pl = _P(_I64)
        dll.nk_local_tin.argtypes = [
            _I64, _P(_D), pl, pl, _I32, _P(_D), _I64, pl, _I32, _P(_D), pl, _I64,
            _P(_D), _P(_D), _D, _D, _P(_D)]
        dll.nk_local_tin.restype = ctypes.c_int
    if hasattr(dll, 'nk_standing_clear'):
        dll.nk_standing_clear.argtypes = [
            _P(_I64), _P(_I64), _I64, _P(_I64), _I64, _I32, _P(_I32)]
        dll.nk_standing_clear.restype = ctypes.c_int
    if hasattr(dll, 'nk_merge_pairs'):
        pl = _P(_I64)
        dll.nk_strip_order.argtypes = [pl, _P(_D), _I64, pl]
        dll.nk_cells_near.argtypes = [pl, _I64, pl, _I64, pl, _I32, _P(ctypes.c_uint8)]
        dll.nk_merge_pairs.argtypes = [pl, _I64, pl, pl, _I64]
        for name in ('nk_strip_order', 'nk_cells_near', 'nk_merge_pairs'):
            getattr(dll, name).restype = ctypes.c_int
    if hasattr(dll, 'nk_set_threads'):
        dll.nk_set_threads.argtypes = [ctypes.c_int]
        dll.nk_set_threads.restype = None
        dll.nk_set_threads(threads.count())
    dll.nk_catenary_fit.argtypes = [
        _P(_D), _P(_D), _I64, _D, _D, _D, _D,
        _D, _D, _D, _D, _D, _D, _P(_D), _P(_D)]
    dll.nk_catenary_fit.restype = ctypes.c_int


def _get():
    global _DLL, _TRIED, _ERROR
    if _DLL is not None:
        if hasattr(_DLL, "nk_set_threads"):
            _DLL.nk_set_threads(threads.count())
        return _DLL
    with _LOCK:
        if _TRIED:
            return _DLL
        _TRIED = True
        try:
            path = _library_path()
            if not path.is_file():
                _ERROR = 'native refinement DLL not found: ' + str(path)
                return None
            dll = ctypes.CDLL(str(path))
            _bind(dll)
            if int(dll.nk_refine_version()) != 1:
                _ERROR = 'native refinement DLL version mismatch'
                return None
            _DLL = dll
        except Exception as exc:
            _ERROR = f'{type(exc).__name__}: {exc}'
            _DLL = None
        return _DLL


def available():
    return _get() is not None


def info():
    return dict(available=available(), error=_ERROR, library=str(_library_path()),
                stats=dict(_STATS), engine='native C++/OpenMP/SIMD + NumPy/SciPy')


def _dptr(array):
    return array.ctypes.data_as(_P(_D))


def _iptr(array):
    return array.ctypes.data_as(_P(_I32))


def standing_clear(table, count, home, levels):
    """Clear-slice count per seed, or None without the native library."""
    dll = _get()
    if dll is None or not hasattr(dll, 'nk_standing_clear'):
        return None
    i = lambda a: np.ascontiguousarray(a, dtype=np.int64)
    table, count, home = i(table), i(count), i(home)
    out = np.zeros(len(home), np.int32)
    pl = lambda a: a.ctypes.data_as(_P(_I64))
    status = dll.nk_standing_clear(pl(table), pl(count), len(table), pl(home), len(home),
                                   int(levels), _iptr(out))
    if status != 0:
        raise RuntimeError(f'native column screen failed with status {status}')
    return out


def _helpers():
    dll = _get()
    return dll if dll is not None and hasattr(dll, 'nk_merge_pairs') else None


def _i64(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _lp(a):
    return a.ctypes.data_as(_P(_I64))


def strip_order(strip, y):
    """np.lexsort((y, strip)) on several cores, or None."""
    dll = _helpers()
    if dll is None:
        return None
    strip, y = _i64(strip), np.ascontiguousarray(y, dtype=np.float64)
    out = np.empty(len(strip), np.int64)
    if dll.nk_strip_order(_lp(strip), _dptr(y), len(strip), _lp(out)) != 0:
        raise RuntimeError('native strip sort failed')
    return out


def cells_near(sorted_keys, query, offsets):
    """Any sorted key within query + offset +- 1, or None."""
    dll = _helpers()
    if dll is None:
        return None
    keys, query, offsets = _i64(sorted_keys), _i64(query), _i64(offsets)
    out = np.zeros(len(query), np.uint8)
    if dll.nk_cells_near(_lp(keys), len(keys), _lp(query), len(query), _lp(offsets),
                         len(offsets), out.ctypes.data_as(_P(ctypes.c_uint8))) != 0:
        raise RuntimeError('native cell search failed')
    return out.astype(bool)


def merge_pairs(labels, a, b):
    """Union the pairs into smallest-member labels in place; False without DLL."""
    dll = _helpers()
    if dll is None or len(labels) >= 2**31 - 1:
        return False
    a, b = _i64(a), _i64(b)
    assert labels.dtype == np.int64 and labels.flags.c_contiguous
    if dll.nk_merge_pairs(_lp(labels), len(labels), _lp(a), _lp(b), len(a)) != 0:
        raise RuntimeError('native pair merge failed')
    return True


def has_local_tin():
    dll = _get()
    return dll is not None and hasattr(dll, 'nk_local_tin')


def local_tin(q_xyz, self_index, ref_nb, ref_xyz, ctx_nb, ctx_xyz, ctx_index,
              z_ref, threshold, band_scale, max_edge):
    """TIN height under each query from its neighbour indices; NaN if none."""
    d = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    i = lambda a: np.ascontiguousarray(a, dtype=np.int64)
    q, rn, ref = d(q_xyz), i(ref_nb), d(ref_xyz)
    cn, ctx, ci, gi = i(ctx_nb), d(ctx_xyz), i(ctx_index), i(self_index)
    zr, th = d(z_ref), d(threshold)
    out = np.full(len(q), np.nan)
    pl = lambda a: a.ctypes.data_as(_P(_I64))
    status = _get().nk_local_tin(
        len(q), _dptr(q), pl(gi), pl(rn), rn.shape[1], _dptr(ref), len(ref),
        pl(cn), cn.shape[1], _dptr(ctx), pl(ci), len(ctx), _dptr(zr), _dptr(th),
        float(band_scale), float(max_edge), _dptr(out))
    if status != 0:
        raise RuntimeError(f'native local TIN failed with status {status}')
    return out


def pca_batch(xyz, idx, *, roof=False):
    dll = _get()
    if dll is None:
        return None
    try:
        points = np.ascontiguousarray(xyz, dtype=np.float64)
        indices = np.ascontiguousarray(idx, dtype=np.int32)
        if indices.ndim != 2 or indices.shape[1] < 3:
            return None
        nq, k = indices.shape
        eig = np.empty((nq, 3), dtype=np.float64)
        direction = np.empty((nq, 3), dtype=np.float64)
        kernel = dll.nk_roof_pca if roof else dll.nk_pca_batch
        rc = kernel(_dptr(points), _I64(len(points)),
                              _iptr(indices), _I32(nq), _I32(k),
                              _dptr(eig), _dptr(direction))
        if rc != 0:
            return None
        _STATS['pca_calls'] += 1
        return eig, direction
    except Exception:
        return None


def pole_project(points, origin, direction):
    dll = _get()
    if dll is None:
        return None
    try:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        org = np.ascontiguousarray(origin, dtype=np.float64).reshape(3)
        dr = np.ascontiguousarray(direction, dtype=np.float64).reshape(3)
        t = np.empty(len(pts), dtype=np.float64)
        radial = np.empty(len(pts), dtype=np.float64)
        rc = dll.nk_pole_project(_dptr(pts), _I64(len(pts)), _dptr(org), _dptr(dr),
                                 _dptr(t), _dptr(radial))
        if rc != 0:
            return None
        _STATS['pole_calls'] += 1
        return t, radial
    except Exception:
        return None


def project_model(model, points, extension=0.0):
    dll = _get()
    if dll is None:
        return None
    try:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        n = len(pts)
        kind = model['type']
        if kind == 'line':
            mtype = 0
            params = np.array(list(model['origin']) + list(model['dir']),
                              dtype=np.float64)
        elif kind == 'quadratic':
            mtype = 1
            params = np.array([model['ox'], model['oy'], model['dx'], model['dy'],
                               model['A'], model['B'], model['C']], dtype=np.float64)
        elif kind == 'catenary':
            mtype = 2
            params = np.array([model['ox'], model['oy'], model['dx'], model['dy'],
                               model['a'], model['b'], model['d'], model['c']],
                              dtype=np.float64)
        else:
            return None
        s = np.empty(n, dtype=np.float64)
        dist = np.empty(n, dtype=np.float64)
        tangent = np.empty((n, 3), dtype=np.float64)
        curvature = np.empty(n, dtype=np.float64)
        rc = dll.nk_project_model(
            _dptr(pts), _I64(n), _I32(mtype), _dptr(params),
            _D(float(model['smin'])), _D(float(model['smax'])),
            _D(float(max(extension, 0.0))),
            _dptr(s), _dptr(dist), _dptr(tangent), _dptr(curvature))
        if rc != 0:
            return None
        _STATS['project_calls'] += 1
        return dict(s=s, dist=dist, tangent=tangent, curvature=curvature)
    except Exception:
        return None


def slc_components(points, directions, pairs, cos_dir, cos_along, noise):
    dll = _get()
    if dll is None:
        return None
    try:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        dirs = np.ascontiguousarray(directions, dtype=np.float64)
        p = np.ascontiguousarray(np.asarray(pairs, dtype=np.int32).reshape(-1, 2))
        pa = np.ascontiguousarray(p[:, 0])
        pb = np.ascontiguousarray(p[:, 1])
        labels = np.empty(len(pts), dtype=np.int32)
        rc = dll.nk_slc_components(_dptr(pts), _dptr(dirs), _I64(len(pts)),
                                   _iptr(pa), _iptr(pb), _I64(len(p)),
                                   _D(float(cos_dir)), _D(float(cos_along)),
                                   _D(float(noise)), _iptr(labels))
        if rc < 0:
            return None
        _STATS['slc_calls'] += 1
        return labels, int(rc)
    except Exception:
        return None


def ransac_line(points, tolerance, iterations, seed):
    dll = _get()
    if dll is None or not hasattr(dll, 'nk_ransac_line'):
        return None
    try:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        origin = np.empty(3, dtype=np.float64)
        direction = np.empty(3, dtype=np.float64)
        count = _I32(0)
        rc = dll.nk_ransac_line(_dptr(pts), _I64(len(pts)), _D(float(tolerance)),
                                _I32(int(iterations)),
                                ctypes.c_uint64(int(seed) & 0xffffffffffffffff),
                                _dptr(origin), _dptr(direction), ctypes.byref(count))
        if rc != 0:
            return None
        _STATS['ransac_line_calls'] += 1
        return origin, direction, int(count.value)
    except Exception:
        return None


def ransac_quadratic(s, z, tolerance, iterations, seed):
    dll = _get()
    if dll is None:
        return None
    try:
        ss = np.ascontiguousarray(s, dtype=np.float64)
        zz = np.ascontiguousarray(z, dtype=np.float64)
        coef = np.empty(3, dtype=np.float64)
        count = _I32(0)
        rc = dll.nk_ransac_quadratic(_dptr(ss), _dptr(zz), _I64(len(ss)),
                                     _D(float(tolerance)), _I32(int(iterations)),
                                     ctypes.c_uint64(int(seed) & 0xffffffffffffffff),
                                     _dptr(coef), ctypes.byref(count))
        if rc != 0:
            return None
        _STATS['ransac_calls'] += 1
        return coef, int(count.value)
    except Exception:
        return None


def catenary_fit(s, z, a0, b0, d0, f_scale, b_lo, b_hi, d_lo, d_hi):
    dll = _get()
    if dll is None:
        return None
    try:
        ss = np.ascontiguousarray(s, dtype=np.float64)
        zz = np.ascontiguousarray(z, dtype=np.float64)
        params = np.empty(3, dtype=np.float64)
        rms = _D(0.0)
        rc = dll.nk_catenary_fit(
            _dptr(ss), _dptr(zz), _I64(len(ss)),
            _D(float(a0)), _D(float(b0)), _D(float(d0)), _D(float(f_scale)),
            _D(0.2), _D(1.0e5), _D(float(b_lo)), _D(float(b_hi)),
            _D(float(d_lo)), _D(float(d_hi)), _dptr(params), ctypes.byref(rms))
        if rc != 0:
            return None
        _STATS['catenary_calls'] += 1
        return float(params[0]), float(params[1]), float(params[2]), float(rms.value)
    except Exception:
        return None


def extract_segments(points, directions, use, seeds, tolerance, cos_align, max_gap,
                     min_length, min_inliers, min_purity, max_segments):
    """Return (rows[n,10], labels) or None when the native kernel is missing."""
    dll = _get()
    if dll is None or not hasattr(dll, 'nk_extract_segments'):
        return None
    try:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        dirs = np.ascontiguousarray(directions, dtype=np.float64)
        flags = np.ascontiguousarray(use, dtype=np.uint8)
        hyp = np.ascontiguousarray(seeds, dtype=np.int32)
        rows = np.empty((int(max_segments), 10), dtype=np.float64)
        labels = np.empty(len(pts), dtype=np.int32)
        count = dll.nk_extract_segments(
            _dptr(pts), _dptr(dirs), flags.ctypes.data_as(_P(ctypes.c_uint8)),
            _I64(len(pts)), _iptr(hyp), _I32(len(hyp)), _D(float(tolerance)),
            _D(float(cos_align)), _D(float(max_gap)), _D(float(min_length)),
            _I32(int(min_inliers)), _D(float(min_purity)), _I32(int(max_segments)),
            _dptr(rows), _iptr(labels))
        if count < 0:
            return None
        return rows[:count].copy(), labels
    except Exception:
        return None


def point_segments(points, segments):
    """Nearest segment index, distance and second distance per point."""
    dll = _get()
    if dll is None or not hasattr(dll, 'nk_point_segments'):
        return None
    try:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        seg = np.ascontiguousarray(segments, dtype=np.float64).reshape(-1, 6)
        index = np.empty(len(pts), dtype=np.int32)
        dist = np.empty(len(pts), dtype=np.float64)
        second = np.empty(len(pts), dtype=np.float64)
        rc = dll.nk_point_segments(_dptr(pts), _I64(len(pts)), _dptr(seg), _I32(len(seg)),
                                   _iptr(index), _dptr(dist), _dptr(second))
        if rc != 0:
            return None
        return index, dist, second
    except Exception:
        return None


def sgf_recover(xyz, x0, y0, inv, surf, resid, tol, bound, support, island, h, w,
                ground, high, low):
    dll = _get()
    if dll is None or not hasattr(dll, 'nk_sgf_recover'):
        return False
    if (xyz.shape != (len(ground), 3) or ground.shape != (len(xyz),)
            or any(a.shape != (h, w) for a in (surf, resid, tol, support, island))
            or not ground.flags.writeable or min(h, w) < 1):
        return False
    if any(a.dtype != np.float64 or not a.flags.c_contiguous
           for a in (xyz, surf, resid, tol, support)):
        return False
    if any(a.dtype != bool or not a.flags.c_contiguous for a in (island, ground)):
        return False
    def grid(a):
        return a.ctypes.data_as(_P(_D))
    def mask(a):
        return a.ctypes.data_as(_P(ctypes.c_uint8))
    dll.nk_sgf_recover(grid(xyz), len(xyz), x0, y0, inv, grid(surf), grid(resid),
                       grid(tol), bound, grid(support), mask(island), h, w, mask(ground),
                       high, low, threads.count())
    return True
