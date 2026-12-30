"""Optional NVIDIA radius components with automatic CPU fallback."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock, local
import numpy as np

_lock = Lock()
usage = local()


@lru_cache(maxsize=1)
def _kernel():
    try:
        dll = ctypes.CDLL(str(Path(__file__).with_name("naksha_groups.dll")))
        f = dll.components
        ptr, key = ctypes.c_void_p, ctypes.c_int64
        f.argtypes = [ptr, ptr, ptr, ctypes.c_int, key, key, ctypes.c_double, ptr]
        f.restype = ctypes.c_int
        return f
    except (AttributeError, OSError):
        return None


def components(points, radius, check_cancel, minimum=150000):
    n = len(points)
    if (n < minimum or n >= 2**30 or radius <= 0 or not np.isfinite(radius)
            or os.getenv('NAKSHA_PLUGIN_NO_GPU', '').lower() in ('1','yes','true','on')):
        return None
    kernel = _kernel()
    if kernel is None:
        return None
    with _lock:
        check_cancel()
        xyz = np.asarray(points, dtype=np.float64)
        if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
            return None
        # Slightly larger cells keep roundoff at cell boundaries from
        # excluding a pair. The kernel still checks the exact radius.
        bins = np.floor((xyz - xyz.min(axis=0)) / (radius * 1.000001))
        if bins.max() >= 2**30:
            return None
        cells = bins.astype(np.int64)
        del bins
        nx, ny, nz = (int(v)+3 for v in cells.max(axis=0))
        if nx*ny*nz >= 2**62:
            return None
        keys = (cells[:,0]*ny + cells[:,1])*nz + cells[:,2]
        del cells
        ids = np.argsort(keys, kind='stable').astype(np.int32)
        keys = keys[ids]
        # Avoid very long GPU kernels on pathological dense cells.
        if n > 1024 and np.any(keys[1024:] == keys[:-1024]):
            return None
        data = np.ascontiguousarray(xyz[ids])
        parents = np.empty(n, np.int32)
        check_cancel()
        if not kernel(data.ctypes.data, keys.ctypes.data, ids.ctypes.data, n,
                      ny*nz, nz, radius*radius, parents.ctypes.data):
            return None
        if np.any(parents < 0) or np.any(parents > np.arange(n, dtype=np.int32)):
            return None
        while True:
            roots = parents[parents]
            if np.array_equal(roots, parents):
                break
            parents = roots
        check_cancel()
        unique, labels = np.unique(roots, return_inverse=True)
        usage.points = getattr(usage, "points", 0) + n
        return len(unique), labels.reshape(-1)
