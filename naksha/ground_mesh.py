"""Per-region incremental mesh. Fail closed to the original SciPy pipeline."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

class Ambiguous(Exception):
    """A reliable mesh or unique containing triangle could not be certified."""

@lru_cache(maxsize=1)
def library():
    try:
        dll = ct.CDLL(str(Path(__file__).with_name('ground_mesh.dll')))
        ptr, i = ct.c_void_p, ct.c_int32
        dll.tin_start.argtypes = [ptr, i, ptr, i, i]
        dll.tin_start.restype = ptr
        dll.tin_step.argtypes = [ptr, ptr, i, ptr, ptr, i]
        dll.tin_step.restype = i
        dll.tin_faces.argtypes = [ptr, ct.POINTER(i)]
        dll.tin_faces.restype = ct.POINTER(i)
        dll.tin_end.argtypes = [ptr]
        dll.tin_end.restype = None
        return dll
    except (OSError, AttributeError):
        return None

class Mesh:
    def __init__(self, xyz, seeds, workers):
        self.lib = library()
        if self.lib is None or len(xyz)>250_000_000:
            raise Ambiguous
        self.xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        ids = np.ascontiguousarray(seeds, dtype=np.int32)
        if self.xyz.shape != (len(xyz),3) or ids.ndim != 1:
            raise Ambiguous
        self.handle = self.lib.tin_start(self.xyz.ctypes.data, len(xyz), ids.ctypes.data,
                                         len(ids), workers)
        if not self.handle:
            raise Ambiguous

    def step(self, added, active, complete=False):
        ids = np.ascontiguousarray(added, dtype=np.int32)
        active = np.ascontiguousarray(active, dtype=np.uint8)
        if active.shape != (len(self.xyz),) or ids.ndim != 1 or not self.handle:
            raise Ambiguous
        result = np.full(len(active), -1, dtype=np.int32)
        if not self.lib.tin_step(self.handle, ids.ctypes.data, len(ids), active.ctypes.data,
                                 result.ctypes.data, int(complete)):
            raise Ambiguous
        n = ct.c_int32()
        data = self.lib.tin_faces(self.handle, ct.byref(n))
        # Borrowed only until the next step. Never persist across reallocations.
        self.simplices = np.ctypeslib.as_array(data, shape=(n.value,3))
        return result

    def close(self):
        self.simplices = None
        if self.handle:
            self.lib.tin_end(self.handle)
            self.handle = None

def densify(xyz, candidates, seeds, params, check, progress, workers, evaluate):
    """Only insert round winners after all point tests see the same mesh."""
    # Qhull may suppress vertices when lifting large projected coordinates.
    # Never translate those coordinates into a different triangulation.
    if np.max(np.abs(xyz[seeds[0], :2])) > 10000:
        raise Ambiguous
    mesh = Mesh(xyz, seeds, workers)
    try:
        active = np.zeros(len(xyz), dtype=bool)
        active[candidates] = True
        active[seeds] = False
        added = np.empty(0, dtype=np.intp)
        rounds = completed = 0
        left = int(active.sum())
        for i in range(100):
            if check():
                raise InterruptedError('Ground classification cancelled')
            if not left:
                break
            locations = mesh.step(added, active)
            added = evaluate(xyz, None, mesh, None, params, one_best=True, located=locations)
            rounds += 1
            if not len(added):
                break
            active[added] = False
            left -= len(added)
            if progress and i % 2 == 0:
                progress(min(90,10+i*2), f'Ground densification round {i+1}: {len(candidates)-left:,} ground points')
        if params.complete_ground_from_final_tin and left:
            if check():
                raise InterruptedError('Ground classification cancelled')
            locations = mesh.step(added, active, complete=True)
            final = evaluate(xyz, None, mesh, None, params, one_best=False,
                             apply_reduction=False, located=locations)
            active[final] = False
            completed = len(final)
        return candidates[~active[candidates]], dict(seed_count=len(seeds), rounds=rounds,
            completed=completed, persistent_mesh=True)
    finally:
        mesh.close()
