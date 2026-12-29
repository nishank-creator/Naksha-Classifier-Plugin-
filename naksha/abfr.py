"""Adaptive Building False-Positive Rejection (ABFR).

Runs after the building pass, its refinement and roof completion, none of which
it replaces. It only ever takes back points that this run classified as
building.

A point lying on a validated smooth surface (a connected patch of thin, flat
voxels, at least MIN_PATCH_M2) is protected. Every other building point is
rejected only with independent vegetation evidence:

* it belongs to a cluster of unsupported points in which many returns come from
  multi-return pulses (light passed through: foliage, not roof), and its wider
  neighbourhood is not a line or sheet; or
* it rises well above the nearest validated surface and its wider
  neighbourhood is volumetric.

Low planarity alone never rejects anything, so ridges, eaves, parapets and
chimneys stay. A graph-cut variant was measured and not kept: on the test areas
it removed about as much roof as vegetation beyond what these rules find.
"""
import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import native_kernels as _native
from .ascr import _Cells
from .building_complete import MIN_CANDIDATE_HAG_M, _cells, _normals, _surface_patches
from .tower_refine import _height_above_ground, _voxelize
from . import threads

MIN_PATCH_M2 = 8.0
SUPPORT_REACH_M = 1.2
MULTI_SHARE = 0.15
MULTI_SCATTER = 0.03
RISE_M = 1.5
RISE_SCATTER = 0.08


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_ABFR', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _scatter(voxels, tree, query, k, check_cancel):
    """lambda3 / lambda1 of the k nearest voxels around each query point."""
    k = min(k, len(voxels))
    result = np.empty(len(query))
    for start in range(0, len(query), 100_000):
        check_cancel()
        part = query[start:start + 100_000]
        _d, idx = tree.query(part, k=k, workers=threads.count())
        near = voxels[idx.reshape(len(part), -1)]
        near = near - near.mean(axis=1, keepdims=True)
        values = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', near, near) / k)
        result[start:start + len(part)] = values[:, 0] / np.maximum(values[:, 2], 1e-9)
    return result


def reject_false_positives(xyz, before, after, *, building, ground_class,
                           vegetation_bands=(), writable=None,
                           number_of_returns=None, check_cancel=lambda: None,
                           progress=lambda p, t: None):
    """Return (classes, report).

    `vegetation_bands` is a sequence of (class_code, min_hag, max_hag). A
    rejected point gets the band holding its height; without bands it returns
    to the class it had before this run.
    """
    started = time.perf_counter()
    report = dict(evaluated=0, protected=0, rejected=0, to_vegetation=0,
                  restored=0, coordinates_modified=False)
    if not _native.available():
        report['skipped'] = 'native refinement DLL unavailable: ' + _native.info()['error']
        return after, report
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    after = np.asarray(after)
    writable = np.ones(len(before), bool) if writable is None else np.asarray(writable, bool)
    finite = np.isfinite(xyz).all(axis=1)
    added = finite & writable & (after == building) & (before != building)
    if not added.any():
        return after, report

    progress(5, 'Building check: surfaces around the new building points')
    rows = np.flatnonzero(finite & (after != ground_class) & (before != ground_class))
    ground_rows = np.flatnonzero(finite & ((after == ground_class) | (before == ground_class)))
    hag = _height_above_ground(xyz, rows, ground_rows, cell=2.0)
    high = hag >= MIN_CANDIDATE_HAG_M
    rows, hag = rows[high], hag[high]
    candidate = np.flatnonzero(added[rows])          # positions within `rows`
    if not len(candidate):
        return after, report
    local = xyz[rows] - xyz[rows].min(axis=0)
    cells = _Cells(local, np.zeros(3), 4.0)
    # Context from every building point, so a later run sees the same surfaces.
    near = np.sort(cells.near(local[after[rows] == building]))
    check_cancel()

    sample = local[near[::max(1, len(near) // 2000)]]
    d, _ = cKDTree(local[near[::max(1, len(near) // 2_000_000)]]).query(sample, k=2, workers=threads.count())
    spacing = float(np.clip(np.median(d[:, 1]), 0.03, 1.5))
    voxel = float(np.clip(3.0 * spacing, 0.3, 0.6))
    voxels, _inverse = _voxelize(local[near], voxel)
    tree = cKDTree(voxels)
    normal, thick, flat = _normals(voxels, tree, 14)
    normal2, thick2, flat2 = _normals(voxels, tree, 36)
    wider = flat2 > flat
    normal[wider], thick[wider], flat[wider] = normal2[wider], thick2[wider], flat2[wider]
    noise = float(np.median(thick[flat >= 8.0])) if np.any(flat >= 8.0) else 0.05
    tolerance = float(np.clip(3.0 * noise + 0.03, 0.12, 0.20))
    check_cancel()

    progress(40, 'Building check: validated surfaces')
    sheet = np.flatnonzero((thick <= tolerance) & (flat >= 4.0) & (normal[:, 2] >= 0.3))
    if len(sheet) < 10:
        return after, report
    label = _surface_patches(voxels[sheet], normal[sheet], cKDTree(voxels[sheet]), voxel,
                             1.3 * tolerance)
    pairs = np.unique(np.column_stack([label, _cells(voxels[sheet, :2], np.zeros(2), 0.5)]), axis=0)
    area = np.bincount(pairs[:, 0], minlength=int(label.max()) + 1) * 0.25
    surface = sheet[area[label] >= MIN_PATCH_M2]
    if not len(surface):
        return after, report                         # nothing to judge against
    surface_tree = cKDTree(voxels[surface])

    points = local[candidate]
    supported = np.zeros(len(points), bool)
    for start in range(0, len(points), 500_000):
        check_cancel()
        part = points[start:start + 500_000]
        dist, idx = surface_tree.query(part, k=min(8, len(surface)), workers=threads.count(),
                                       distance_upper_bound=SUPPORT_REACH_M)
        dist = dist.reshape(len(part), -1)
        idx = np.minimum(idx.reshape(len(part), -1), len(surface) - 1)
        off = np.abs(np.einsum('ijk,ijk->ij', part[:, None, :] - voxels[surface][idx],
                               normal[surface][idx]))
        supported[start:start + len(part)] = (np.isfinite(dist) & (off <= tolerance)).any(axis=1)
    loose = np.flatnonzero(~supported)
    report.update(evaluated=int(len(points)), protected=int(supported.sum()),
                  tolerance_m=tolerance, voxel_m=voxel)
    if not len(loose):
        report['seconds'] = time.perf_counter() - started
        return after, report

    progress(70, 'Building check: vegetation evidence')
    query = points[loose]
    scatter = _scatter(voxels, tree, query, 48, check_cancel)
    at = surface_tree.query(query, k=1, workers=threads.count())[1]
    reject = (query[:, 2] - voxels[surface][at, 2] > RISE_M) & (scatter > RISE_SCATTER)
    if number_of_returns is not None and len(number_of_returns) == len(before):
        multi = np.asarray(number_of_returns)[rows[candidate[loose]]] > 1
        cluster_voxels, cluster_of = _voxelize(query, 0.5)
        cluster_of = np.asarray(cluster_of).reshape(-1)
        links = cKDTree(cluster_voxels).query_pairs(0.9, output_type='ndarray')
        graph = coo_matrix((np.ones(len(links), np.int8), (links[:, 0], links[:, 1])),
                           shape=(len(cluster_voxels),) * 2)
        _n, cluster = connected_components(graph, directed=False)
        cluster = cluster[cluster_of]
        share = np.bincount(cluster, weights=multi) / np.maximum(np.bincount(cluster), 1)
        reject |= (share[cluster] > MULTI_SHARE) & (scatter > MULTI_SCATTER)
    check_cancel()

    chosen = candidate[loose[reject]]
    index = rows[chosen]
    result = after.copy()
    result[index] = before[index]
    height = hag[chosen]
    banded = np.zeros(len(index), bool)
    for code, low, top in vegetation_bands:
        take = (height >= low) & (height < top) & ~banded
        result[index[take]] = code
        banded |= take
    report.update(rejected=int(len(index)), to_vegetation=int(banded.sum()),
                  restored=int(len(index) - banded.sum()),
                  seconds=time.perf_counter() - started)
    progress(100, f'Building check: {len(index):,} false building points removed')
    return result, report
