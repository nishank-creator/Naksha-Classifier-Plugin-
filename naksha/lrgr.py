"""Localized Roof Classification Gap Recovery (LRGR).

Runs after the building stages and the false-positive check. It returns small
patches inside roofs that were left as vegetation, and nothing else:

1. Candidates: points of eligible classes inside the morphologically closed
   plan footprint of the building points (candidate finding only).
2. Three-dimensional validation against planar neighbourhoods of the existing
   building points: the point lies on several of their tangent planes (ridges
   and valleys are covered because each neighbour brings its own plane).
3. Those supporting roof points must surround the candidate in plan, so a roof
   outline can never move outwards.
4. Connected Component Analysis: large patches are not gaps and are left alone.

Recovered points never support other points. Coordinates are not touched.
"""
import os
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import native_kernels as _native
from .tower_refine import _voxelize
from . import threads

CLOSE_M = 0.6           # closing radius of the plan footprint
SUPPORT_M = 1.5         # how far supporting roof points may be
MIN_SUPPORT = 3         # roof voxels whose plane the point must lie on
MAX_GAP_ANGLE = 175.0   # largest empty sector around the point, degrees
MAX_PATCH_M2 = 25.0     # bigger than this is not a gap
CROWN_REACH_M = 0.5     # plan radius searched for vegetation above a candidate
TILE_M = 200.0


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_LRGR', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _footprint_candidates(xy, is_building, cell, check_cancel):
    """Points whose plan cell is inside the closed footprint of building points."""
    inside = np.zeros(len(xy), bool)
    reach = int(np.ceil(CLOSE_M / cell))
    y, x = np.ogrid[-reach:reach + 1, -reach:reach + 1]
    disc = x * x + y * y <= reach * reach
    margin = 2.0 * CLOSE_M
    tile = np.floor(xy / TILE_M).astype(np.int64)
    building = np.flatnonzero(is_building)
    for key in np.unique(tile[building], axis=0):
        check_cancel()
        low, high = key * TILE_M - margin, (key + 1) * TILE_M + margin
        near = np.flatnonzero(((xy >= low) & (xy < high)).all(axis=1))
        ij = np.floor((xy[near] - low) / cell).astype(np.int64)
        shape = tuple(np.floor((high - low) / cell).astype(np.int64) + 2)
        mask = np.zeros(shape, bool)
        own = is_building[near]
        mask[ij[own, 0], ij[own, 1]] = True
        closed = ndimage.binary_closing(mask, structure=disc)
        holes = ndimage.binary_fill_holes(mask) & ~mask
        if holes.any():
            label, count = ndimage.label(holes)
            size = np.bincount(label.ravel(), minlength=count + 1)
            small = size * cell * cell <= MAX_PATCH_M2
            small[0] = False
            closed |= small[label]
        closed |= mask
        here = (tile[near] == key).all(axis=1)
        inside[near[here]] = closed[ij[here, 0], ij[here, 1]]
    return inside


def recover_gaps(xyz, before, after, **options):
    """Repeat until nothing changes, so running the tool again adds nothing.

    Outlines cannot grow by repeating: every point must still be surrounded.
    """
    result, report = _one_pass(xyz, before, after, **options)
    for _ in range(4):
        if not report['recovered']:
            break
        result, more = _one_pass(xyz, before, result, **options)
        if not more['recovered']:
            break
        report['recovered'] += more['recovered']
        report['seconds'] += more.get('seconds', 0.0)
    return result, report


def _one_pass(xyz, before, after, *, building, candidate_classes, writable=None,
                 check_cancel=lambda: None, progress=lambda p, t: None):
    """Return (classes, report). Only turns candidate points into `building`."""
    started = time.perf_counter()
    report = dict(candidates=0, recovered=0, coordinates_modified=False)
    if not _native.available():
        report['skipped'] = 'native refinement DLL unavailable: ' + _native.info()['error']
        return after, report
    xyz = np.asarray(xyz, dtype=float)
    after = np.asarray(after)
    writable = np.ones(len(before), bool) if writable is None else np.asarray(writable, bool)
    finite = np.isfinite(xyz).all(axis=1)
    roof = np.flatnonzero(finite & (after == building))
    if len(roof) < 100:
        return after, report
    codes = [int(c) for c in candidate_classes if int(c) != int(building)]
    others = np.flatnonzero(finite & writable & np.isin(after, codes))
    if not len(others):
        return after, report

    progress(10, 'Roof gaps: footprint')
    origin = xyz[roof].min(axis=0)
    # Only points in the height range of the roofs can be on one.
    low, high = xyz[roof, 2].min() - 0.5, xyz[roof, 2].max() + 0.5
    others = others[(xyz[others, 2] >= low) & (xyz[others, 2] <= high)]
    roof_local = xyz[roof] - origin
    sample = roof_local[::max(1, len(roof) // 2000)]
    d, _ = cKDTree(roof_local[::max(1, len(roof) // 2_000_000)]).query(sample, k=2, workers=threads.count())
    spacing = float(np.clip(np.median(d[:, 1]), 0.03, 1.5))
    cell = float(np.clip(4.0 * spacing, 0.2, 0.5))
    rows = np.concatenate([roof, others])
    flag = np.zeros(len(rows), bool)
    flag[:len(roof)] = True
    inside = _footprint_candidates(xyz[rows, :2] - origin[:2], flag, cell, check_cancel)
    candidate = others[inside[len(roof):]]
    report['candidates'] = int(len(candidate))
    if not len(candidate):
        report['seconds'] = time.perf_counter() - started
        return after, report

    progress(40, 'Roof gaps: validating against the roof surfaces')
    anchors, _inverse = _voxelize(roof_local, cell)
    if len(anchors) < 32:
        return after, report
    tree = cKDTree(anchors)
    normal = np.empty((len(anchors), 3))
    thick = np.empty(len(anchors))
    flatness = np.empty(len(anchors))
    for start in range(0, len(anchors), 400_000):
        check_cancel()
        query = anchors[start:start + 400_000]
        _d, idx = tree.query(query, k=16, workers=threads.count())
        found = _native.pca_batch(anchors, np.ascontiguousarray(idx, dtype=np.int32), roof=True)
        if found is None:
            raise RuntimeError('native PCA unavailable')
        values, axis = found
        stop = start + len(query)
        normal[start:stop] = axis
        thick[start:stop] = np.sqrt(np.maximum(values[:, 0], 0.0))
        flatness[start:stop] = values[:, 1] / np.maximum(values[:, 0], 1e-10)
    planar = flatness >= 4.0
    if planar.sum() < 32:
        return after, report
    # Residual tolerance from the measured roof noise (median absolute deviation).
    middle = float(np.median(thick[planar]))
    mad = float(np.median(np.abs(thick[planar] - middle)))
    tolerance = float(np.clip(middle + 3.0 * 1.4826 * mad + 0.03, 0.08, 0.15))
    use = np.flatnonzero(planar & (thick <= max(tolerance, 0.12)))
    anchors, normal = anchors[use], normal[use]
    tree = cKDTree(anchors)

    accepted = np.zeros(len(candidate), bool)
    local = xyz[candidate] - origin
    k = min(32, len(anchors))
    for start in range(0, len(candidate), 200_000):
        check_cancel()
        part = local[start:start + 200_000]
        dist, idx = tree.query(part, k=k, workers=threads.count(), distance_upper_bound=SUPPORT_M)
        dist = dist.reshape(len(part), -1)
        idx = np.minimum(idx.reshape(len(part), -1), len(anchors) - 1)
        delta = anchors[idx] - part[:, None, :]
        off = np.abs(np.einsum('nki,nki->nk', delta, normal[idx]))
        good = np.isfinite(dist) & (off <= tolerance)
        angle = np.where(good, np.arctan2(delta[:, :, 1], delta[:, :, 0]), np.inf)
        angle.sort(axis=1)                       # supporting directions first
        count = good.sum(axis=1)
        with np.errstate(invalid='ignore'):
            step = np.diff(angle, axis=1)
        step = np.where(np.arange(k - 1)[None, :] < count[:, None] - 1, step, -np.inf)
        last = angle[np.arange(len(part)), np.maximum(count - 1, 0)]
        with np.errstate(invalid='ignore'):     # rows without support
            wrap = angle[:, 0] + 2.0 * np.pi - last
        gap = np.maximum(step.max(axis=1), np.where(count > 0, wrap, np.inf))
        accepted[start:start + len(part)] = ((count >= MIN_SUPPORT)
                                             & (gap <= np.radians(MAX_GAP_ANGLE)))

    progress(80, 'Roof gaps: component check')
    chosen = np.flatnonzero(accepted)
    if len(chosen):
        check_cancel()
        # Something standing above the spot means a plant on the roof or a
        # crown touching it, not a gap: leave the whole foot of it alone.
        veg = np.flatnonzero(finite & np.isin(after, codes)
                             & (xyz[:, 2] >= low) & (xyz[:, 2] <= high + 2.0))
        plan = cKDTree(xyz[veg, :2] - origin[:2])
        height = xyz[veg, 2] - origin[2]
        clear = np.ones(len(chosen), bool)
        for start in range(0, len(chosen), 20_000):
            check_cancel()
            part = chosen[start:start + 20_000]
            _d, idx = plan.query(local[part, :2], k=min(32, len(veg)), workers=threads.count(),
                                 distance_upper_bound=CROWN_REACH_M)
            idx = idx.reshape(len(part), -1)
            near = idx < len(veg)
            rise = np.where(near, height[np.minimum(idx, len(veg) - 1)] - local[part, 2][:, None], 0.0)
            above = ((rise > tolerance + 0.05) & (rise < 1.5)).sum(axis=1)
            clear[start:start + len(part)] = above <= 0.08 * np.maximum(near.sum(axis=1), 1)
        chosen = chosen[clear]
    if len(chosen):
        check_cancel()
        voxels, of = _voxelize(local[chosen], cell)
        of = np.asarray(of).reshape(-1)
        links = cKDTree(voxels).query_pairs(1.8 * cell, output_type='ndarray')
        graph = coo_matrix((np.ones(len(links), np.int8), (links[:, 0], links[:, 1])),
                           shape=(len(voxels),) * 2)
        _n, label = connected_components(graph, directed=False)
        cells = np.unique(np.column_stack([label, np.floor(voxels[:, :2] / cell).astype(np.int64)]),
                          axis=0)
        area = np.bincount(cells[:, 0], minlength=int(label.max()) + 1) * cell * cell
        chosen = chosen[area[label[of]] <= MAX_PATCH_M2]
    result = after.copy()
    result[candidate[chosen]] = building
    report.update(recovered=int(len(chosen)), tolerance_m=tolerance, cell_m=cell,
                  seconds=time.perf_counter() - started)
    progress(100, f'Roof gaps: {len(chosen):,} points recovered')
    return result, report
