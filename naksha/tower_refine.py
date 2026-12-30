"""Automatic lattice transmission tower detection and structural refinement.

Runs after the passes and the pole/powerline refinement, which
it does not modify. Geometry and statistics only: sparse voxel grids,
multi-scale PCA, vertical slices, PCA-guided RANSAC + Total Least Squares 3-D
line members, a member connectivity graph, structural symmetry, an adaptive
tapered envelope and directional region growing along validated members.

Only class codes change. A point is written only when it lies on a validated
member; being inside the tower envelope is never enough. Uncertain points keep
their class. All thresholds come from the local point spacing and residuals.
"""
import os
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import native_kernels as _native
from . import threads

WINDOW_RADIUS_M = 22.0   # largest half footprint (base or crossarm) searched
MIN_TOP_HAG_M = 12.0     # lattice transmission towers are taller than this
MIN_HEIGHT_M = 9.0       # observed structure height
ABOVE_GROUND_M = 0.6     # lower returns cannot be told apart from undergrowth


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_TOWER', '1').strip().lower() not in ('0', 'false', 'no', 'off')


# ---------------------------------------------------------------------------
# Ground height and candidate search
# ---------------------------------------------------------------------------
def _height_above_ground(xyz, rows, ground_rows, cell=4.0):
    """Height of `rows` above a coarse ground grid (lowest Ground per cell)."""
    source = ground_rows if len(ground_rows) >= 50 else rows
    lo = xyz[rows, :2].min(axis=0)
    hi = xyz[rows, :2].max(axis=0)
    shape = (np.floor((hi - lo) / cell).astype(np.int64) + 1)
    grid = np.full(int(shape[0] * shape[1]), np.inf)
    for start in range(0, len(source), 4_000_000):
        part = source[start:start + 4_000_000]
        ij = np.floor((xyz[part, :2] - lo) / cell).astype(np.int64)
        inside = np.all((ij >= 0) & (ij < shape), axis=1)
        np.minimum.at(grid, ij[inside, 0] * shape[1] + ij[inside, 1], xyz[part[inside], 2])
    grid = grid.reshape(int(shape[0]), int(shape[1]))
    empty = ~np.isfinite(grid)
    if empty.all():
        return np.zeros(len(rows))
    if empty.any():
        near = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
        grid = grid[near[0], near[1]]
    if len(ground_rows) < 50:
        # Without Ground labels, the local minimum of a wider window is the terrain.
        grid = ndimage.minimum_filter(grid, size=7)
    hag = np.empty(len(rows))
    for start in range(0, len(rows), 4_000_000):
        part = rows[start:start + 4_000_000]
        ij = np.floor((xyz[part, :2] - lo) / cell).astype(np.int64)
        hag[start:start + 4_000_000] = xyz[part, 2] - grid[ij[:, 0], ij[:, 1]]
    return hag


def _candidate_peaks(xy, hag, cell=3.0, height_bin=3.0):
    """Local height maxima whose 3x3 column neighbourhood is vertically continuous."""
    lo = xy.min(axis=0)
    ij = np.floor((xy - lo) / cell).astype(np.int64)
    shape = ij.max(axis=0) + 1
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    top = np.zeros(int(shape[0] * shape[1]), np.float32)
    np.maximum.at(top, flat, hag.astype(np.float32))
    bits = np.zeros(len(top), np.int64)
    level = np.clip(np.floor(hag / height_bin).astype(np.int64), 0, 62)
    np.bitwise_or.at(bits, flat, np.left_shift(np.int64(1), level))
    top = top.reshape(tuple(shape))
    bits = bits.reshape(tuple(shape))
    merged = bits.copy()
    pad = np.pad(bits, 1)
    for di in range(3):
        for dj in range(3):
            merged |= pad[di:di + shape[0], dj:dj + shape[1]]
    peak = (top >= MIN_TOP_HAG_M) & (top >= ndimage.maximum_filter(top, size=5))
    # A wide crossarm tip may sit slightly higher than the central lattice
    # but lack vertical support. Retain supported near-peaks as backups.
    near = (top >= 18.) & ~peak & (top >= ndimage.maximum_filter(top, size=5) - .20)
    backup = []
    out = []
    for i, j in zip(*np.nonzero(peak | near)):
        levels = min(int(top[i, j] // height_bin) + 1, 62)
        filled = bin(int(merged[i, j]) & ((1 << levels) - 1)).count('1')
        if filled >= (0.55 if peak[i, j] else 0.80) * levels:
            target = out if peak[i, j] else backup
            target.append((float(top[i, j]), float(lo[0] + (i + 0.5) * cell),
                        float(lo[1] + (j + 0.5) * cell)))
    if backup:
        # Suppress duplicate near-peaks before doing any expensive PCA.
        occupied = np.zeros_like(peak)
        for _, x, y in out:
            occupied[int((x-lo[0])/cell), int((y-lo[1])/cell)] = True
        for item in sorted(backup, reverse=True):
            _, x, y = item
            i, j = int((x-lo[0])/cell), int((y-lo[1])/cell)
            if not occupied[max(0,i-2):i+3, max(0,j-2):j+3].any():
                out.append(item)
                occupied[i,j] = True
    out.sort(key=lambda v: (-v[0], v[1], v[2]))
    return out


class _ColumnIndex:
    """One sort of the candidate rows by XY cell; windows are cell slices."""

    def __init__(self, xy, cell=8.0):
        self.cell = cell
        self.lo = xy.min(axis=0)
        ij = np.floor((xy - self.lo) / cell).astype(np.int64)
        self.shape = ij.max(axis=0) + 1
        key = ij[:, 0] * self.shape[1] + ij[:, 1]
        self.order = np.argsort(key, kind='stable')
        self.keys = key[self.order]
        self.xy = xy

    def query(self, x, y, radius):
        a = np.floor((np.array([x, y]) - radius - self.lo) / self.cell).astype(np.int64)
        b = np.floor((np.array([x, y]) + radius - self.lo) / self.cell).astype(np.int64)
        a = np.maximum(a, 0)
        b = np.minimum(b, self.shape - 1)
        parts = []
        for i in range(int(a[0]), int(b[0]) + 1):
            first = np.searchsorted(self.keys, i * self.shape[1] + a[1], 'left')
            last = np.searchsorted(self.keys, i * self.shape[1] + b[1], 'right')
            parts.append(self.order[first:last])
        if not parts:
            return np.empty(0, np.int64)
        local = np.concatenate(parts)
        d = self.xy[local] - (x, y)
        return local[np.einsum('ij,ij->i', d, d) <= radius * radius]


# ---------------------------------------------------------------------------
# Local features
# ---------------------------------------------------------------------------
def _voxelize(points, voxel):
    """Sparse voxel centroids and the voxel number of every input point."""
    ijk = np.floor(points / voxel).astype(np.int64)
    ijk -= ijk.min(axis=0)
    span = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    _uniq, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    centres = np.column_stack([np.bincount(inverse, weights=points[:, c]) for c in range(3)])
    return centres / counts[:, None], inverse


def _pca(points, tree, query, k):
    """Linearity, scattering and principal direction from k neighbours."""
    k = min(k, len(points))
    _d, idx = tree.query(query, k=k, workers=min(threads.count(), max(1, len(query) // 2048)))
    idx = np.ascontiguousarray(np.asarray(idx).reshape(len(query), -1), dtype=np.int32)
    native = _native.pca_batch(points, idx)
    if native is None:
        near = points[idx]
        near = near - near.mean(axis=1, keepdims=True)
        values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', near, near) / k)
        axis = vectors[:, :, 2]
    else:
        values, axis = native
    big = np.maximum(values[:, 2], 1e-12)
    return ((values[:, 2] - values[:, 1]) / big,
            np.clip(values[:, 0] / big, 0.0, 1.0), axis)


def _multiscale(voxels, sparse=False):
    """Keep, per voxel, the scale at which it looks most like a straight member."""
    tree = cKDTree(voxels)
    lin, scatter, axis = _pca(voxels, tree, voxels, 3 if sparse else 8)
    lin2, scatter2, axis2 = _pca(voxels, tree, voxels, 5 if sparse else 18)
    better = lin2 > lin
    lin = np.where(better, lin2, lin)
    scatter = np.where(better, scatter2, scatter)
    axis = np.where(better[:, None], axis2, axis)
    return tree, lin, scatter, axis


def _spacing(points, tree=None):
    sample = points[::max(1, len(points) // 4000)]
    if tree is None:
        tree = cKDTree(points)
    d, _ = tree.query(sample, k=2, workers=1)
    return float(np.median(d[:, 1]))


# ---------------------------------------------------------------------------
# Member graph
# ---------------------------------------------------------------------------
def _segment_distances(p0, p1):
    """Closest distance between every pair of segments and the position on each."""
    n = len(p0)
    d1 = (p1 - p0)[:, None, :]
    d2 = (p1 - p0)[None, :, :]
    r = p0[:, None, :] - p0[None, :, :]
    a = np.maximum((d1 * d1).sum(-1), 1e-12) * np.ones((1, n))
    e = np.maximum((d2 * d2).sum(-1), 1e-12) * np.ones((n, 1))
    b = (d1 * d2).sum(-1)
    c = (d1 * r).sum(-1)
    f = (d2 * r).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-9, np.clip((b * f - c * e) / np.maximum(den, 1e-9), 0.0, 1.0), 0.0)
    t = np.clip((b * s + f) / e, 0.0, 1.0)
    s = np.clip((b * t - c) / a, 0.0, 1.0)
    diff = r + s[..., None] * d1 - t[..., None] * d2
    return np.linalg.norm(diff, axis=-1), s


def _components(adjacent):
    n = len(adjacent)
    label = np.full(n, -1)
    count = 0
    for start in range(n):
        if label[start] >= 0:
            continue
        stack = [start]
        label[start] = count
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(adjacent[i] & (label < 0)):
                label[j] = count
                stack.append(int(j))
        count += 1
    return label, count


def _axis_of(p0, p1, members, peak_xy):
    """Vertical tower axis: length-weighted median of the steep members."""
    mid = 0.5 * (p0 + p1)
    vec = p1 - p0
    length = np.linalg.norm(vec, axis=1)
    steep = members & (np.abs(vec[:, 2]) >= 0.7 * np.maximum(length, 1e-9))
    use = steep if steep.sum() >= 3 else members
    if not use.any():
        return np.asarray(peak_xy, float)
    weight = length[use]
    centre = np.empty(2)
    for c in range(2):
        order = np.argsort(mid[use, c], kind='stable')
        half = np.searchsorted(np.cumsum(weight[order]), 0.5 * weight.sum())
        centre[c] = mid[use, c][order][min(half, len(order) - 1)]
    return centre


def _conductors(p0, p1, adjacent, position, axis_xy, core_radius, window_edge):
    """Near-horizontal members that leave the tower with a long unsupported run.

    Crossarms end at, or are braced along, their tips; a conductor keeps going.
    """
    vec = p1 - p0
    length = np.linalg.norm(vec, axis=1)
    out = np.zeros(len(p0), bool)
    r0 = np.linalg.norm(p0[:, :2] - axis_xy, axis=1)
    r1 = np.linalg.norm(p1[:, :2] - axis_xy, axis=1)
    for i in np.flatnonzero(np.abs(vec[:, 2]) <= 0.45 * np.maximum(length, 1e-9)):
        far, far_s = (r1[i], 1.0) if r1[i] > r0[i] else (r0[i], 0.0)
        if far <= core_radius + 2.0:
            continue
        joints = position[i][adjacent[i]]
        free = length[i] * (np.min(np.abs(joints - far_s)) if len(joints) else 1.0)
        if far >= window_edge or free > 5.0:
            out[i] = True
    return out


def _symmetry(samples, tree, axis_xy, directions, tolerance):
    """Best mirror/rotation match of member samples about the tower axis."""
    if len(samples) < 20:
        return 0.0
    rel = samples[:, :2] - axis_xy
    best = 0.0
    images = [-rel]
    for u in directions:
        images.append(rel - 2.0 * np.outer(rel @ u, u))
        images.append(2.0 * np.outer(rel @ u, u) - rel)
    for image in images:
        probe = samples.copy()
        probe[:, :2] = axis_xy + image
        d, _ = tree.query(probe, k=1, workers=threads.count())
        best = max(best, float(np.mean(d <= tolerance)))
    return best


def _sample_members(p0, p1, step):
    length = np.linalg.norm(p1 - p0, axis=1)
    out = [np.linspace(a, b, max(2, int(l / step) + 1)) for a, b, l in zip(p0, p1, length)]
    return np.vstack(out) if out else np.empty((0, 3))


def _envelope(samples, axis_xy, z_lo, z_hi, step):
    """Body half width per height slice, smoothed into a non-increasing taper."""
    radius = np.linalg.norm(samples[:, :2] - axis_xy, axis=1)
    n = max(1, int(np.ceil((z_hi - z_lo) / step)))
    which = np.clip(((samples[:, 2] - z_lo) / step).astype(int), 0, n - 1)
    half = np.full(n, np.nan)
    for i in range(n):
        inside = radius[which == i]
        if len(inside) >= 3:
            half[i] = np.percentile(inside, 60.0)
    known = np.flatnonzero(np.isfinite(half))
    if not len(known):
        return np.full(n, float(np.percentile(radius, 75.0))), step
    half = np.interp(np.arange(n), known, half[known])
    half = ndimage.median_filter(half, size=5, mode='nearest')
    return np.minimum.accumulate(half), step


def _analyse(voxels, peak_xy, ground_z, spacing, voxel, rng, sparse=False):
    """Members of one window; returns a tower model or None."""
    tree, lin, scatter, axis = _multiscale(voxels, sparse)
    linear = (lin >= 0.6) & (scatter <= 0.2)
    if linear.sum() < 60:
        return None
    pool = np.flatnonzero(linear)
    seeds = pool if len(pool) <= 3000 else np.sort(rng.choice(pool, 3000, replace=False))
    tolerance = float(np.clip(1.2 * voxel, 0.15, 0.40))
    gap = float(np.clip(6.0 * spacing, 1.2, 3.0))
    result = _native.extract_segments(
        voxels, axis, linear, seeds, tolerance, np.cos(np.radians(30.0)), gap,
        1.2, 4 if sparse else 6, 0.4, 500)
    if result is None:
        return None
    rows, _labels = result
    if len(rows) < 12:
        return None
    p0, p1 = rows[:, :3], rows[:, 3:6]
    connect = float(np.clip(max(4.0 * voxel, 5.0 * spacing), 0.7, 1.5))
    distance, position = _segment_distances(p0, p1)
    adjacent = distance <= connect
    np.fill_diagonal(adjacent, False)

    vec = p1 - p0
    length = np.linalg.norm(vec, axis=1)
    cos_z = np.abs(vec[:, 2]) / np.maximum(length, 1e-9)
    z_low = np.minimum(p0[:, 2], p1[:, 2])
    z_high = np.maximum(p0[:, 2], p1[:, 2])

    # Conductors are removed before connectivity so they cannot join structures.
    everything = np.ones(len(rows), bool)
    conductor = np.zeros(len(rows), bool)
    axis_xy = np.asarray(peak_xy, float)
    body = everything
    for _ in range(2):
        label, count = _components(adjacent & ~conductor[:, None] & ~conductor[None, :])
        # The tower is the component with the most member length rising highest.
        score = np.zeros(count)
        for c in range(count):
            m = (label == c) & ~conductor
            if m.sum() >= 4:
                score[c] = length[m].sum() * max(z_high[m].max() - z_low[m].min(), 0.0)
        if not score.any():
            return None
        body = (label == int(np.argmax(score))) & ~conductor
        axis_xy = _axis_of(p0, p1, body, peak_xy)
        steep = body & (cos_z >= 0.7)
        reach = np.linalg.norm(0.5 * (p0 + p1)[:, :2] - axis_xy, axis=1)
        core = float(np.percentile(reach[steep], 80.0)) if steep.any() else 4.0
        conductor = _conductors(p0, p1, adjacent, position, axis_xy, max(core, 2.0),
                                WINDOW_RADIUS_M - 1.0)

    body &= ~conductor
    if body.sum() < 12:
        return None
    z_lo, z_hi = float(z_low[body].min()), float(z_high[body].max())
    # Disconnected parts of a partially observed tower: inside the body footprint
    # and steeply or horizontally braced like the rest.
    radius = np.linalg.norm(0.5 * (p0 + p1)[:, :2] - axis_xy, axis=1)
    core = float(np.percentile(radius[body], 75.0))
    near_body = distance[:, body].min(axis=1) <= 3.0 * connect
    members = body | (near_body & ~conductor & (radius <= core + 1.0)
                      & (z_low >= z_lo - 2.0) & (z_high <= z_hi + 2.0))
    z_lo, z_hi = float(z_low[members].min()), float(z_high[members].max())

    height = z_hi - z_lo
    top_hag = z_hi - ground_z
    degree = adjacent[members][:, members].sum(axis=1)
    horizontal = int((cos_z[members] <= 0.25).sum())
    diagonal = int(((cos_z[members] > 0.25) & (cos_z[members] <= 0.95)).sum())
    steep = int((cos_z[members] > 0.7).sum())
    junctions = int((degree >= 2).sum())
    total_length = float(length[members].sum())
    member_count = int(members.sum())
    if (height < MIN_HEIGHT_M or top_hag < MIN_TOP_HAG_M or member_count < 14
            or diagonal < 6 or horizontal < 2 or steep < 3
            or junctions < 0.6 * member_count or total_length < 5.0 * height):
        return None

    samples = _sample_members(p0[members], p1[members], max(voxel, 0.3))
    sample_tree = cKDTree(samples)
    xy = samples[:, :2] - axis_xy
    _values, frame = np.linalg.eigh(xy.T @ xy)
    symmetry = _symmetry(samples, sample_tree, axis_xy, (frame[:, 0], frame[:, 1]),
                         max(2.5 * tolerance, 0.5))
    half, step = _envelope(samples, axis_xy, z_lo, z_hi, float(np.clip(height / 20.0, 1.0, 3.0)))
    third = max(1, len(half) // 3)
    taper = float(np.median(half[-third:]) / max(np.median(half[:third]), 1e-6))
    cycles = int(adjacent[members][:, members].sum() // 2) - member_count + 1
    # Linear structure explained by members inside the envelope.
    which = np.clip(((voxels[:, 2] - z_lo) / step).astype(int), 0, len(half) - 1)
    inside = ((np.linalg.norm(voxels[:, :2] - axis_xy, axis=1) <= half[which] + 0.5)
              & (voxels[:, 2] >= z_lo + 0.3 * height) & (voxels[:, 2] <= z_hi))
    explained = 0.0
    if inside.any():
        d, _ = sample_tree.query(voxels[inside], k=1, workers=threads.count())
        explained = float(np.mean(d <= 2.0 * tolerance))
    regular = float(np.mean(rows[members, 6] <= 0.7 * tolerance))
    confidence = (0.25 * min(1.0, symmetry / 0.6) + 0.25 * min(1.0, explained / 0.6)
                  + 0.20 * min(1.0, max(cycles, 0) / (0.5 * member_count))
                  + 0.15 * min(1.0, diagonal / 20.0)
                  + 0.15 * min(1.0, max(0.0, 1.1 - taper) / 0.5))
    if confidence < 0.55 or explained < 0.3 or symmetry < 0.25:
        return None
    return dict(rows=rows[members], conductor_rows=rows[conductor], axis_xy=axis_xy,
                z_lo=z_lo, z_hi=z_hi, half=half, step=step, voxel=voxel,
                connect=connect, tolerance=tolerance, spacing=spacing,
                voxels=voxels, voxel_tree=tree, voxel_axis=axis, voxel_lin=lin,
                voxel_scatter=scatter,
                summary=dict(members=member_count, vertical_legs=steep,
                             horizontal=horizontal, diagonal=diagonal, junctions=junctions,
                             height_m=float(height), confidence=float(confidence),
                             symmetry=float(symmetry), taper_ratio=taper,
                             explained=explained, regular=regular,
                             conductor_members=int(conductor.sum())))


def _complete_members(model, gap, rng):
    """Find braces the first pass missed: relaxed support, but BOTH ends must
    land on validated members, which irregular vegetation rarely does."""
    voxels, axis = model['voxels'], model['voxel_axis']
    tolerance, connect = model['tolerance'], model['connect']
    added = 0
    for _ in range(2):
        rows = model['rows']
        near = _native.point_segments(voxels, rows[:, :6])
        if near is None:
            break
        which = np.clip(((voxels[:, 2] - model['z_lo']) / model['step']).astype(int),
                        0, len(model['half']) - 1)
        free = ((near[1] > tolerance)
                & (np.linalg.norm(voxels[:, :2] - model['axis_xy'], axis=1) <= model['half'][which] + 0.5)
                & (voxels[:, 2] >= model['z_lo']) & (voxels[:, 2] <= model['z_hi'])
                & (model['voxel_lin'] >= 0.4) & (model['voxel_scatter'] <= 0.3))
        pool = np.flatnonzero(free)
        if len(pool) < 8:
            break
        seeds = pool if len(pool) <= 3000 else np.sort(rng.choice(pool, 3000, replace=False))
        found = _native.extract_segments(voxels, axis, free, seeds, tolerance,
                                         np.cos(np.radians(35.0)), gap, 0.8, 5, 0.45, 300)
        if found is None or not len(found[0]):
            break
        extra = found[0]
        ends = []
        for side in (extra[:, :3], extra[:, 3:6]):
            hit = _native.point_segments(side, rows[:, :6])
            ends.append(hit[1] <= connect)
        extra = extra[ends[0] & ends[1]]
        if not len(extra):
            break
        model['rows'] = np.vstack([rows, extra])
        added += len(extra)
    model['summary']['completed_members'] = added
    return model


# ---------------------------------------------------------------------------
# Point recovery
# ---------------------------------------------------------------------------
def _recover(model, points):
    """Points supported by a validated member (True) - everything else False."""
    rows = model['rows']
    segments = rows[:, :6]
    nearest = _native.point_segments(points, segments)
    if nearest is None:
        return np.zeros(len(points), bool), np.zeros(len(points)), np.zeros(len(points))
    index, dist, second = nearest
    voxel = model['voxel']
    # Adaptive residual threshold per member from its own TLS residual.
    tol = np.clip(np.maximum(3.0 * rows[:, 6], 0.8 * voxel), 0.12, 0.35)[index]
    direction = segments[:, 3:] - segments[:, :3]
    direction /= np.maximum(np.linalg.norm(direction, axis=1), 1e-9)[:, None]
    near = np.flatnonzero(dist <= 1.8 * tol)
    accept = np.zeros(len(points), bool)
    conductor_dist = np.full(len(points), np.inf)
    if len(model['conductor_rows']) and len(near):
        other = _native.point_segments(points[near], model['conductor_rows'][:, :6])
        if other is not None:
            conductor_dist[near] = other[1]
    if not len(near):
        return accept, dist, conductor_dist
    _d, at = model['voxel_tree'].query(points[near], k=1, workers=threads.count())
    aligned = np.abs(np.einsum('ij,ij->i', model['voxel_axis'][at], direction[index[near]]))
    linear = model['voxel_lin'][at] >= 0.5
    scatter = model['voxel_scatter'][at]
    d, t = dist[near], tol[near]
    core = d <= t
    consistent = ((linear & (aligned >= np.cos(np.radians(40.0))))
                  | ((second[near] <= 1.6 * t) & (scatter <= 0.2))  # structural junction
                  | ((d <= 0.6 * t) & (scatter <= 0.2)))
    accept[near[core & consistent & (conductor_dist[near] > d)]] = True

    # Directional region growing: thick members and joints adjoining accepted points.
    reach = float(np.clip(3.0 * model['spacing'], 0.25, 0.8))
    for _ in range(3):
        seeds = np.flatnonzero(accept)
        waiting = near[~accept[near]]
        if not len(seeds) or not len(waiting):
            break
        d_seed, j = cKDTree(points[seeds]).query(points[waiting], k=1, workers=threads.count(),
                                                 distance_upper_bound=reach)
        ok = np.isfinite(d_seed)
        waiting, j = waiting[ok], seeds[j[ok]]
        pos = np.searchsorted(near, waiting)
        grow = (index[waiting] == index[j]) & (dist[waiting] <= 1.5 * tol[waiting]) \
            & (scatter[pos] <= 0.3) & ((aligned[pos] >= 0.7) | (dist[waiting] <= tol[waiting])) \
            & (conductor_dist[waiting] > dist[waiting])
        if not grow.any():
            break
        accept[waiting[grow]] = True
    return accept, dist, conductor_dist


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def refine_towers(xyz, before, after, *, tower_class, eligible_classes, writable=None,
                  ground_class=None, wire_class=None, pole_classes=(), restore=None,
                  check_cancel=lambda: None, progress=lambda p, t: None):
    """Return (classes, report). `before` is the pre-run classification.

    eligible_classes: original classes a point may have to become a tower point.
    restore: classes to give back to points this run labelled pole inside a
    lattice tower but off every member.
    """
    started = time.perf_counter()
    report = dict(towers=0, changed=0, recovered=0, from_wire=0, pole_restored=0,
                  candidates=0, items=[], coordinates_modified=False)
    if not _native.available():
        report['skipped'] = 'native refinement DLL unavailable: ' + _native.info()['error']
        return after, report
    xyz = np.asarray(xyz, dtype=float)
    after = np.asarray(after)
    writable = np.ones(len(before), bool) if writable is None else np.asarray(writable, bool)
    eligible = np.isin(before, list(eligible_classes) + [tower_class]) & writable
    if ground_class is not None:
        eligible &= (after != ground_class) & (before != ground_class)
    finite = np.isfinite(xyz).all(axis=1)
    eligible &= finite
    rows = np.flatnonzero(eligible)
    if len(rows) < 500:
        report['seconds'] = time.perf_counter() - started
        return after, report
    progress(2, 'Towers: height above ground')
    ground_rows = (np.flatnonzero(finite & ((after == ground_class) | (before == ground_class)))
                   if ground_class is not None else np.empty(0, np.int64))
    hag = _height_above_ground(xyz, rows, ground_rows)
    high = (hag >= ABOVE_GROUND_M) & (hag <= 150.0)
    rows, hag = rows[high], hag[high]
    if len(rows) < 500:
        report['seconds'] = time.perf_counter() - started
        return after, report
    check_cancel()
    xy = xyz[rows, :2]
    peaks = _candidate_peaks(xy, hag)
    report['candidates'] = len(peaks)
    index = _ColumnIndex(xy) if peaks else None
    work = after.copy()
    done = []
    rng_seed = 9173
    def prepare(peak):
        top, px, py = peak
        check_cancel()
        # Lightweight screen: enough thin linear structure in the upper part.
        screen = index.query(px, py, 12.0)
        screen = screen[hag[screen] >= max(4.0, 0.4 * top)]
        if len(screen) < 150:
            return None
        origin = np.array([px, py, float(np.min(xyz[rows[screen], 2]))])
        upper, _inv = _voxelize(xyz[rows[screen]] - origin, 0.3)
        if len(upper) < 100:
            return None
        upper_tree = cKDTree(upper)
        pick = upper[::max(1, len(upper) // 1500)]
        lin, scatter, _axis = _pca(upper, upper_tree, pick, 10)
        if np.mean((lin >= 0.65) & (scatter <= 0.15)) < 0.12:
            return None
        local = index.query(px, py, WINDOW_RADIUS_M)
        points = xyz[rows[local]] - origin
        ground_z = float(np.median(xyz[rows[local], 2] - hag[local])) - origin[2]
        spacing = _spacing(upper, upper_tree)
        spacing = min(spacing, _spacing(points[::max(1, len(points) // 100_000)]))
        voxel = float(np.clip(1.4 * spacing, 0.14, 0.35))
        voxels, _inv = _voxelize(points, voxel)
        if len(voxels) > 220_000:
            voxel = 0.35
            voxels, _inv = _voxelize(points, voxel)
        model = _analyse(voxels, (0.0, 0.0), ground_z, spacing, voxel,
                         np.random.default_rng(rng_seed))
        if model is None and top >= 18.0 and len(voxels) <= 4000:
            # Shorter PCA neighborhoods separate sparse braces at junctions.
            # Keep all structure, symmetry and conductor rejection tests.
            check_cancel()
            voxel = .32  # merge repeated returns at brace junctions
            voxels, _inv = _voxelize(points, voxel)
            model = _analyse(voxels, (0., 0.), ground_z, spacing, voxel,
                             np.random.default_rng(rng_seed), sparse=True)
            if model is not None:
                model['summary']['sparse_fit'] = True
        if model is None:
            return None
        return model, origin, spacing, voxel, points, local

    # Independent geometry fits may overlap. Commit results in peak order so
    # duplicate suppression and point ownership remain deterministic.
    from concurrent.futures import ThreadPoolExecutor
    cpu = threads.count()
    workers = min(3, max(1, cpu // 4), max(1, len(peaks)))
    def fit(peak):
        with threads.budget(cpu // workers, numba=False):
            return prepare(peak)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for number, (top, px, py) in enumerate(peaks):
            check_cancel()
            progress(5 + 90 * number / max(len(peaks), 1), f'Towers: candidate {number + 1}/{len(peaks)}')
            for j in range(number, min(number + workers, len(peaks))):
                if j not in pending:
                    pending[j] = pool.submit(fit, peaks[j])
            task = pending.pop(number)
            if any((px - ax) ** 2 + (py - ay) ** 2 <= r * r for ax, ay, r in done):
                task.cancel()
                continue
            result = task.result()
            if result is None:
                continue
            model, origin, spacing, voxel, points, local = result
            centre = model['axis_xy']
            segments = model['rows'][:, :6]
            extent = float(max(np.linalg.norm(segments[:, :2] - centre, axis=1).max(),
                               np.linalg.norm(segments[:, 3:5] - centre, axis=1).max()))
            world = centre + origin[:2]
            if any((world[0] - ax) ** 2 + (world[1] - ay) ** 2 <= 36.0 for ax, ay, _r in done):
                continue
            done.append((float(world[0]), float(world[1]), float(model['half'].max() + 3.0)))

            model = _complete_members(model, float(np.clip(6.0 * spacing, 1.2, 3.0)),
                                      np.random.default_rng(rng_seed + 1))
            segments = model['rows'][:, :6]
            accept, dist, conductor_dist = _recover(model, points)
            global_rows = rows[local]
            current = work[global_rows]
            # Existing conductors stay conductors.
            if wire_class is not None:
                accept &= before[global_rows] != wire_class
            take = accept & (current != tower_class)
            report['recovered'] += int(take.sum())
            if wire_class is not None:
                report['from_wire'] += int((take & (current == wire_class)).sum())
            work[global_rows[take]] = tower_class
            # A lattice tower is not a cylindrical pole: undo pole labels off the members.
            pole_set = [int(c) for c in pole_classes if int(c) != tower_class]
            if pole_set and restore is not None:
                which = np.clip(((points[:, 2] - model['z_lo']) / model['step']).astype(int),
                                0, len(model['half']) - 1)
                footprint = ((np.linalg.norm(points[:, :2] - centre, axis=1) <= model['half'][which] + 0.5)
                             & (points[:, 2] <= model['z_hi'] + 0.5))
                back = footprint & ~accept & np.isin(current, pole_set) & (restore[global_rows] != current)
                work[global_rows[back]] = restore[global_rows[back]]
                report['pole_restored'] += int(back.sum())
            summary = dict(model['summary'])
            summary.update(axis=[float(world[0]), float(world[1])],
                           z_range=[float(model['z_lo'] + origin[2]), float(model['z_hi'] + origin[2])],
                           extent_m=extent, voxel_m=voxel, spacing_m=spacing,
                           tower_points=int(accept.sum()))
            report['items'].append(summary)
            report['towers'] += 1
    report['changed'] = int(np.count_nonzero(work != after))
    report['seconds'] = time.perf_counter() - started
    progress(100, f'Towers: {report["towers"]} detected, {report["changed"]:,} class changes')
    return work, report
