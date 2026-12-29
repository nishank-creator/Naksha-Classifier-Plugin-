"""Adaptive Span-Based Catenary Refinement (ASCR) for powerline conductors.

Runs after the Find Wires pass and the earlier refinement,
which it does not replace. Geometry and statistics only: sparse voxel / PCGrid
candidate filtering, multi-scale PCA, Spatial Line Clustering, span
segmentation, transverse separation, robust quadratic and catenary fitting,
bidirectional directional growth and MAD-based residual validation.

It only adds the conductor class. No point is moved, created or interpolated:
an unsupported gap stays empty.
"""
import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import native_kernels as _native
from .tower_refine import _height_above_ground, _pca, _voxelize
from . import threads

MIN_DETECT_HAG_M = 3.0    # conductors are not searched for below this
MIN_RECOVER_HAG_M = 2.0   # a validated curve may be followed down to this
MAX_GAP_M = 40.0          # widest hole a span may be joined across
MIN_SPAN_M = 8.0
MAX_PASSES = 3            # later passes add almost nothing for the time they take


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_ASCR', '1').strip().lower() not in ('0', 'false', 'no', 'off')


# ---------------------------------------------------------------------------
# Curve model: s along the horizontal span axis, lateral(s) and height(s)
# ---------------------------------------------------------------------------
def _frame(points):
    origin = points[:, :2].mean(axis=0)
    d = points[:, :2] - origin
    _v, vectors = np.linalg.eigh(d.T @ d)
    axis = vectors[:, 1]
    if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
        axis = -axis
    return origin, axis, np.array([-axis[1], axis[0]])


def _local(model, points):
    d = points[:, :2] - model['origin']
    return d @ model['axis'], d @ model['normal']


def _height(model, s):
    if model['catenary'] is not None:
        a, b, d = model['catenary']
        return a * (np.cosh(np.clip((s - b) / a, -30, 30)) - 1.0) + d
    return np.polyval(model['z'], s)


def _residuals(model, points):
    """(along, 3-D distance to the curve) for every point."""
    s, u = _local(model, points)
    du = u - np.polyval(model['u'], s)
    z0 = _height(model, s)
    slope = (_height(model, s + 0.25) - z0) / 0.25
    dz = (points[:, 2] - z0) / np.sqrt(1.0 + slope * slope)
    return s, np.hypot(du, dz)


def _robust_poly(s, y, degree, weights=None, rounds=4):
    degree = min(degree, max(0, len(np.unique(s)) - 1))
    keep = np.ones(len(s), bool)
    for _ in range(rounds):
        coef = np.polyfit(s[keep], y[keep], degree)
        res = np.abs(y - np.polyval(coef, s))
        limit = max(3.0 * 1.4826 * float(np.median(res[keep])), 0.08)
        keep = res <= limit
        if keep.sum() <= degree + 1:
            keep = np.ones(len(s), bool)
            break
    return coef, keep


def fit_span(points, seed=9173):
    """Fit one conductor span; None when the points do not describe one curve."""
    if len(points) < 6:
        return None
    origin, axis, normal = _frame(points)
    d = points[:, :2] - origin
    s, u = d @ axis, d @ normal
    length = float(s.max() - s.min())
    if length < 1.0:
        return None
    lateral, lateral_ok = _robust_poly(s, u, 2 if length > 25.0 else 1)
    z = points[:, 2]
    zcoef = None
    if length > 12.0 and len(points) >= 12:
        found = _native.ransac_quadratic(s, z, 0.12, 120, seed)
        if found is not None and found[1] >= 0.6 * len(points):
            near = np.abs(z - np.polyval(found[0], s)) <= 0.2
            if near.sum() >= 6:
                zcoef = np.polyfit(s[near], z[near], 2)
    if zcoef is None:
        zcoef, _ = _robust_poly(s, z, 2 if length > 12.0 else 1)
    zcoef = np.pad(np.asarray(zcoef, float), (3 - len(zcoef), 0))
    # A conductor never arches upward noticeably.
    if zcoef[0] < -1.5e-4:
        zcoef = np.pad(_robust_poly(s, z, 1)[0], (1, 0))
    model = dict(origin=origin, axis=axis, normal=normal, u=lateral, z=zcoef,
                 catenary=None, smin=float(s.min()), smax=float(s.max()))
    _s, res = _residuals(model, points)
    inlier = res <= max(0.25, 3.0 * 1.4826 * float(np.median(res)))
    sag = zcoef[0] * length * length / 4.0
    if zcoef[0] > 1e-6 and sag >= 0.25 and inlier.sum() >= 20:
        a0 = float(np.clip(0.5 / zcoef[0], 1.0, 1e5))
        b0 = float(-zcoef[1] / (2.0 * zcoef[0]))
        d0 = float(np.polyval(zcoef, b0))
        fitted = _native.catenary_fit(s[inlier], z[inlier], a0, b0, d0, 0.1,
                                      s.min() - 4 * length, s.max() + 4 * length,
                                      z.min() - 30.0, z.max() + 10.0)
        if fitted is not None:
            candidate = dict(model, catenary=fitted[:3])
            _s, other = _residuals(candidate, points)
            # Keep the catenary only when it describes the span at least as well.
            if np.sqrt(np.mean(other[inlier] ** 2)) <= 1.02 * np.sqrt(np.mean(res[inlier] ** 2)):
                model, res = candidate, other
    core = res[inlier] if inlier.any() else res
    model.update(rms=float(np.sqrt(np.mean(core ** 2))),
                 mad=float(1.4826 * np.median(core)),
                 inliers=float(inlier.mean()), length=length)
    return model


def _segment_spans(points, depth=0):
    """Split a chain at supports until every part is a single curve."""
    model = fit_span(points)
    if model is None:
        return []
    if (model['rms'] <= 0.12 and model['inliers'] >= 0.9) or depth >= 6 or model['length'] < 16.0:
        return [(model, points)]
    s, _u = _local(model, points)
    best = None
    for fraction in np.linspace(0.15, 0.85, 15):
        cut = s.min() + fraction * (s.max() - s.min())
        parts = (points[s <= cut], points[s > cut])
        models = [fit_span(p) for p in parts]
        if any(m is None for m in models):
            continue
        cost = sum(m['rms'] * len(p) for m, p in zip(models, parts)) / len(points)
        if best is None or cost < best[0]:
            best = (cost, parts)
    if best is None or best[0] > 0.8 * model['rms']:
        return [(model, points)]
    return _segment_spans(best[1][0], depth + 1) + _segment_spans(best[1][1], depth + 1)


# ---------------------------------------------------------------------------
# Candidate detection and Spatial Line Clustering
# ---------------------------------------------------------------------------
def _cell_keys(points, origin, size):
    ijk = np.floor((points - origin) / size).astype(np.int64) + 2
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


_NEIGHBOURS = [(i << 42) + (j << 21) + k for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]


def _thin_cells(keys, limit=14):
    """PCGrid: keep cells whose 3x3x3 neighbourhood is sparse, as around a wire."""
    cells = np.unique(keys)
    count = np.zeros(len(cells), np.int16)
    for offset in _NEIGHBOURS:
        probe = cells + offset
        at = np.minimum(np.searchsorted(cells, probe), len(cells) - 1)
        count += cells[at] == probe
    return cells[count <= limit]


def _member(keys, table):
    at = np.minimum(np.searchsorted(table, keys), len(table) - 1)
    return table[at] == keys


def _line_chains(points, direction, spacing, noise):
    """Join linear voxels along their own direction only (never sideways)."""
    n = len(points)
    if n < 2:
        return np.zeros(n, np.int64)
    k = min(32, n)
    radius = float(np.clip(8.0 * spacing, 1.5, 4.0))
    dist, idx = cKDTree(points).query(points, k=k, workers=threads.count(), distance_upper_bound=radius)
    a = np.repeat(np.arange(n), k)
    b, dist = idx.ravel(), dist.ravel()
    ok = (b < n) & (b != a)
    a, b, dist = a[ok], b[ok], np.maximum(dist[ok], 1e-9)
    delta = points[b] - points[a]
    da, db = direction[a], direction[b]
    along = np.einsum('ij,ij->i', delta, da)
    offset = np.linalg.norm(delta - along[:, None] * da, axis=1)
    ok = ((np.abs(np.einsum('ij,ij->i', da, db)) >= np.cos(np.radians(10.0)))
          & (np.abs(along) / dist >= np.cos(np.radians(15.0)))
          & (offset <= max(0.18, 3.0 * noise)))
    graph = coo_matrix((np.ones(ok.sum(), np.int8), (a[ok], b[ok])), shape=(n, n))
    _count, label = connected_components(graph, directed=False)
    return label


def _ends(points):
    """Both end points of a chain with their outward unit directions."""
    origin, axis, _normal = _frame(points)
    s = (points[:, :2] - origin) @ axis
    out = []
    for sign in (-1.0, 1.0):
        t = sign * s
        tip = t.max()
        near = points[t >= tip - 8.0]
        head = points[t >= tip - 0.75].mean(axis=0)
        if len(near) >= 3 and np.ptp((near[:, :2] - origin) @ axis) > 0.5:
            run = (near[:, :2] - origin) @ axis
            zslope = np.polyfit(run, near[:, 2], 1)[0]
            _o, local_axis, _n = _frame(near)
            if local_axis @ axis < 0:
                local_axis = -local_axis
            vector = np.array([sign * local_axis[0], sign * local_axis[1], sign * zslope])
        else:
            vector = np.array([sign * axis[0], sign * axis[1], 0.0])
        out.append((head, vector))
    return out


def _merge_chains(chains):
    """Span reconstruction: link ends that predict each other and share a curve."""
    if len(chains) < 2:
        return chains
    heads, vectors, owner = [], [], []
    for number, points in enumerate(chains):
        for head, vector in _ends(points):
            heads.append(head)
            vectors.append(vector)
            owner.append(number)
    heads, vectors, owner = np.array(heads), np.array(vectors), np.array(owner)
    pairs = cKDTree(heads).query_pairs(MAX_GAP_M, output_type='ndarray')
    if not len(pairs):
        return chains
    a, b = pairs[:, 0], pairs[:, 1]
    delta = heads[b] - heads[a]
    ok = owner[a] != owner[b]
    gap = np.linalg.norm(delta, axis=1)
    for i, j, sign in ((a, b, 1.0), (b, a, -1.0)):
        d = sign * delta
        v = vectors[i]
        horizontal = np.linalg.norm(v[:, :2], axis=1)
        unit = v[:, :2] / np.maximum(horizontal, 1e-9)[:, None]
        run = np.einsum('ij,ij->i', d[:, :2], unit)
        side = np.abs(d[:, 0] * unit[:, 1] - d[:, 1] * unit[:, 0])
        rise = np.abs(d[:, 2] - run * v[:, 2] / np.maximum(horizontal, 1e-9))
        ok &= (run >= -1.0) & (side <= 0.3 + 0.015 * gap) & (rise <= 0.4 + 0.03 * gap)
    pairs, gap = pairs[ok], gap[ok]
    parent = np.arange(len(chains))
    members = {i: [i] for i in range(len(chains))}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in np.argsort(gap, kind='stable'):
        ra, rb = find(owner[pairs[k, 0]]), find(owner[pairs[k, 1]])
        if ra == rb:
            continue
        joint = np.vstack([chains[i] for i in members[ra] + members[rb]])
        model = fit_span(joint)
        if model is None or model['rms'] > 0.16 or model['inliers'] < 0.85:
            continue
        parent[rb] = ra
        members[ra] += members.pop(rb)
    return [np.vstack([chains[i] for i in group]) for group in members.values()]


# ---------------------------------------------------------------------------
# Model validation
# ---------------------------------------------------------------------------
def _occupancy(model, points):
    s, res = _residuals(model, points)
    s = s[res <= 0.35]
    if not len(s):
        return 0.0
    bins = np.unique(np.floor((s - model['smin']) / 1.0))
    return len(bins) / max(model['length'], 1.0)


def _isolation(model, cloud, tree, linear):
    """Share of nearby clutter-free voxels: high in air, low in foliage.

    Linear voxels off the curve are neighbouring conductors, not clutter."""
    s = np.arange(model['smin'], model['smax'], 1.0)
    u = np.polyval(model['u'], s)
    xy = model['origin'] + np.outer(s, model['axis']) + np.outer(u, model['normal'])
    samples = np.column_stack([xy, _height(model, s)])
    hits = tree.query_ball_point(samples, 1.2, workers=threads.count())
    near = np.unique(np.concatenate([np.asarray(h, np.int64) for h in hits]
                                    + [np.empty(0, np.int64)]))
    if not len(near):
        return 0.0
    _s, res = _residuals(model, cloud[near])
    core = res <= 0.35
    clutter = int((~core & ~linear[near]).sum())
    return float(core.sum() / max(core.sum() + clutter, 1))


def _spread_models(models, cloud, tree, seed_tree, linear):
    """Validated, de-duplicated conductor models, strongest first."""
    accepted = []
    for model, points in models:
        if model['length'] < MIN_SPAN_M or model['rms'] > 0.2 or model['inliers'] < 0.75:
            continue
        mid = 0.5 * (model['smin'] + model['smax'])
        slope = max(abs(_height(model, t + 0.5) - _height(model, t - 0.5))
                    for t in (model['smin'], mid, model['smax']))
        if slope > 0.8 or _occupancy(model, points) < 0.3:
            continue
        model['seeded'] = 0.0
        if seed_tree is not None:
            d, _ = seed_tree.query(points, k=1, distance_upper_bound=0.4, workers=threads.count())
            model['seeded'] = float(np.mean(np.isfinite(d)))
        model['isolation'] = _isolation(model, cloud, tree, linear)
        accepted.append((model, points))
    accepted.sort(key=lambda mp: (mp[0]['seeded'] >= 0.3, mp[0]['length'] * mp[0]['inliers']),
                  reverse=True)
    reference = [m for m, _p in accepted if m['seeded'] >= 0.3]
    final = []
    for model, points in accepted:
        if model['seeded'] < 0.3:
            # A newly found line needs stronger evidence than a seeded one, and
            # should run like a validated conductor nearby unless it is long.
            centre = points[:, :2].mean(axis=0)
            parallel = any(abs(model['axis'] @ m['axis']) >= np.cos(np.radians(20.0))
                           and np.linalg.norm(centre - m['origin']) <= 0.5 * m['length'] + 80.0
                           for m in reference)
            if model['isolation'] < 0.7 or model['length'] < (12.0 if parallel else 30.0):
                continue
        elif model['isolation'] < 0.2:
            continue
        duplicate = False
        for kept in final:
            if abs(model['axis'] @ kept['axis']) < 0.95:
                continue
            _s, res = _residuals(kept, points)
            s, _u = _local(kept, points)
            inside = (s >= kept['smin'] - 2.0) & (s <= kept['smax'] + 2.0)
            if inside.mean() >= 0.6 and np.median(res[inside]) <= 0.2:
                duplicate = True
                break
        if not duplicate:
            final.append(model)
    return final


# ---------------------------------------------------------------------------
# Bidirectional recovery
# ---------------------------------------------------------------------------
class _Cells:
    """One sort of all candidate points into 2 m cells."""

    def __init__(self, points, origin, size=2.0):
        self.points, self.origin, self.size = points, origin, size
        keys = _cell_keys(points, origin, size)
        self.order = np.argsort(keys, kind='stable')
        self.keys = keys[self.order]

    def near(self, samples):
        wanted = np.unique(_cell_keys(samples, self.origin, self.size))
        wanted = np.unique(np.concatenate([wanted + o for o in _NEIGHBOURS]))
        first = np.searchsorted(self.keys, wanted, 'left')
        count = np.searchsorted(self.keys, wanted, 'right') - first
        total = int(count.sum())
        if not total:
            return np.empty(0, np.int64)
        shift = np.repeat(first - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
        return self.order[np.arange(total) + shift]


def _curve_samples(model, lo, hi):
    s = np.arange(lo, hi + 1.0, 1.0)
    xy = (model['origin'] + np.outer(s, model['axis'])
          + np.outer(np.polyval(model['u'], s), model['normal']))
    return np.column_stack([xy, _height(model, s)])


def _tolerance(model):
    return float(np.clip(3.0 * model['mad'] + 0.04, 0.08, 0.30))


def _supported(model, points, lo, hi):
    """Points of one curve that pass residual and clutter validation."""
    tol = _tolerance(model)
    s, res = _residuals(model, points)
    window = (s >= lo) & (s <= hi) & (res <= 4.0 * tol)
    index = np.flatnonzero(window)
    if not len(index):
        return index, s[index], res[index]
    bins = np.floor((s[index] - lo) / 1.0).astype(np.int64)
    core = np.bincount(bins[res[index] <= tol], minlength=int(bins.max()) + 1)
    shell = np.bincount(bins[res[index] > tol], minlength=int(bins.max()) + 1)
    # Inside dense foliage only the returns closest to the curve are believed.
    crowded = (shell > 3 * np.maximum(core, 1))[bins]
    ok = res[index] <= np.where(crowded, 0.45 * tol, tol)
    index = index[ok]
    return index, s[index], res[index]


def _grow(model, cells, points, check_cancel):
    """Extend the span both ways while returns keep following the curve."""
    for _ in range(25):
        check_cancel()
        lo, hi = model['smin'] - 20.0, model['smax'] + 20.0
        near = cells.near(_curve_samples(model, lo, hi))
        if not len(near):
            break
        index, s, _res = _supported(model, points[near], lo, hi)
        if not len(index):
            break
        grown = [model['smin'], model['smax']]
        occupied = np.unique(np.floor(s))
        for side, sign in ((0, -1.0), (1, 1.0)):
            beyond = np.sort(sign * (occupied[sign * occupied > sign * grown[side]]))
            reach = sign * grown[side]
            count = 0
            for t in beyond:
                if t - reach > 6.0:
                    break
                reach, count = t, count + 1
            if count >= 3:
                grown[side] = sign * reach
        if grown[0] > model['smin'] - 0.9 and grown[1] < model['smax'] + 0.9:
            break
        inside = (s >= grown[0]) & (s <= grown[1])
        refit = fit_span(points[near[index[inside]]])
        if refit is None or refit['rms'] > 0.2 or refit['inliers'] < 0.8:
            break
        flip = 1.0 if refit['axis'] @ model['axis'] > 0 else -1.0
        span = model['smax'] - model['smin']
        refit.update(seeded=model['seeded'], isolation=model['isolation'])
        if flip < 0 or refit['length'] <= span + 0.5:
            break
        model = refit
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _one_pass(xyz, before, after, *, wire_class, eligible_classes, seed_mask=None,
                      writable=None, ground_class=None, protected_classes=(), check_cancel=lambda: None,
                      progress=lambda p, t: None, cache=None):
    """Return (classes, report); only adds `wire_class` to validated curve points.

    seed_mask: points the existing Find Wires pass labelled (even if a later
    step removed the label); they join the classified points as evidence.
    """
    started = time.perf_counter()
    report = dict(spans=0, recovered=0, changed=0, new_spans=0, items=[],
                  catenary=0, coordinates_modified=False)
    if not _native.available():
        report['skipped'] = 'native refinement DLL unavailable: ' + _native.info()['error']
        return after, report
    xyz = np.asarray(xyz, dtype=float)
    after = np.asarray(after)
    writable = np.ones(len(before), bool) if writable is None else np.asarray(writable, bool)
    seeds = after == wire_class
    if seed_mask is not None:
        seeds |= seed_mask
    eligible = np.isin(before, list(eligible_classes) + [wire_class]) | seeds
    finite = np.isfinite(xyz).all(axis=1)
    eligible &= finite
    if ground_class is not None:
        eligible &= after != ground_class
    if len(protected_classes):
        eligible &= ~np.isin(after, list(protected_classes))
    rows = np.flatnonzero(eligible)
    if len(rows) < 50:
        report['seconds'] = time.perf_counter() - started
        return after, report
    progress(3, 'Powerline spans: height above ground')
    ground_rows = (np.flatnonzero(finite & ((after == ground_class) | (before == ground_class)))
                   if ground_class is not None else np.empty(0, np.int64))
    cache = {} if cache is None else cache
    if not (np.array_equal(cache.get('rows'), rows) and np.array_equal(cache.get('ground'), ground_rows)):
        cache.clear()
        cache.update(rows=rows, ground=ground_rows, hag=_height_above_ground(xyz, rows, ground_rows))
    hag = cache['hag']
    rows = rows[hag >= MIN_RECOVER_HAG_M]
    hag = hag[hag >= MIN_RECOVER_HAG_M]
    if len(rows) < 50:
        report['seconds'] = time.perf_counter() - started
        return after, report
    origin = xyz[rows].min(axis=0)
    points = xyz[rows] - origin
    is_seed = seeds[rows]
    check_cancel()

    progress(10, 'Powerline spans: sparse candidate filtering')
    high = np.flatnonzero((hag >= MIN_DETECT_HAG_M) | is_seed)
    if not np.array_equal(cache.get('high'), high):
        sample = points[high[::max(1, len(high) // 200_000)]]
        d, _ = cKDTree(points[high]).query(sample[::max(1, len(sample) // 3000)], k=2, workers=threads.count())
        spacing = float(np.clip(np.median(d[:, 1]), 0.03, 1.0))
        keys = _cell_keys(points[high], np.zeros(3), 1.0)
        cache.update(high=high, spacing=spacing, keys=keys, thin=_member(keys, _thin_cells(keys)))
    spacing, keys = cache['spacing'], cache['keys']
    thin = cache['thin'].copy()
    if is_seed[high].any():
        thin |= _member(keys, np.unique(keys[is_seed[high]]))
    selected = high[thin]
    if len(selected) < 30:
        report['seconds'] = time.perf_counter() - started
        return after, report
    voxel = float(np.clip(2.5 * spacing, 0.20, 0.35))
    cloud, inverse = _voxelize(points[selected], voxel)
    voxel_seed = np.zeros(len(cloud), bool)
    voxel_seed[inverse[is_seed[selected]]] = True
    check_cancel()

    progress(25, f'Powerline spans: PCA on {len(cloud):,} voxels')
    tree = cKDTree(cloud)
    lin = np.zeros(len(cloud))
    direction = np.zeros((len(cloud), 3))
    lane = np.zeros((len(cloud), 3))   # direction of the widest neighbourhood
    for k in (8, 20, 64):
        for start in range(0, len(cloud), 500_000):
            check_cancel()
            part = slice(start, start + 500_000)
            line, _scatter, axis = _pca(cloud, tree, cloud[part], k)
            better = line > lin[part]
            lin[part] = np.where(better, line, lin[part])
            direction[part][better] = axis[better]
            if k == 64:
                lane[part] = axis
    linear = ((lin >= 0.8) | (voxel_seed & (lin >= 0.7))) & (np.abs(direction[:, 2]) <= 0.6)
    # Several conductors side by side (or under a shield wire) do not look linear
    # in a round neighbourhood. Test a thin cylinder along the run instead.
    for start in range(0, len(cloud), 200_000):
        check_cancel()
        part = np.arange(start, min(start + 200_000, len(cloud)))
        part = part[~linear[part] & (np.abs(lane[part, 2]) <= 0.6)]
        if not len(part) or len(cloud) < 8:
            continue
        _d, idx = tree.query(cloud[part], k=min(64, len(cloud)), workers=threads.count())
        delta = cloud[idx] - cloud[part, None, :]
        along = np.einsum('ijk,ik->ij', delta, lane[part])
        inside = np.sum(delta * delta, axis=2) - along * along <= 0.25 ** 2
        span = (np.where(inside, along, -np.inf).max(axis=1)
                - np.where(inside, along, np.inf).min(axis=1))
        thin_run = (inside.sum(axis=1) >= 6) & (span >= 2.0)
        linear[part[thin_run]] = True
        direction[part[thin_run]] = lane[part[thin_run]]
    use = np.flatnonzero(linear)
    noise = 0.07

    progress(45, 'Powerline spans: line clustering and span reconstruction')
    label = _line_chains(cloud[use], direction[use], spacing, noise)
    order = np.argsort(label, kind='stable')
    cuts = np.flatnonzero(np.diff(label[order])) + 1
    chains = []
    for group in np.split(use[order], cuts):
        if len(group) >= 6 and np.ptp(cloud[group, :2], axis=0).max() >= 2.0:
            chains.append(cloud[group])
    check_cancel()
    chains = _merge_chains(chains)
    models = []
    for chain in chains:
        check_cancel()
        if np.ptp(chain[:, :2], axis=0).max() >= 0.6 * MIN_SPAN_M:
            models.extend(_segment_spans(chain))
    seed_cloud = cloud[voxel_seed]
    seed_tree = cKDTree(seed_cloud) if len(seed_cloud) else None
    models = _spread_models(models, cloud, tree, seed_tree, linear | (lin >= 0.85))
    if not models:
        report['seconds'] = time.perf_counter() - started
        progress(100, 'Powerline spans: none validated')
        return after, report

    progress(70, f'Powerline spans: recovering points on {len(models)} curves')
    cells = _Cells(points, np.zeros(3))
    best = np.full(len(points), np.inf, np.float32)
    second = np.full(len(points), np.inf, np.float32)
    owner = np.full(len(points), -1, np.int32)
    final = []
    for number, model in enumerate(models):
        model = _grow(model, cells, points, check_cancel)
        final.append(model)
        near = cells.near(_curve_samples(model, model['smin'] - 1.0, model['smax'] + 1.0))
        if not len(near):
            continue
        index, _s, res = _supported(model, points[near], model['smin'] - 1.0, model['smax'] + 1.0)
        at = near[index]
        norm = (res / _tolerance(model)).astype(np.float32)
        better = norm < best[at]
        second[at] = np.where(better, best[at], np.minimum(second[at], norm))
        owner[at[better]] = number
        best[at[better]] = norm[better]
    # Individual membership: two curves of the same span closer than the margin
    # still mean "a conductor", so only the class is needed here.
    accepted = np.flatnonzero(owner >= 0)
    global_rows = rows[accepted]
    take = writable[global_rows] & (after[global_rows] != wire_class) \
        & (np.isin(before[global_rows], list(eligible_classes)) | seeds[global_rows])
    result = after.copy()
    result[global_rows[take]] = wire_class

    points_per = np.bincount(owner[accepted], minlength=len(final))
    for number, model in enumerate(final):
        mid = 0.5 * (model['smin'] + model['smax'])
        centre = model['origin'] + mid * model['axis']
        report['items'].append(dict(
            type='catenary' if model['catenary'] is not None else 'quadratic',
            span_m=float(model['smax'] - model['smin']), rms_m=model['rms'],
            tolerance_m=_tolerance(model), points=int(points_per[number]),
            seeded=model['seeded'],
            centre=[float(centre[0] + origin[0]), float(centre[1] + origin[1]),
                    float(_height(model, mid) + origin[2])]))
    report.update(spans=len(final), catenary=sum(m['catenary'] is not None for m in final),
                  new_spans=sum(m['seeded'] < 0.3 for m in final),
                  recovered=int(take.sum()), changed=int(take.sum()),
                  rmse_m=float(np.sqrt(np.mean([m['rms'] ** 2 for m in final]))),
                  seconds=time.perf_counter() - started)
    progress(100, f'Powerline spans: {len(final)} curves, {report["recovered"]:,} points recovered')
    return result, report


def refine_conductors(xyz, before, after, *, wire_class, eligible_classes, seed_mask=None,
                      progress=lambda p, t: None, **options):
    """Repeat the pass until no further conductor point is recovered.

    Recovered points are evidence for neighbouring fragments, so iterating to a
    fixed point also makes a repeated run give the same result.
    """
    started = time.perf_counter()
    result, total, report = after, None, {}
    cache = {}
    for number in range(MAX_PASSES):
        step = lambda p, t: progress((number + p / 100.0) * 100.0 / MAX_PASSES, t)
        result, found = _one_pass(xyz, before, result, wire_class=wire_class,
                                  eligible_classes=eligible_classes, seed_mask=seed_mask,
                                  progress=step, cache=cache, **options)
        if total is None:
            total = found['recovered']
            report = found
        else:
            total += found['recovered']
            if found.get('items'):
                report = found
        if found['recovered'] < 20:
            break
    report.update(recovered=total, changed=total, passes=number + 1,
                  seconds=time.perf_counter() - started)
    progress(100, f'Powerline spans: {report.get("spans", 0)} curves, {total:,} points recovered')
    return result, report
