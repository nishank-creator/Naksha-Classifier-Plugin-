"""Adaptive multi-plane building completion.

Runs after the building pass, its outline refinement and the
vegetation bands, none of which it replaces. Deterministic geometry only:
sparse top-surface grid, multi-scale PCA normals, smooth multi-plane
segmentation with Total Least Squares fitting, a roof adjacency graph that
makes one building out of adjoining facets, and point-to-surface recovery.

A point becomes building only when it lies on a validated roof surface; being
inside a footprint is never enough. Coordinates are not touched.

Why the base pass stays incomplete on dense data (measured): its score
1 - rms / (2 * Z tolerance) needs rms <= 0.08 m at the Normal rule, its
minimum area applies to each facet, and 3 m seed cells mixing two slopes,
walls or canopy never form a plane.
"""
import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import native_kernels as _native
from .ascr import _Cells
from .tower_refine import _height_above_ground, _voxelize
from . import threads

MIN_CANDIDATE_HAG_M = 1.8
MIN_UNSEEDED_HAG_M = 2.2
CELL_M = 1.0
EDGE_STEPS = 32
# Up to this distance from the validated surface the edge closure continues on
# the plane alone (eaves, gutters). Farther out a point must also sit in a thin,
# flat neighbourhood: passing the plane on without that condition flooded tree
# crowns beside roofs.
EDGE_REACH_M = 1.0


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_BUILDING_COMPLETE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _normals(voxels, tree, k):
    """Smallest principal axis, thickness and planarity ratio per voxel."""
    n = len(voxels)
    k = min(k, n)
    normal = np.empty((n, 3))
    thick = np.empty(n)
    flat = np.empty(n)
    for start in range(0, n, 400_000):
        query = voxels[start:start + 400_000]
        _d, idx = tree.query(query, k=k, workers=threads.count())
        idx = np.ascontiguousarray(idx.reshape(len(query), -1), dtype=np.int32)
        found = _native.pca_batch(voxels, idx, roof=True)
        if found is None:
            raise RuntimeError('native PCA unavailable')
        values, axis = found
        stop = start + len(query)
        normal[start:stop] = axis
        thick[start:stop] = np.sqrt(np.maximum(values[:, 0], 0.0))
        flat[start:stop] = values[:, 1] / np.maximum(values[:, 0], 1e-10)
    normal[normal[:, 2] < 0] *= -1.0
    return normal, thick, flat


def _cells(xy, origin, size=CELL_M):
    ij = np.floor((xy - origin) / size).astype(np.int64) + 2
    return (ij[:, 0] << 31) | ij[:, 1]


_AROUND = [(i << 31) + j for i in (-1, 0, 1) for j in (-1, 0, 1)]


def _surface_patches(voxels, normal, tree, voxel, band):
    """Connected smooth surfaces: neighbours agree in normal and offset."""
    n = len(voxels)
    dist, idx = tree.query(voxels, k=min(10, n), workers=threads.count(), distance_upper_bound=2.6 * voxel)
    a = np.repeat(np.arange(n), idx.shape[1])
    b = idx.ravel()
    ok = (b < n) & (a < b)
    a, b = a[ok], b[ok]
    delta = voxels[b] - voxels[a]
    ok = ((np.abs(np.einsum('ij,ij->i', normal[a], normal[b])) >= np.cos(np.radians(12.0)))
          & (np.abs(np.einsum('ij,ij->i', delta, normal[a])) <= band)
          & (np.abs(np.einsum('ij,ij->i', delta, normal[b])) <= band))
    graph = coo_matrix((np.ones(ok.sum(), np.int8), (a[ok], b[ok])), shape=(n, n))
    _count, label = connected_components(graph, directed=False)
    return label


def _adjacency(voxels, label, reach):
    """Pairs of patches that touch with continuous height (ridge, valley, step <= 0.6 m)."""
    n = len(voxels)
    tree = cKDTree(voxels)
    _d, idx = tree.query(voxels, k=min(14, n), workers=threads.count(), distance_upper_bound=reach)
    a = np.repeat(np.arange(n), idx.shape[1])
    b = idx.ravel()
    ok = b < n
    a, b = a[ok], b[ok]
    ok = (label[a] != label[b]) & (np.abs(voxels[a, 2] - voxels[b, 2]) <= 0.6)
    pairs = np.column_stack([label[a[ok]], label[b[ok]]])
    if not len(pairs):
        return pairs
    pairs.sort(axis=1)
    pairs, touching = np.unique(pairs, axis=0, return_counts=True)
    return pairs[touching >= 3]


def complete_buildings(xyz, before, after, *, building, eligible_classes, writable=None,
                       ground_class, min_area_m2=20.0, z_tolerance_m=0.2,
                       return_number=None, number_of_returns=None,
                       check_cancel=lambda: None, progress=lambda p, t: None):
    """Return (classes, report). Adds `building` on validated roof surfaces."""
    started = time.perf_counter()
    report = dict(buildings=0, new_buildings=0, patches=0, added=0, changed=0,
                  coordinates_modified=False)
    if not _native.available():
        report['skipped'] = 'native refinement DLL unavailable: ' + _native.info()['error']
        return after, report
    xyz = np.asarray(xyz, dtype=float)
    after = np.asarray(after)
    writable = np.ones(len(before), bool) if writable is None else np.asarray(writable, bool)
    finite = np.isfinite(xyz).all(axis=1)
    eligible = np.isin(before, list(eligible_classes)) | (after == building)
    eligible &= finite & (after != ground_class) & (before != ground_class)
    rows = np.flatnonzero(eligible)
    if len(rows) < 200:
        report['seconds'] = time.perf_counter() - started
        return after, report
    progress(3, 'Buildings: height above ground')
    ground_rows = np.flatnonzero(finite & ((after == ground_class) | (before == ground_class)))
    hag = _height_above_ground(xyz, rows, ground_rows, cell=2.0)
    high = hag >= MIN_CANDIDATE_HAG_M
    rows, hag = rows[high], hag[high]
    if len(rows) < 200:
        report['seconds'] = time.perf_counter() - started
        return after, report
    origin = xyz[rows].min(axis=0)
    multi = None
    if number_of_returns is not None and len(number_of_returns) == len(before):
        multi = np.asarray(number_of_returns)

    progress(10, 'Buildings: opaque top-surface cells')
    keys = _cells(xyz[rows, :2], origin[:2])
    cell_keys, cell_of = np.unique(keys, return_inverse=True)
    cell_of = cell_of.reshape(-1)
    top = np.full(len(cell_keys), -np.inf)
    np.maximum.at(top, cell_of, xyz[rows, 2])
    # A roof is opaque: hardly any return of the cell lies well below its top.
    # Ground returns count too, which is what exposes tree crowns.
    total = np.zeros(len(cell_keys))
    below = np.zeros(len(cell_keys))
    every = np.flatnonzero(finite)
    for start in range(0, len(every), 4_000_000):
        check_cancel()
        part = every[start:start + 4_000_000]
        key = _cells(xyz[part, :2], origin[:2])
        at = np.minimum(np.searchsorted(cell_keys, key), len(cell_keys) - 1)
        match = cell_keys[at] == key
        at, part = at[match], part[match]
        total += np.bincount(at, minlength=len(cell_keys))
        below += np.bincount(at[xyz[part, 2] < top[at] - 1.2], minlength=len(cell_keys))
    solid = below <= 0.2 * np.maximum(total, 1)
    surface = rows[solid[cell_of] & (xyz[rows, 2] >= top[cell_of] - 1.2)]
    if len(surface) < 100:
        report['seconds'] = time.perf_counter() - started
        return after, report
    check_cancel()

    progress(25, 'Buildings: multi-scale PCA normals')
    points = xyz[surface] - origin
    sample = points[::max(1, len(points) // 2000)]
    d, _ = cKDTree(points[::max(1, len(points) // 2_000_000)]).query(sample, k=2, workers=threads.count())
    spacing = float(np.clip(np.median(d[:, 1]), 0.03, 1.5))
    voxel = float(np.clip(3.0 * spacing, 0.3, 0.9))
    voxels, inverse = _voxelize(points, voxel)
    tree = cKDTree(voxels)
    normal, thick, flat = _normals(voxels, tree, 14)
    normal2, thick2, flat2 = _normals(voxels, tree, 36)
    wider = flat2 > flat
    normal[wider], thick[wider], flat[wider] = normal2[wider], thick2[wider], flat2[wider]
    noise = float(np.median(thick[flat >= 8.0])) if np.any(flat >= 8.0) else 0.05
    noise = float(np.clip(noise, 0.02, 0.12))
    band = float(np.clip(2.5 * noise, 0.10, max(z_tolerance_m, 0.10)))
    planar = (thick <= band) & (flat >= 4.0) & (normal[:, 2] >= 0.3)
    use = np.flatnonzero(planar)
    if len(use) < 30:
        report['seconds'] = time.perf_counter() - started
        return after, report
    check_cancel()

    progress(45, 'Buildings: multi-plane segmentation and roof adjacency graph')
    plane_voxels, plane_normal = voxels[use], normal[use]
    label = _surface_patches(plane_voxels, plane_normal, cKDTree(plane_voxels), voxel, 1.3 * band)
    count = int(label.max()) + 1
    footprint = _cells(plane_voxels[:, :2], np.zeros(2), 0.5)
    pairs = np.unique(np.column_stack([label, footprint]), axis=0)
    area = np.bincount(pairs[:, 0], minlength=count) * 0.25
    keep = area >= 3.0
    kept = np.flatnonzero(keep[label])
    if not len(kept):
        report['seconds'] = time.perf_counter() - started
        return after, report
    plane_voxels, plane_normal, label = plane_voxels[kept], plane_normal[kept], label[kept]
    footprint = footprint[kept]
    ids, label = np.unique(label, return_inverse=True)
    label = label.reshape(-1)
    patch_area = area[ids]
    n_patch = len(ids)

    # Roof adjacency graph -> building objects.
    edges = _adjacency(plane_voxels, label, max(1.4, 3.0 * voxel))
    graph = coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])),
                       shape=(n_patch, n_patch)) if len(edges) else coo_matrix((n_patch, n_patch))
    n_object, object_of = connected_components(graph, directed=False)

    # Evidence per patch: existing building points, height, pulse penetration.
    at_surface = inverse.reshape(-1)
    voxel_patch = np.full(len(voxels), -1, np.int64)
    voxel_patch[use[kept]] = label
    point_patch = voxel_patch[at_surface]
    on = point_patch >= 0
    patch_points = np.bincount(point_patch[on], minlength=n_patch)
    seeded_points = np.bincount(point_patch[on & (after[surface] == building)], minlength=n_patch)
    multi_fraction = np.zeros(n_patch)
    if multi is not None:
        hits = np.bincount(point_patch[on & (multi[surface] > 1)], minlength=n_patch)
        multi_fraction = hits / np.maximum(patch_points, 1)
    surface_hag = np.zeros(len(before), np.float32)
    surface_hag[rows] = hag
    patch_hag = np.bincount(point_patch[on], weights=surface_hag[surface[on]], minlength=n_patch) \
        / np.maximum(patch_points, 1)
    residual = np.zeros(n_patch)
    for patch in range(n_patch):
        member = plane_voxels[label == patch]
        centred = member - member.mean(axis=0)
        values = np.linalg.eigvalsh(centred.T @ centred / len(member))
        residual[patch] = np.sqrt(max(values[0], 0.0))

    # Planar share of each object's solid top surface (foliage is patchy).
    object_cells = np.unique(np.column_stack([object_of[label], footprint]), axis=0)
    all_cells = np.unique(_cells(voxels[:, :2], np.zeros(2), 0.5))
    accept = np.zeros(n_patch, bool)
    new_objects = seeded_objects = 0
    for obj in range(n_object):
        member = np.flatnonzero(object_of == obj)
        total_area = patch_area[member].sum()
        points_here = patch_points[member].sum()
        if not points_here:
            continue
        seeded = seeded_points[member].sum() >= max(20, 0.03 * points_here)
        if seeded:
            good = member[(multi_fraction[member] <= 0.45) | (seeded_points[member] >= 0.3 * patch_points[member])]
            if len(good):
                accept[good] = True
                seeded_objects += 1
            continue
        weight = patch_points[member] / points_here
        here = object_cells[object_cells[:, 0] == obj, 1]
        ring = np.unique(np.concatenate([here + o for o in _AROUND]))
        surrounding = np.intersect1d(ring, all_cells, assume_unique=True)
        planar_share = len(here) / max(len(np.union1d(here, surrounding)), 1)
        if (total_area >= min_area_m2 and patch_area[member].max() >= max(12.0, 0.6 * min_area_m2)
                and float(weight @ residual[member]) <= (1.0 if multi is not None else max(0.25, 2.0 * band))
                and float(weight @ multi_fraction[member]) <= 0.2
                and float(weight @ patch_hag[member]) >= MIN_UNSEEDED_HAG_M
                and planar_share >= 0.45):
            accept[member] = True
            new_objects += 1
    if not accept.any():
        report['seconds'] = time.perf_counter() - started
        return after, report
    check_cancel()

    progress(70, 'Buildings: recovering points on validated roof surfaces')
    chosen = accept[label]
    roof, roof_normal = plane_voxels[chosen], plane_normal[chosen]
    tolerance = float(np.clip(3.0 * noise + 0.03, 0.12, max(z_tolerance_m, 0.12)))
    result = after.copy()

    # Seeded planar region growing. All elevated returns around the validated
    # roofs (not only the opaque tops) are considered, so eaves, lower wings and
    # roof parts under branches can join - but only along a continuous planar
    # surface with agreeing normals.
    local_all = xyz[rows] - origin
    cells = _Cells(local_all, np.zeros(3), 4.0)
    near = cells.near(roof)
    near = near[np.argsort(near, kind='stable')]
    check_cancel()
    dense, dense_of = _voxelize(local_all[near], voxel)
    dense_tree = cKDTree(dense)
    dn, dt, df = _normals(dense, dense_tree, 14)
    dn2, dt2, df2 = _normals(dense, dense_tree, 36)
    wider = df2 > df
    dn[wider], dt[wider], df[wider] = dn2[wider], dt2[wider], df2[wider]
    flat_voxels = np.flatnonzero((dt <= band) & (df >= 4.0) & (dn[:, 2] >= 0.3))
    check_cancel()
    grown, grown_normal = roof, roof_normal
    if len(flat_voxels):
        surface_of = _surface_patches(dense[flat_voxels], dn[flat_voxels],
                                      cKDTree(dense[flat_voxels]), voxel, 1.3 * band)
        roof_tree = cKDTree(roof)
        d, at = roof_tree.query(dense[flat_voxels], k=1, workers=threads.count())
        touches = ((d <= voxel) & (np.abs(np.einsum('ij,ij->i', dn[flat_voxels], roof_normal[np.minimum(at, len(roof) - 1)]))
                                   >= np.cos(np.radians(15.0))))
        seeded_surface = np.bincount(surface_of[touches], minlength=int(surface_of.max()) + 1) >= 3
        joined = flat_voxels[seeded_surface[surface_of]]
        grown = np.vstack([roof, dense[joined]])
        grown_normal = np.vstack([roof_normal, dn[joined]])
    # Point recovery, then a bounded edge closure: eaves and gutters have no
    # planar neighbourhood of their own, so a few short steps continue the
    # surface. The step count bounds how far a surface can ever drift.
    sheet = ((dt <= band) & (df >= 4.0))[np.asarray(dense_of).reshape(-1)]
    done = np.zeros(len(near), bool)
    pending = near
    front, front_normal = grown, grown_normal
    anchor = grown                     # validated surface point behind each front point
    accepted = []
    for step in range(1 + EDGE_STEPS):
        check_cancel()
        front_tree = cKDTree(front)
        reach = (2.0 * voxel + 0.4) if step == 0 else (voxel + 0.2)
        candidates = np.flatnonzero(~done)
        if step:
            candidates = candidates[np.isin(near[candidates], cells.near(front), assume_unique=True)]
        fresh, fresh_normal, fresh_anchor = [], [], []
        for start in range(0, len(candidates), 1_000_000):
            check_cancel()
            chunk = candidates[start:start + 1_000_000]
            part, local = rows[near[chunk]], local_all[near[chunk]]
            d, idx = front_tree.query(local, k=min(6, len(front)), workers=threads.count(),
                                      distance_upper_bound=reach)
            d = d.reshape(len(part), -1)
            idx = np.minimum(idx.reshape(len(part), -1), len(front) - 1)
            # Residual against the validated surface itself, never against an
            # accepted point, so the accepted thickness cannot accumulate.
            off = np.abs(np.einsum('ijk,ijk->ij', local[:, None, :] - (front[idx] if step else anchor[idx]), front_normal[idx]))
            good = np.isfinite(d) & (off <= tolerance)
            if step:
                # Past the eaves distance only a point whose own neighbourhood
                # is a thin sheet may continue the surface: a tree crown is not.
                gap = local[:, None, :2] - anchor[idx, :2]
                good &= ((np.einsum('ijk,ijk->ij', gap, gap) <= EDGE_REACH_M ** 2)
                         | (sheet[chunk][:, None] & (np.abs(np.einsum('ijk,ijk->ij', local[:, None, :] - front[idx], front_normal[idx])) <= tolerance)))
            fits = good.any(axis=1)
            if multi is not None and return_number is not None:
                # An early return of a multi-return pulse passed through something.
                early = np.asarray(return_number)[part] < multi[part]
                fits &= ~(early & ((d[:, 0] > 0.75 * voxel) | (step > 0)))
            elif multi is not None and step:
                fits &= multi[part] <= 1
            if not fits.any():
                continue
            best = idx[np.arange(len(part)), np.argmax(good, axis=1)]
            done[chunk[fits]] = True
            accepted.append(part[fits])
            fresh.append(local[fits])
            fresh_normal.append(front_normal[best[fits]])
            fresh_anchor.append(anchor[best[fits]])
        if not fresh:
            break
        fresh, fresh_normal = np.vstack(fresh), np.vstack(fresh_normal)
        front, front_of = _voxelize(fresh, voxel)
        first = np.zeros(len(front), np.int64)
        first[front_of] = np.arange(len(fresh))
        front_normal = fresh_normal[first]
        anchor = np.vstack(fresh_anchor)[first]
    accepted = np.concatenate(accepted) if accepted else np.empty(0, np.int64)
    take = accepted[writable[accepted] & (after[accepted] != building)
                    & np.isin(before[accepted], list(eligible_classes))]
    result[take] = building
    report.update(buildings=seeded_objects + new_objects, new_buildings=new_objects,
                  patches=int(accept.sum()), edges=int(len(edges)), added=int(len(take)),
                  changed=int(len(take)), noise_m=noise, tolerance_m=tolerance,
                  voxel_m=voxel, spacing_m=spacing, seconds=time.perf_counter() - started)
    progress(100, f'Buildings: {report["buildings"]} completed, {len(take):,} points added')
    return result, report
