"""Automatic post-classification geometric refinement for poles and powerlines.

This stage runs after the Wires and Poles passes. It never
changes those passes. Refinement uses only geometric and statistical methods:
sparse occupancy grids, multi-scale PCA, vertical slices, RANSAC, Total Least
Squares, adaptive cylinder/cross-section fitting, Spatial Line Clustering,
transverse profile clustering, quadratic RANSAC, robust nonlinear catenary
least squares, directional region growing and graph connectivity.

The existing XYZ coordinates and point attributes are not changed. Only class
indices that pass a geometric validation are changed; uncertain points stay in
their current class. Unsupported gaps are never filled with artificial points.
"""
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from . import threads

try:
    from . import native_kernels as _native
except Exception:
    try:
        import native_kernels as _native
    except Exception:
        _native = None


def _worker_count():
    return threads.count()

def _mad_sigma(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0.0
    med = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - med)))


def _unit(vector, fallback=None):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        if fallback is None:
            return np.array([1.0, 0.0, 0.0], dtype=float)
        vector = np.asarray(fallback, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            return np.array([1.0, 0.0, 0.0], dtype=float)
    return vector / norm


def _perp_basis(direction):
    d = _unit(direction)
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    u = _unit(np.cross(d, ref))
    v = _unit(np.cross(d, u))
    return u, v


def _fit_line_tls(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return None
    origin = points.mean(axis=0)
    centered = points - origin
    cov = centered.T @ centered
    try:
        vals, vecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None
    direction = _unit(vecs[:, -1])
    if abs(direction[2]) < 0.2:
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
    elif direction[2] < 0:
        direction = -direction
    return dict(origin=origin, direction=direction)


def _ransac_line(points, tolerance, rng, max_iters=80):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 2:
        return None
    tol = max(float(tolerance), 1e-4)
    iters = min(max_iters, max(12, n * (n - 1) // 2))
    if _native is not None:
        seed = int(rng.integers(1, 2 ** 62))
        native = _native.ransac_line(points, tol, iters, seed)
        if native is not None:
            origin, direction, _count = native
            rel = points - origin
            proj = rel @ direction
            perp = rel - proj[:, None] * direction
            mask = np.linalg.norm(perp, axis=1) <= tol
            if int(mask.sum()) >= 2:
                return dict(origin=origin, direction=direction, inliers=mask)
    if n == 2:
        fit = _fit_line_tls(points)
        if fit is None:
            return None
        fit['inliers'] = np.ones(n, dtype=bool)
        return fit
    best_mask = None
    best_count = -1
    best_cost = np.inf
    for _ in range(iters):
        i, j = rng.choice(n, size=2, replace=False)
        direction = points[j] - points[i]
        length = float(np.linalg.norm(direction))
        if length <= 1e-9:
            continue
        direction = direction / length
        delta = points - points[i]
        proj = delta @ direction
        perp = delta - proj[:, None] * direction
        dist = np.linalg.norm(perp, axis=1)
        mask = dist <= tol
        count = int(mask.sum())
        cost = float(np.minimum(dist, tol * 4.0).mean())
        if count > best_count or (count == best_count and cost < best_cost):
            best_count = count
            best_cost = cost
            best_mask = mask
    if best_mask is None or best_count < 2:
        fit = _fit_line_tls(points)
        if fit is None:
            return None
        fit['inliers'] = np.ones(n, dtype=bool)
        return fit
    fit = _fit_line_tls(points[best_mask])
    if fit is None:
        return None
    fit['inliers'] = best_mask
    return fit


def _knn_queries(tree, query, k):
    n = len(tree.data)
    if n == 0 or not len(query):
        return None
    kk = max(1, min(int(k), n))
    dist, idx = tree.query(query, k=kk, workers=_worker_count())
    if kk == 1:
        dist = np.asarray(dist).reshape(-1, 1)
        idx = np.asarray(idx).reshape(-1, 1)
    else:
        dist = np.asarray(dist)
        idx = np.asarray(idx)
    return dist, idx


def _empty_pca(n):
    return dict(
        direction=np.tile(np.array([0.0, 0.0, 1.0]), (n, 1)),
        linearity=np.zeros(n), scattering=np.ones(n),
        verticality=np.zeros(n), planarity=np.zeros(n),
        eigenvalues=np.zeros((n, 3)),
    )


def _pca_from_indices(xyz, idx):
    """Local PCA features from precomputed nearest-neighbour indices."""
    idx = np.asarray(idx)
    n = idx.shape[0] if idx.ndim == 2 else 0
    result = _empty_pca(n)
    if not n or idx.ndim != 2 or idx.shape[1] < 3:
        return result
    kk = idx.shape[1]
    native = _native.pca_batch(xyz, idx) if _native is not None else None
    if native is not None:
        vals, direction = native
    else:
        coords = np.asarray(xyz)[idx]
        center = coords.mean(axis=1, keepdims=True)
        centered = coords - center
        cov = np.einsum('nki,nkj->nij', centered, centered) / float(kk)
        try:
            vals, vecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            return result
        direction = vecs[:, :, 2]
    vals = np.maximum(vals, 0.0)
    l3 = vals[:, 2]
    l2 = vals[:, 1]
    l1 = vals[:, 0]
    denom = np.maximum(l3, 1e-12)
    result['eigenvalues'] = vals
    result['direction'] = direction
    result['linearity'] = np.clip((l3 - l2) / denom, 0.0, 1.0)
    result['planarity'] = np.clip((l2 - l1) / denom, 0.0, 1.0)
    result['scattering'] = np.clip(l1 / denom, 0.0, 1.0)
    result['verticality'] = np.abs(direction[:, 2])
    return result


def _pca_from_tree(tree, query, k=12):
    """Multi-scale local PCA features for each query point."""
    query = np.asarray(query, dtype=float)
    n = len(query)
    if not n:
        return _empty_pca(n)
    kk = max(1, min(int(k), len(tree.data)))
    if kk < 3:
        return _empty_pca(n)
    _dist, idx = _knn_queries(tree, query, kk)
    return _pca_from_indices(tree.data, idx)


def _pca_multiscale(tree, query, k_small=8, k_large=20):
    """Multi-scale PCA with one spatial query for both neighbourhood radii."""
    query = np.asarray(query, dtype=float)
    n = len(query)
    data_n = len(tree.data)
    if not n or data_n < 3:
        empty = _empty_pca(n)
        return dict(
            linearity=empty['linearity'], planarity=empty['planarity'],
            scattering=empty['scattering'], verticality=empty['verticality'],
            direction_small=empty['direction'], direction_large=empty['direction'],
            eigenvalues_small=empty['eigenvalues'], eigenvalues_large=empty['eigenvalues'],
        )
    kk_large = max(3, min(int(k_large), data_n))
    _dist, idx = _knn_queries(tree, query, kk_large)
    ks = min(int(k_small), kk_large)
    small = (_pca_from_indices(tree.data, np.ascontiguousarray(idx[:, :ks]))
             if ks >= 3 else _empty_pca(n))
    large = _pca_from_indices(tree.data, idx)
    merged = {}
    for key in ('linearity', 'planarity', 'scattering', 'verticality'):
        merged[key] = 0.5 * (small[key] + large[key])
    merged['direction_small'] = small['direction']
    merged['direction_large'] = large['direction']
    merged['eigenvalues_small'] = small['eigenvalues']
    merged['eigenvalues_large'] = large['eigenvalues']
    return merged


def estimate_refinement_parameters(structure_xyz, candidate_xyz=None):
    """Automatic parameters from local spacing, density and measurement noise."""
    pts = np.asarray(structure_xyz, dtype=float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 2:
        spacing = 0.25
        noise = 0.03
        density = 1.0 / max(spacing * spacing, 1e-6)
    else:
        sample = pts
        if len(sample) > 8000:
            step = max(1, len(sample) // 8000)
            sample = sample[::step]
        tree = cKDTree(sample)
        k = max(2, min(4, len(sample)))
        dist, _idx = _knn_queries(tree, sample, k)
        nn = dist[:, 1][np.isfinite(dist[:, 1])]
        if len(nn):
            spacing = float(np.clip(np.median(nn), 0.02, 20.0))
        else:
            spacing = 0.25
        noise_sample = sample
        if len(noise_sample) > 3000:
            noise_sample = noise_sample[::max(1, len(noise_sample) // 3000)]
        ntree = cKDTree(pts)
        pca = _pca_from_tree(ntree, noise_sample, k=min(8, max(3, len(pts))))
        eig = pca['eigenvalues']
        if len(eig) and eig.size:
            local_noise = np.sqrt(np.maximum(eig[:, 0], 0.0))
            noise = float(np.clip(np.median(local_noise), 0.005, 0.5))
            if not np.isfinite(noise) or noise <= 0:
                noise = 0.03
        else:
            noise = 0.03
        density = 1.0 / max(spacing * spacing, 1e-6)
    params = dict(
        point_count=int(len(pts)),
        point_spacing_m=float(spacing),
        local_density_pts_per_m2=float(density),
        noise_sigma_m=float(noise),
        grid_cell_m=float(np.clip(2.5 * spacing, 0.15, 3.0)),
        pcgrid_cell_m=float(np.clip(4.0 * spacing, 0.30, 4.0)),
        neighborhood_radius_m=float(np.clip(4.0 * spacing, 0.60, 8.0)),
        vertical_slice_m=float(np.clip(2.0 * spacing, 0.15, 1.0)),
        pole_group_radius_m=float(np.clip(2.5 * spacing, 0.35, 1.2)),
        axis_tolerance_m=float(np.clip(max(3.0 * noise, spacing, 0.08), 0.08, 0.5)),
        fit_tolerance_m=float(np.clip(max(3.0 * noise, 0.08), 0.08, 0.5)),
        cluster_radius_m=float(np.clip(4.0 * spacing, 0.80, 4.0)),
        connectivity_distance_m=float(np.clip(8.0 * spacing, 1.5, 12.0)),
        grow_radius_m=float(np.clip(3.0 * spacing + 2.0 * np.clip(max(3.0 * noise, 0.08), 0.08, 0.5), 0.50, 4.0)),
        min_span_m=float(np.clip(12.0 * spacing, 2.0, 20.0)),
        angular_consistency_deg=35.0,
        tangent_consistency_deg=35.0,
        transverse_gap_m=float(max(5.0 * noise, 0.30)),
        ransac_iterations=80,
    )
    return params


# ---------------------------------------------------------------------------
# Pole refinement geometry
# ---------------------------------------------------------------------------
def _polar_occupancy(pts, cell, slice_thickness):
    """Sparse vertical occupancy grid: XY cell x vertical slice counts."""
    pts = np.asarray(pts, dtype=float)
    if not len(pts):
        return dict(keys=np.empty(0, np.int64), counts=np.empty(0, np.int64),
                    occupancy=0.0, gaps=0, cell=cell, slice=slice_thickness,
                    xy_cells=0, slice_counts=np.empty(0, np.int64))
    origin = pts[:, :2].min(axis=0)
    ix = np.floor((pts[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - origin[1]) / cell).astype(np.int64)
    zmin = float(pts[:, 2].min())
    iz = np.floor((pts[:, 2] - zmin) / slice_thickness).astype(np.int64)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    stride = max(ny * max(int(iz.max()) + 1, 1), 1)
    key = ix * stride + iy * max(int(iz.max()) + 1, 1) + iz
    uniq, counts = np.unique(key, return_counts=True)
    slice_counts = np.bincount(iz, minlength=int(iz.max()) + 1)
    occupied_slices = int(np.count_nonzero(slice_counts))
    total_slices = int(len(slice_counts))
    gaps = 0
    if occupied_slices >= 2:
        occ_idx = np.flatnonzero(slice_counts > 0)
        gaps = int(np.count_nonzero(np.diff(occ_idx) > 1))
    occupancy = float(occupied_slices / max(total_slices, 1))
    return dict(keys=uniq, counts=counts, occupancy=occupancy, gaps=gaps,
                cell=float(cell), slice=float(slice_thickness), xy_cells=int(len(uniq)),
                slice_counts=slice_counts, origin=origin, ix=ix, iy=iy, iz=iz,
                nx=nx, ny=ny, nz=total_slices, zmin=zmin)


def _vertical_slices(pts, thickness):
    pts = np.asarray(pts, dtype=float)
    if not len(pts):
        return dict(centers=np.empty((0, 3)), counts=np.empty(0, np.int64),
                    occupied=np.empty(0, np.int64), zmin=0.0, max_index=-1)
    z = pts[:, 2]
    zmin = float(z.min())
    idx = np.floor((z - zmin) / thickness).astype(np.int64)
    max_index = int(idx.max())
    counts = np.bincount(idx, minlength=max_index + 1)
    occupied = np.flatnonzero(counts > 0)
    sx = np.bincount(idx, weights=pts[:, 0], minlength=max_index + 1)
    sy = np.bincount(idx, weights=pts[:, 1], minlength=max_index + 1)
    sz = np.bincount(idx, weights=pts[:, 2], minlength=max_index + 1)
    denom = np.maximum(counts[occupied], 1)
    centers = np.column_stack([sx[occupied] / denom,
                               sy[occupied] / denom,
                               sz[occupied] / denom])
    return dict(centers=centers, counts=counts, occupied=occupied,
                zmin=zmin, max_index=max_index)


def _fit_pole_model(pts, params, rng):
    pts = np.asarray(pts, dtype=float)
    noise = float(params['noise_sigma_m'])
    slice_thickness = float(params['vertical_slice_m'])
    axis_tol = float(params['axis_tolerance_m'])
    if len(pts) < 4:
        return None
    slices = _vertical_slices(pts, slice_thickness)
    if len(slices['centers']) < 2:
        return None
    axis_fit = _ransac_line(slices['centers'], max(2.0 * noise, 0.05), rng)
    if axis_fit is None:
        return None
    # Refine the axis on shaft slices (exclude crossarm-biased top slices).
    rel = pts - axis_fit['origin']
    t = rel @ axis_fit['direction']
    radial = np.linalg.norm(rel - t[:, None] * axis_fit['direction'], axis=1)
    height0 = float(t.max() - t.min())
    lower = t <= t.min() + 0.75 * max(height0, 1e-6)
    init_r = float(np.median(radial[lower])) if np.any(lower) else float(np.median(radial))
    init_r = max(init_r, 0.01)
    shaft_mask = radial <= max(2.2 * init_r, init_r + 3.0 * noise, 0.08)
    if int(shaft_mask.sum()) >= 4:
        shaft_slices = _vertical_slices(pts[shaft_mask], slice_thickness)
        if len(shaft_slices['centers']) >= 3:
            refined = _ransac_line(shaft_slices['centers'], max(2.0 * noise, 0.04), rng)
            if refined is not None:
                axis_fit = refined
    origin = axis_fit['origin']
    direction = _unit(axis_fit['direction'])
    if direction[2] < 0:
        direction = -direction
    verticality = float(abs(direction[2]))
    if verticality < 0.35:
        return None
    rel = pts - origin
    t = rel @ direction
    perp = rel - t[:, None] * direction
    radial = np.linalg.norm(perp, axis=1)
    tmin, tmax = float(t.min()), float(t.max())
    height = tmax - tmin
    if height < max(0.35, 1.5 * slice_thickness):
        return None
    lower = t <= tmin + 0.72 * height
    shaft_r0 = float(np.median(radial[lower])) if np.any(lower) else float(np.median(radial))
    shaft_r0 = max(shaft_r0, 0.01)
    shaft_mask = radial <= max(2.0 * shaft_r0, shaft_r0 + 3.0 * noise, 0.08)
    if int(shaft_mask.sum()) < 4:
        shaft_mask = radial <= np.percentile(radial, 70.0) + 1e-9
    shaft = pts[shaft_mask]
    if len(shaft) < 3:
        return None
    # Cross-section fitting in the plane perpendicular to the pole axis.
    u, v = _perp_basis(direction)
    rel_s = shaft - origin
    pu = rel_s @ u
    pv = rel_s @ v
    xy2 = np.column_stack([pu, pv])
    center2 = xy2.mean(axis=0)
    c2 = xy2 - center2
    cov2 = c2.T @ c2 / max(len(c2), 1)
    try:
        vals2, vecs2 = np.linalg.eigh(cov2)
    except np.linalg.LinAlgError:
        vals2 = np.array([1.0, 1.0])
        vecs2 = np.eye(2)
    proj2 = c2 @ vecs2
    lo = np.percentile(proj2, 5.0, axis=0)
    hi = np.percentile(proj2, 95.0, axis=0)
    extents = np.maximum(hi - lo, 1e-4)
    aspect = float(np.min(extents) / max(np.max(extents), 1e-9))
    shape = 'rectangular' if aspect < 0.72 else 'circular'
    half_u = float(extents[1] * 0.5)
    half_v = float(extents[0] * 0.5)
    # Algebraic circle fit when angular coverage is sufficient.
    angles = np.mod(np.arctan2(pv, pu), 2.0 * np.pi)
    bins = np.unique(np.floor(angles / (np.pi / 6.0)).astype(int))
    angular_coverage = float(len(bins) / 12.0)
    circle_radius = float(np.median(np.linalg.norm(xy2, axis=1)))
    circle_center = np.array([0.0, 0.0])
    cylinder_ok = False
    if angular_coverage >= 0.40 and len(shaft) >= 5:
        design = np.column_stack([2.0 * xy2[:, 0], 2.0 * xy2[:, 1],
                                  np.ones(len(xy2))])
        rhs = (xy2 ** 2).sum(axis=1)
        try:
            sol, *_ = np.linalg.lstsq(design, rhs, rcond=None)
            cu, cv = float(sol[0]), float(sol[1])
            r2 = float(sol[2]) + cu * cu + cv * cv
            if np.isfinite(r2) and r2 > 1e-6:
                rf = float(np.sqrt(r2))
                if 0.01 <= rf <= max(float(extents.max()) * 2.0, 0.05):
                    circle_radius = rf
                    circle_center = np.array([cu, cv])
                    cylinder_ok = True
        except np.linalg.LinAlgError:
            pass
    if shape == 'circular':
        cross_radial = max(circle_radius, shaft_r0, 0.02)
        rms_round = float(1.4826 * np.median(np.abs(
            np.linalg.norm(xy2 - circle_center, axis=1) - cross_radial)))
    else:
        cross_radial = float(np.hypot(half_u, half_v))
        rms_round = float(1.4826 * np.median(np.abs(
            np.maximum(np.abs(pu - (vecs2 @ center2)[0]),
                       np.abs(pv - (vecs2 @ center2)[1])) - max(half_u, half_v))))
    # Per-slice diameter and tapering.
    slice_occ = slices['occupied']
    diameters = []
    for idx_slice in slice_occ:
        in_slice = np.floor((pts[:, 2] - slices['zmin']) / slice_thickness).astype(int) == idx_slice
        if np.count_nonzero(in_slice) >= 2:
            sub = pts[in_slice] - origin
            st = sub @ direction
            sr = np.linalg.norm(sub - st[:, None] * direction, axis=1)
            diameters.append(float(2.0 * np.median(sr)))
    tapered = False
    taper_ratio = 1.0
    if len(diameters) >= 4:
        split = max(1, len(diameters) // 3)
        bottom = float(np.median(diameters[:split]))
        top = float(np.median(diameters[-split:]))
        if bottom > 1e-6:
            taper_ratio = top / bottom
            tapered = bool(taper_ratio < 0.80)
    occupied = slices['occupied']
    slice_gaps = 0
    if len(occupied) >= 2:
        slice_gaps = int(np.count_nonzero(np.diff(occupied) > 1))
    occupancy = float(len(occupied) / max(int(slices['max_index']) + 1, 1))
    centroid_dev = 0.0
    if len(slices['centers']) >= 2:
        sc = slices['centers'] - origin
        st = sc @ direction
        centroid_dev = float(np.median(np.linalg.norm(sc - st[:, None] * direction, axis=1)))
    # Measure the actual cross-section scatter around the fitted surface. The
    # local PCA l3 of a sampled cylinder is the local spacing/curvature, not
    # measurement noise, so it must not widen the shaft envelope.
    radial_resid = np.abs(radial[shaft_mask] - cross_radial)
    surface_sigma = max(_mad_sigma(radial_resid), 0.008)
    surface_tol = float(max(3.0 * surface_sigma, 0.035))
    if shape == 'circular':
        keep_radius = max(cross_radial + surface_tol, cross_radial * 1.12, 0.08)
    else:
        keep_radius = max(cross_radial + surface_tol, cross_radial * 1.10, 0.08)
    arm_zone = float(max(0.25 * height, 1.5 * slice_thickness, 0.6))
    arm_radius = float(max(2.5 * cross_radial, 0.60))
    group_valid = bool(verticality >= 0.35 and height >= 0.35 and len(occupied) >= 2)
    return dict(
        origin=origin, direction=direction, tmin=tmin, tmax=tmax, height=height,
        verticality=verticality, shape=shape, aspect=aspect,
        radius=float(cross_radial), circle_radius=float(circle_radius),
        circle_center=circle_center, cylinder_ok=bool(cylinder_ok),
        angular_coverage=angular_coverage,         half_u=half_u, half_v=half_v, cross_diag=float(np.hypot(half_u, half_v)),
        extents=extents, tapered=tapered, taper_ratio=taper_ratio,
        slice_count=int(len(occupied)), slice_gaps=slice_gaps,
        occupancy=occupancy, centroid_dev=centroid_dev, centroid_tol=axis_tol,
        keep_radius=float(keep_radius), surface_tol=float(surface_tol),
        surface_sigma=float(surface_sigma), arm_zone=arm_zone,
        arm_radius=arm_radius, slice_thickness=slice_thickness,
        slice_rms=float(rms_round), group_valid=group_valid,
        ransac_inliers=int(axis_fit['inliers'].sum()) if 'inliers' in axis_fit else 0,
        slice_total=int(len(slices['counts'])), slice_occupied=int(len(occupied)),
        lower_radius=float(shaft_r0), pca_verticality=0.0,
        pca_linearity=0.0, pca_scattering=0.0, structural_orientation=[0.0, 0.0, 1.0],
    )


def _project_pole(model, points):
    points = np.asarray(points, dtype=float)
    if _native is not None:
        native = _native.pole_project(points, model['origin'], model['direction'])
        if native is not None:
            t, radial = native
            return t, radial, None
    rel = points - model['origin']
    t = rel @ model['direction']
    perp = rel - t[:, None] * model['direction']
    radial = np.linalg.norm(perp, axis=1)
    return t, radial, perp


def _validate_pole_points(model, pts, pca, grow_radius):
    """Return (accepted, rejected, uncertain) masks for classified pole points."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if not n or model is None or not model.get('group_valid', False):
        return np.zeros(n, bool), np.zeros(n, bool), np.ones(n, bool)
    t, radial, _perp = _project_pole(model, pts)
    ext = max(model['slice_thickness'], 0.3)
    in_t = (t >= model['tmin'] - ext) & (t <= model['tmax'] + ext)
    shaft_ok = (radial <= model['keep_radius']) & in_t
    top_zone = t >= model['tmax'] - model['arm_zone']
    arm_radius = model['arm_radius']
    # Points near the top that connect to the shaft are a crossarm or fitting.
    shaft_idx = np.flatnonzero(shaft_ok)
    connected_top = np.zeros(n, dtype=bool)
    if len(shaft_idx):
        tree = cKDTree(pts[shaft_idx])
        dist, idx = tree.query(pts, k=1, workers=_worker_count())
        dist = np.asarray(dist).reshape(-1)
        idx = np.asarray(idx).reshape(-1)
        if model['shape'] == 'rectangular':
            arm_allowed = radial <= max(model['keep_radius'] * 1.2, model['cross_diag'] if 'cross_diag' in model else arm_radius)
        else:
            arm_allowed = radial <= arm_radius
        pca_lin = pca['linearity'] if pca is not None else np.ones(n)
        arm_ok = top_zone & arm_allowed & (dist <= grow_radius) & (pca_lin >= 0.15)
        connected_top = arm_ok
    accepted = shaft_ok | connected_top
    # Clearly wrong points: outside the shaft below the arm zone, or far outside.
    reject_radius = max(model['keep_radius'] * 1.15, model['arm_radius'] * 1.25)
    far_out = radial > reject_radius
    outside_below_top = (~top_zone) & (radial > model['keep_radius'] * 1.10)
    wrong_arm = top_zone & (~shaft_ok) & (radial > model['arm_radius'] * 1.15)
    scattered_top = top_zone & (~shaft_ok) & (pca is not None) & (pca['linearity'] < 0.15) & (radial > model['keep_radius'] * 1.05)
    outside_t = (t < model['tmin'] - 2.0 * ext) | (t > model['tmax'] + 2.0 * ext)
    clearly = (~accepted) & (outside_below_top | far_out | wrong_arm | scattered_top | outside_t)
    uncertain = (~accepted) & (~clearly)
    return accepted, clearly, uncertain


def _grow_pole_points(model, group_pts, seed_mask, cand_pts, params):
    """Directional region growing around a validated pole model."""
    cand_pts = np.asarray(cand_pts, dtype=float)
    m = len(cand_pts)
    if not m:
        return np.zeros(0, dtype=bool), None
    group_pts = np.asarray(group_pts, dtype=float)
    local = np.vstack([group_pts, cand_pts])
    tree = cKDTree(local)
    cand_pca = _pca_multiscale(tree, cand_pts,
                               k_small=min(8, len(local)),
                               k_large=min(20, len(local)))
    t, radial, _perp = _project_pole(model, cand_pts)
    ext = 0.5 * max(model['slice_thickness'], 0.25)
    in_t = (t >= model['tmin'] - ext) & (t <= model['tmax'] + ext)
    top_zone = t >= model['tmax'] - model['arm_zone']
    strict_r = float(max(model['keep_radius'] * 0.95, 0.06))
    shaft_geom = in_t & (radial <= strict_r) & (
        (cand_pca['verticality'] >= 0.40) | (cand_pca['linearity'] >= 0.25)
    )
    arm_geom = top_zone & (radial <= model['arm_radius']) & (
        (cand_pca['linearity'] >= 0.25) & (cand_pca['verticality'] <= 0.80)
    )
    geom_ok = shaft_geom | arm_geom
    if not np.any(geom_ok):
        return np.zeros(m, dtype=bool), cand_pca
    grow_r = float(params['grow_radius_m'])
    neighbors = tree.query_ball_point(cand_pts, r=grow_r, workers=_worker_count())
    ci = []
    pj = []
    for i, hits in enumerate(neighbors):
        if not geom_ok[i] or not hits:
            continue
        for j in hits:
            if j < len(group_pts):
                if seed_mask[j]:
                    ci.append(i); pj.append(j)
            else:
                ci.append(i); pj.append(j)
    if not ci:
        return np.zeros(m, dtype=bool), cand_pca
    ci = np.asarray(ci, dtype=np.int64)
    pj = np.asarray(pj, dtype=np.int64)
    accepted_local = np.zeros(len(local), dtype=bool)
    accepted_local[:len(group_pts)] = np.asarray(seed_mask, dtype=bool)
    for _ in range(30):
        accepted_cand = accepted_local[len(group_pts):]
        neighbor_seed = accepted_local[pj]
        mask = neighbor_seed & ~accepted_cand[ci] & geom_ok[ci]
        if not np.any(mask):
            break
        newly = np.unique(ci[mask])
        accepted_cand[newly] = True
        accepted_local[len(group_pts):] = accepted_cand
    return accepted_local[len(group_pts):], cand_pca


# ---------------------------------------------------------------------------
# Powerline conductor geometry
# ---------------------------------------------------------------------------
def _curve_z(model, s):
    kind = model['type']
    if kind == 'line':
        return model['origin'][2] + model['dir'][2] * s
    if kind == 'quadratic':
        return model['A'] * s * s + model['B'] * s + model['C']
    u = np.clip((np.asarray(s, dtype=float) - model['b']) / model['a'], -30.0, 30.0)
    return model['a'] * (np.cosh(u) - 1.0) + model['d']


def _curve_z_derivs(model, s):
    ss = np.asarray(s, dtype=float)
    if model['type'] == 'line':
        z = model['origin'][2] + model['dir'][2] * ss
        return z, np.full_like(ss, model['dir'][2]), np.zeros_like(ss)
    if model['type'] == 'quadratic':
        z = model['A'] * ss * ss + model['B'] * ss + model['C']
        return z, 2.0 * model['A'] * ss + model['B'], np.full_like(ss, 2.0 * model['A'])
    u = np.clip((ss - model['b']) / model['a'], -30.0, 30.0)
    z = model['a'] * (np.cosh(u) - 1.0) + model['d']
    zp = np.sinh(u)
    zpp = np.cosh(u) / model['a']
    return z, zp, zpp


def _curve_xy(model, s):
    ss = np.asarray(s, dtype=float)
    if model['type'] == 'line':
        o, d = model['origin'], model['dir']
        return np.column_stack([o[0] + d[0] * ss, o[1] + d[1] * ss])
    return np.column_stack([model['ox'] + model['dx'] * ss,
                            model['oy'] + model['dy'] * ss])


def _curve_point(model, s):
    xy = _curve_xy(model, np.asarray([s], dtype=float))
    z = _curve_z(model, np.array([s], dtype=float))
    return np.array([float(xy[0, 0]), float(xy[0, 1]), float(z[0])])


def _project_to_model(model, points):
    """Closest point on the fitted conductor and tangent/curvature values."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    if not n:
        return dict(s=np.empty(0), closest=np.empty((0, 3)), dist=np.empty(0),
                    tangent=np.empty((0, 3)), curvature=np.empty(0))
    if _native is not None:
        native = _native.project_model(model, points)
        if native is not None:
            return native
    if model['type'] == 'line':
        o = model['origin']
        d = model['dir']
        den = float(d @ d)
        if den <= 1e-18:
            return dict(s=np.zeros(n), closest=np.tile(o, (n, 1)),
                        dist=np.linalg.norm(points - o, axis=1),
                        tangent=np.tile(_unit(d), (n, 1)), curvature=np.zeros(n))
        s = ((points - o) @ d) / den
        s = np.clip(s, model['smin'], model['smax'])
        closest = o + s[:, None] * d
        dist = np.linalg.norm(points - closest, axis=1)
        tangent = np.tile(_unit(d), (n, 1))
        return dict(s=s, closest=closest, dist=dist, tangent=tangent,
                    curvature=np.zeros(n))
    ox, oy = model['ox'], model['oy']
    dx, dy = model['dx'], model['dy']
    den_xy = dx * dx + dy * dy
    if den_xy <= 1e-18:
        s = np.full(n, 0.5 * (model['smin'] + model['smax']))
    else:
        s = ((points[:, 0] - ox) * dx + (points[:, 1] - oy) * dy) / den_xy
    s = np.clip(s, model['smin'], model['smax'])
    for _ in range(5):
        x = ox + dx * s
        y = oy + dy * s
        z, zp, zpp = _curve_z_derivs(model, s)
        fx = x - points[:, 0]
        fy = y - points[:, 1]
        fz = z - points[:, 2]
        f = fx * dx + fy * dy + fz * zp
        fp = dx * dx + dy * dy + zp * zp + fz * zpp
        good = np.abs(fp) > 1e-12
        step = np.zeros_like(s)
        step[good] = f[good] / fp[good]
        s_new = np.clip(s - step, model['smin'], model['smax'])
        if np.max(np.abs(s_new - s)) <= 1e-9:
            s = s_new
            break
        s = s_new
    x = ox + dx * s
    y = oy + dy * s
    z, zp, zpp = _curve_z_derivs(model, s)
    closest = np.column_stack([x, y, z])
    dist = np.linalg.norm(points - closest, axis=1)
    tx = np.full(n, dx)
    ty = np.full(n, dy)
    tangent = np.column_stack([tx, ty, zp])
    norms = np.linalg.norm(tangent, axis=1)
    tangent = tangent / np.maximum(norms, 1e-12)[:, None]
    speed2 = dx * dx + dy * dy + zp * zp
    curvature = np.abs(zpp) / np.maximum(speed2, 1e-12) ** 1.5
    return dict(s=s, closest=closest, dist=dist, tangent=tangent,
                curvature=curvature)


def _fit_wire_model(pts, params, rng):
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < 2:
        return None
    noise = float(params['noise_sigma_m'])
    fit_tol = float(params['fit_tolerance_m'])
    ransac_tol = max(4.0 * noise, 0.05)
    # Horizontal span direction and coordinate.
    xy = pts[:, :2]
    origin2 = xy.mean(axis=0)
    delta2 = xy - origin2
    span_xy = float(np.sqrt(((delta2.max(axis=0) - delta2.min(axis=0)) ** 2).sum()))
    if n == 2 or span_xy <= 1e-4:
        fit = _fit_line_tls(pts)
        if fit is None:
            return None
        o, d = fit['origin'], fit['direction']
        s = (pts - o) @ d
        model = dict(type='line', origin=o, dir=d,
                     smin=float(s.min()), smax=float(s.max()),
                     rms=0.0, fit_tol=fit_tol, n=n, span=float(s.max() - s.min()),
                     inlier_count=n, catenary_used=False, quadratic_used=False)
        return model
    try:
        vals, vecs = np.linalg.eigh(delta2.T @ delta2)
        hdir = _unit(vecs[:, -1])
    except np.linalg.LinAlgError:
        hdir = np.array([1.0, 0.0])
    s = delta2 @ hdir
    smin, smax = float(s.min()), float(s.max())
    span = smax - smin
    if span <= 1e-6:
        fit = _fit_line_tls(pts)
        if fit is None:
            return None
        o, d = fit['origin'], fit['direction']
        ss = (pts - o) @ d
        return dict(type='line', origin=o, dir=d, smin=float(ss.min()),
                    smax=float(ss.max()), rms=0.0, fit_tol=fit_tol, n=n,
                    span=float(ss.max() - ss.min()), inlier_count=n,
                    catenary_used=False, quadratic_used=False)
    inliers = np.ones(n, dtype=bool)
    zcoef = None
    degree = 1
    if n >= 4 and span > 1e-4:
        best_mask = None
        best_count = -1
        best_cost = np.inf
        iters = min(int(params.get('ransac_iterations', 80)), max(20, n * 6))
        native_ransac = None
        if _native is not None:
            seed = int(rng.integers(1, 2 ** 62))
            native_ransac = _native.ransac_quadratic(
                s, pts[:, 2], ransac_tol, iters, seed)
        if native_ransac is not None:
            coef, _native_count = native_ransac
            zfit = coef[0] * s * s + coef[1] * s + coef[2]
            mask = np.abs(pts[:, 2] - zfit) <= ransac_tol
            best_mask = mask
            best_count = int(mask.sum())
        else:
            for _ in range(iters):
                pick = rng.choice(n, size=3, replace=False)
                sp = s[pick]
                if float(sp.max() - sp.min()) < max(0.2 * span, 1e-6):
                    continue
                try:
                    coef = np.polyfit(sp, pts[pick, 2], 2)
                except Exception:
                    continue
                zfit = np.polyval(coef, s)
                res = np.abs(pts[:, 2] - zfit)
                mask = res <= ransac_tol
                count = int(mask.sum())
                cost = float(np.minimum(res, ransac_tol * 4.0).mean())
                if count > best_count or (count == best_count and cost < best_cost):
                    best_count, best_cost, best_mask = count, cost, mask
        if best_mask is not None and best_count >= 3:
            inliers = best_mask
            degree = 2
            try:
                zcoef = np.polyfit(s[inliers], pts[inliers, 2], 2)
            except Exception:
                zcoef = None
                degree = 1
    if zcoef is None:
        degree = 1
        zcoef = np.polyfit(s, pts[:, 2], 1)
    # Fit XY linear terms on inliers, then all inliers after refit.
    if int(inliers.sum()) < 3:
        inliers = np.ones(n, dtype=bool)
    xcoef = np.polyfit(s[inliers], pts[inliers, 0], 1)
    ycoef = np.polyfit(s[inliers], pts[inliers, 1], 1)
    if degree == 2:
        A, B, C = (float(zcoef[0]), float(zcoef[1]), float(zcoef[2]))
    else:
        A, B, C = 0.0, float(zcoef[0]), float(zcoef[1])
    z_line_coef = np.polyfit(s[inliers], pts[inliers, 2], 1)
    line_z = np.polyval(z_line_coef, s[inliers])
    line_rms = float(np.sqrt(np.mean((pts[inliers, 2] - line_z) ** 2)))
    sag = abs(A) * span * span / 4.0 if degree == 2 else 0.0
    use_catenary = False
    catenary = None
    if (degree == 2 and n >= 10 and span >= max(10.0 * noise, 4.0 * params['point_spacing_m'])
            and A > 1e-7 and sag >= max(3.0 * ransac_tol, 0.05)
            and int(inliers.sum()) >= max(6, int(0.5 * n))):
        si = s[inliers]
        zi = pts[inliers, 2]
        a0 = float(np.clip(1.0 / (2.0 * A), 1.0, 1.0e5))
        b0 = float(-B / (2.0 * A))
        vertex_s = float(np.clip(b0, smin - 0.5 * span, smax + 0.5 * span))
        d0 = float(np.polyval([A, B, C], vertex_s))
        d0 = float(np.clip(d0, float(zi.min()) - 5.0, float(zi.max()) + 5.0))
        b0 = float(np.clip(b0, smin - 2.0 * span, smax + 2.0 * span))

        def residual(par):
            a, b, d = par
            u = np.clip((si - b) / a, -30.0, 30.0)
            return a * (np.cosh(u) - 1.0) + d - zi

        native_catenary = None
        if _native is not None:
            native_catenary = _native.catenary_fit(
                si, zi, a0, b0, d0, max(ransac_tol, 0.05),
                smin - 4.0 * span, smax + 4.0 * span,
                float(zi.min()) - 10.0, float(zi.max()) + 10.0)
        candidates = []
        if native_catenary is not None:
            candidates.append((native_catenary[0], native_catenary[1], native_catenary[2]))
        else:
            try:
                sol = least_squares(
                    residual, np.array([a0, b0, d0], dtype=float),
                    bounds=([0.2, smin - 4.0 * span, float(zi.min()) - 10.0],
                            [1.0e5, smax + 4.0 * span, float(zi.max()) + 10.0]),
                    loss='soft_l1', f_scale=max(ransac_tol, 0.05), max_nfev=80)
                if sol.success and np.all(np.isfinite(sol.x)):
                    candidates.append((float(sol.x[0]), float(sol.x[1]), float(sol.x[2])))
            except Exception:
                candidates = []
        for aa, bb, dd in candidates:
            uu = np.clip((si - bb) / aa, -30.0, 30.0)
            cat_res = aa * (np.cosh(uu) - 1.0) + dd - zi
            cat_rms = float(np.sqrt(np.mean(cat_res ** 2)))
            if cat_rms <= max(line_rms * 1.20, 1e-4) or cat_rms <= max(1.5 * fit_tol, 0.1):
                # Accept only if the catenary fit is sane and not a huge tolerance fit.
                if cat_rms <= max(1.5 * ransac_tol, 2.0 * line_rms + 0.02):
                    catenary = (aa, bb, dd)
                    use_catenary = True
                    break
    if not use_catenary:
        # Straight-line fit: short or nearly straight segment.
        xcoef = np.polyfit(s[inliers], pts[inliers, 0], 1)
        ycoef = np.polyfit(s[inliers], pts[inliers, 1], 1)
        zcoef_lin = np.polyfit(s[inliers], pts[inliers, 2], 1)
        base = np.array([xcoef[1], ycoef[1], zcoef_lin[1]])
        dvec = np.array([xcoef[0], ycoef[0], zcoef_lin[0]])
        # Use the 3D line form; s is the parameter along dvec.
        model = dict(type='line', origin=base, dir=dvec,
                     smin=float(s[inliers].min()), smax=float(s[inliers].max()),
                     ox=float(xcoef[1]), oy=float(ycoef[1]),
                     dx=float(xcoef[0]), dy=float(ycoef[0]),
                     A=0.0, B=float(zcoef_lin[0]), C=float(zcoef_lin[1]),
                     rms=0.0, fit_tol=fit_tol, n=n, span=span,
                     inlier_count=int(inliers.sum()), catenary_used=False,
                     quadratic_used=False)
    else:
        aa, bb, dd = catenary
        model = dict(type='catenary', ox=float(xcoef[1]), oy=float(ycoef[1]),
                     dx=float(xcoef[0]), dy=float(ycoef[0]),
                     a=aa, b=bb, c=float(dd - aa), d=dd,
                     A=A, B=B, C=C, ransac_A=A, ransac_B=B, ransac_C=C,
                     smin=float(s[inliers].min()), smax=float(s[inliers].max()),
                     rms=0.0, fit_tol=fit_tol, n=n, span=span,
                     inlier_count=int(inliers.sum()), catenary_used=True,
                     quadratic_used=True)
    # Refit XY linear terms on points that match the chosen model.
    proj = _project_to_model(model, pts)
    model['smin'] = float(np.min([model['smin'], proj['s'].min()]))
    model['smax'] = float(np.max([model['smax'], proj['s'].max()]))
    proj = _project_to_model(model, pts)
    res = proj['dist']
    if len(res):
        rms = float(np.sqrt(np.mean(res ** 2)))
        med = float(np.median(res))
        mad = _mad_sigma(res)
        adaptive = float(np.clip(max(fit_tol, med + 3.0 * mad), 0.08, 0.5))
        inlier_count = int(np.count_nonzero(res <= adaptive))
        model['rms'] = rms
        model['fit_tol'] = adaptive
        model['inlier_count'] = inlier_count
        model['span'] = float(model['smax'] - model['smin'])
        if n >= 3 and inlier_count < 2:
            return None
    model['end_start'] = _curve_point(model, model['smin'])
    model['end_end'] = _curve_point(model, model['smax'])
    return model


def _quick_z_fit(points, s):
    try:
        if len(points) >= 4 and float(s.max() - s.min()) > 1e-6:
            return np.polyfit(s, points[:, 2], 2)
        return np.polyfit(s, points[:, 2], 1)
    except Exception:
        return np.array([0.0, float(np.median(points[:, 2]))])


def _split_transverse(points, params, depth=0):
    """Separate parallel, bundled and vertically overlapping conductors."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 8 or depth >= 4:
        return [points]
    noise = float(params['noise_sigma_m'])
    gap_thr = max(5.0 * noise, float(params['transverse_gap_m']))
    xy = points[:, :2]
    origin = xy.mean(axis=0)
    delta = xy - origin
    try:
        _vals, vecs = np.linalg.eigh(delta.T @ delta)
        hdir = _unit(vecs[:, -1])
    except np.linalg.LinAlgError:
        return [points]
    perp = np.array([-hdir[1], hdir[0]])
    s = delta @ hdir
    u = delta @ perp
    zcoef = _quick_z_fit(points, s)
    rz = points[:, 2] - np.polyval(zcoef, s)
    best_split = None
    best_gap = gap_thr
    for values in (u, rz):
        order = np.argsort(values, kind='stable')
        sorted_vals = values[order]
        if len(sorted_vals) < 4:
            continue
        diffs = np.diff(sorted_vals)
        pos = int(np.argmax(diffs))
        gap = float(diffs[pos])
        if gap > best_gap:
            left = order[:pos + 1]
            right = order[pos + 1:]
            if len(left) >= 4 and len(right) >= 4:
                best_gap = gap
                best_split = (order, pos + 1)
    if best_split is None:
        return [points]
    order, cut = best_split
    left = points[order[:cut]]
    right = points[order[cut:]]
    if len(left) < 4 or len(right) < 4:
        return [points]
    result = []
    result.extend(_split_transverse(left, params, depth + 1))
    result.extend(_split_transverse(right, params, depth + 1))
    return result


def _slc_clusters(points, features, params):
    """Spatial Line Clustering using proximity, direction and elevation."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=np.int64)]
    radius = float(params['cluster_radius_m'])
    tree = cKDTree(points)
    pairs = tree.query_pairs(r=radius, output_type='ndarray')
    v1 = features['direction_large'] if 'direction_large' in features else features['direction']
    noise = float(params['noise_sigma_m'])
    cos_dir = float(np.cos(np.radians(float(params.get('angular_consistency_deg', 35.0)))))
    cos_along = float(np.cos(np.radians(50.0)))
    if not len(pairs):
        return [np.array([i], dtype=np.int64) for i in range(n)]
    if _native is not None:
        native = _native.slc_components(points, v1, pairs, cos_dir, cos_along, noise)
        if native is not None:
            labels, count = native
            return [np.flatnonzero(labels == c) for c in range(count)]
    edges = []
    for i, j in pairs:
        delta = points[j] - points[i]
        dist = float(np.linalg.norm(delta))
        if dist <= 1e-9:
            edges.append((i, j))
            continue
        if abs(float(v1[i] @ v1[j])) < cos_dir:
            continue
        if abs(float(v1[i] @ delta / dist)) < cos_along and abs(float(v1[j] @ delta / dist)) < cos_along:
            continue
        if abs(delta[2]) > max(0.5, 0.65 * dist + 4.0 * noise):
            continue
        edges.append((i, j))
    if not edges:
        return [np.array([i], dtype=np.int64) for i in range(n)]
    rows = np.array([e[0] for e in edges], dtype=np.int64)
    cols = np.array([e[1] for e in edges], dtype=np.int64)
    rows = np.concatenate([rows, cols])
    cols = np.concatenate([cols, np.array([e[0] for e in edges], dtype=np.int64)])
    graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                       shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    return [np.flatnonzero(labels == c) for c in range(count)]


def _slc_merge(clusters, points, params):
    """Reconnect fragmented segments with directional and elevation consistency."""
    n_clusters = len(clusters)
    if n_clusters <= 1:
        return clusters
    noise = float(params['noise_sigma_m'])
    connect = float(params['connectivity_distance_m'])
    cos_dir = float(np.cos(np.radians(25.0)))
    info = []
    for idx in clusters:
        pts = points[idx]
        if len(pts) < 2:
            info.append(dict(centroid=pts.mean(axis=0),
                             dir=np.array([1.0, 0.0, 0.0]), start=pts[0],
                             end=pts[0], length=0.0))
            continue
        fit = _fit_line_tls(pts)
        d = fit['direction'] if fit is not None else np.array([1.0, 0.0, 0.0])
        c = pts.mean(axis=0)
        t = (pts - c) @ d
        # Actual endpoint points keep the merge distance correct on curved
        # (sagging) clusters where a PCA line would overshoot the real end.
        start = pts[int(np.argmin(t))]
        end = pts[int(np.argmax(t))]
        info.append(dict(centroid=c, dir=d, start=start, end=end,
                         length=float(t.max() - t.min())))
    parent = np.arange(n_clusters)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            if find(i) == find(j):
                continue
            di = info[i]['dir']
            dj = info[j]['dir']
            if abs(float(di @ dj)) < cos_dir:
                continue
            best = None
            for pi in (info[i]['start'], info[i]['end']):
                for pj in (info[j]['start'], info[j]['end']):
                    vec = pj - pi
                    dist = float(np.linalg.norm(vec))
                    if dist > connect:
                        continue
                    if dist > 1e-9:
                        along = abs(float(di @ vec / dist))
                        if along < 0.55:
                            continue
                    # Lateral separation guard keeps parallel conductors apart.
                    lateral = float(np.linalg.norm(vec - (vec @ di) * di))
                    if lateral > max(0.25, 4.0 * noise):
                        continue
                    if abs(float(vec[2])) > max(0.8, 0.18 * dist + 4.0 * noise):
                        continue
                    if best is None or dist < best:
                        best = dist
            if best is not None:
                union(i, j)
    merged = {}
    for idx in range(n_clusters):
        root = find(idx)
        merged.setdefault(root, []).append(idx)
    result = []
    for roots in merged.values():
        result.append(np.concatenate([clusters[r] for r in roots]))
    return result


def _pcgrid_filter(structure_xyz, candidate_xyz, cell):
    """Point-Counting Grid: keep candidates in or beside occupied structure cells."""
    candidate_xyz = np.asarray(candidate_xyz, dtype=float)
    if not len(candidate_xyz):
        return np.zeros(0, dtype=bool)
    structure_xyz = np.asarray(structure_xyz, dtype=float)
    if not len(structure_xyz):
        return np.zeros(len(candidate_xyz), dtype=bool)
    cell = max(float(cell), 1e-4)
    all_pts = np.vstack([structure_xyz, candidate_xyz])
    origin = all_pts[:, :3].min(axis=0)
    s_idx = np.floor((structure_xyz[:, :3] - origin) / cell).astype(np.int64)
    c_idx = np.floor((candidate_xyz[:, :3] - origin) / cell).astype(np.int64)
    dims = np.maximum(np.maximum(s_idx.max(axis=0), c_idx.max(axis=0)) + 2, 1)
    sx, sy, sz = int(dims[0] + 2), int(dims[1] + 2), int(dims[2] + 2)
    keys = (s_idx[:, 0] + 1) * sy * sz + (s_idx[:, 1] + 1) * sz + (s_idx[:, 2] + 1)
    ckeys = (c_idx[:, 0] + 1) * sy * sz + (c_idx[:, 1] + 1) * sz + (c_idx[:, 2] + 1)
    occupied = np.unique(keys)
    from . import native_kernels
    # The three z neighbours are consecutive keys: nine searches cover 27 cells.
    columns = [dx * sy * sz + dy * sz for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    near = native_kernels.cells_near(occupied, ckeys, columns)
    if near is not None:
        return near
    hit = np.zeros(len(candidate_xyz), dtype=bool)
    stride_z = 1
    stride_y = sz
    stride_x = sy * sz
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                offset = dx * stride_x + dy * stride_y + dz * stride_z
                hit |= np.isin(ckeys + offset, occupied)
    return hit


# ---------------------------------------------------------------------------
# Pole refinement pass
# ---------------------------------------------------------------------------
def _connected_groups(points, radius, local_indices=None):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n == 0:
        return []
    if local_indices is None:
        local_indices = np.arange(n, dtype=np.int64)
    if n == 1:
        return [np.array([local_indices[0]], dtype=np.int64)]
    tree = cKDTree(points)
    pairs = tree.query_pairs(r=max(float(radius), 1e-6), output_type='ndarray')
    if not len(pairs):
        return [np.array([local_indices[i]], dtype=np.int64) for i in range(n)]
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int64)
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int64)
    graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                       shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    return [local_indices[np.flatnonzero(labels == c)] for c in range(count)]


def _occupancy_candidate_filter(cand_xyz, grid, expand=1):
    """Filter candidate points to cells next to the occupied pole grid cells."""
    cand_xyz = np.asarray(cand_xyz, dtype=float)
    n = len(cand_xyz)
    if not n:
        return np.zeros(0, dtype=bool)
    cell = max(float(grid['cell']), 1e-6)
    origin = grid['origin']
    ny = max(int(grid['ny']), 1)
    ix = np.floor((cand_xyz[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.floor((cand_xyz[:, 1] - origin[1]) / cell).astype(np.int64)
    keys = ix * ny + iy
    occupied = np.unique(grid['ix'] * ny + grid['iy'])
    hit = np.zeros(n, dtype=bool)
    for dx in range(-expand, expand + 1):
        for dy in range(-expand, expand + 1):
            hit |= np.isin(keys + dx * ny + dy, occupied)
    return hit


def _pole_model_summary(model):
    return dict(
        shape=model['shape'], tapered=bool(model['tapered']),
        taper_ratio=float(model['taper_ratio']),
        height_m=float(model['height']), radius_m=float(model['radius']),
        verticality=float(model['verticality']),
        inclined=bool(model['verticality'] < np.cos(np.radians(10.0))),
        cylinder_fit=bool(model['cylinder_ok']),
        angular_coverage=float(model['angular_coverage']),
        slice_count=int(model['slice_count']), slice_gaps=int(model['slice_gaps']),
        occupancy=float(model['occupancy']),
        centroid_deviation_m=float(model['centroid_dev']),
        axis_origin=[float(v) for v in model['origin']],
        axis_direction=[float(v) for v in model['direction']],
        ransac_inliers=int(model['ransac_inliers']),
        range_m=[float(model['tmin']), float(model['tmax'])],
        pca_verticality=float(model.get('pca_verticality', 0.0)),
        pca_linearity=float(model.get('pca_linearity', 0.0)),
        pca_scattering=float(model.get('pca_scattering', 0.0)),
        structural_orientation=[float(v) for v in model.get(
            'structural_orientation', model['direction'])],
    )


def _refine_poles(xyz, before, after, writable, pole_idx, pole_classes,
                  candidate_idx, protected_classes, group_values, params,
                  rng, check_cancel):
    report = dict(changed=0, restored=0, recovered=0, validated=0,
                  uncertain=0, rejected=0, groups=0, models=0, items=[])
    pole_models = []
    if not len(pole_idx):
        return after, report, pole_models
    pts_all = xyz[pole_idx]
    if group_values is not None:
        gv_all = np.asarray(group_values)
        if len(gv_all) != len(before):
            gv_all = None
    else:
        gv_all = None
    if gv_all is not None:
        gv = gv_all[pole_idx]
        groups = []
        for val in np.unique(gv):
            loc = np.flatnonzero(gv == val)
            if val == 0:
                groups.extend(_connected_groups(pts_all[loc], params['pole_group_radius_m'], loc))
            else:
                groups.append(loc)
    else:
        groups = _connected_groups(pts_all, params['pole_group_radius_m'], np.arange(len(pole_idx)))
    growth = float(params['grow_radius_m'])
    grid_cell = float(params['grid_cell_m'])
    slice_thickness = float(params['vertical_slice_m'])
    for loc in groups:
        if check_cancel():
            raise InterruptedError('Cancelled; no classes changed.')
        if len(loc) < 4:
            report['uncertain'] += int(len(loc))
            continue
        report['groups'] += 1
        global_idx = pole_idx[loc]
        pts = pts_all[loc]
        model = _fit_pole_model(pts, params, rng)
        if model is None or not model.get('group_valid', False):
            report['uncertain'] += int(len(pts))
            continue
        grid = _polar_occupancy(pts, grid_cell, slice_thickness)
        tree_g = cKDTree(pts)
        pca_g = _pca_multiscale(tree_g, pts, k_small=min(8, len(pts)),
                                k_large=min(20, len(pts)))
        model['pca_verticality'] = float(np.median(pca_g['verticality']))
        model['pca_linearity'] = float(np.median(pca_g['linearity']))
        model['pca_scattering'] = float(np.median(pca_g['scattering']))
        model['structural_orientation'] = [float(v) for v in model['direction']]
        accepted, rejected, uncertain = _validate_pole_points(
            model, pts, pca_g, growth)
        classes = after[global_idx]
        counts = np.bincount(classes.astype(np.int64))
        target = int(np.argmax(counts))
        # Restore clear leakage only when the point was not originally a pole class.
        before_here = before[global_idx]
        restore = rejected & ~np.isin(before_here, list(pole_classes)) & writable[global_idx]
        if np.any(restore):
            after[global_idx[restore]] = before_here[restore]
            report['restored'] += int(restore.sum())
            report['rejected'] += int(restore.sum())
        report['validated'] += int(accepted.sum())
        report['uncertain'] += int(uncertain.sum())
        # Recover missing pole points from neighbouring candidate classes.
        seed_mask = accepted & ~restore
        if len(candidate_idx) and np.any(seed_mask):
            alive = candidate_idx[~np.isin(after[candidate_idx], list(protected_classes))]
            if len(alive):
                cxyz = xyz[alive]
                near = _occupancy_candidate_filter(cxyz, grid, expand=1)
                zlo = float(model['tmin']) - growth
                zhi = float(model['tmax']) + growth
                z_rel = (cxyz - model['origin']) @ model['direction']
                near &= (z_rel >= zlo - 1.5 * slice_thickness) & (z_rel <= zhi + 1.5 * slice_thickness)
                alive = alive[near]
                if len(alive):
                    grow_mask, _pca_c = _grow_pole_points(
                        model, pts, seed_mask, xyz[alive], params)
                    if np.any(grow_mask):
                        recovered = alive[grow_mask]
                        after[recovered] = target
                        report['recovered'] += int(len(recovered))
        confidence = float(np.clip(
            0.35 + 0.25 * model['verticality']
            + 0.20 * (1.0 - min(1.0, model['centroid_dev'] / max(params['axis_tolerance_m'], 1e-6)))
            + 0.20 * model['occupancy'], 0.0, 1.0))
        item = dict(model=model, group_global=global_idx,
                    accepted=accepted, target=target, confidence=confidence,
                    summary=_pole_model_summary(model))
        pole_models.append(item)
        report['models'] += 1
        report['items'].append(dict(confidence=confidence,
                                    target=int(target),
                                    validated=int(accepted.sum()),
                                    group_points=int(len(loc)),
                                    grid_occupancy=float(grid['occupancy']),
                                    grid_gaps=int(grid['gaps']),
                                    summary=item['summary']))
    report['changed'] = int(report['restored'] + report['recovered'])
    return after, report, pole_models


# ---------------------------------------------------------------------------
# Wire refinement pass
# ---------------------------------------------------------------------------
def _project_to_model_extended(model, points, extension):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if not n:
        return dict(s=np.empty(0), dist=np.empty(0), tangent=np.empty((0, 3)),
                    curvature=np.empty(0))
    if _native is not None:
        native = _native.project_model(model, points, extension)
        if native is not None:
            return native
    extension = max(float(extension), 0.0)
    lo = model['smin'] - extension
    hi = model['smax'] + extension
    if model['type'] == 'line':
        o = model['origin']
        d = model['dir']
        den = float(d @ d)
        if den <= 1e-18:
            return dict(s=np.zeros(n), dist=np.linalg.norm(points - o, axis=1),
                        tangent=np.tile(_unit(d), (n, 1)), curvature=np.zeros(n))
        s = np.clip(((points - o) @ d) / den, lo, hi)
        closest = o + s[:, None] * d
        return dict(s=s, dist=np.linalg.norm(points - closest, axis=1),
                    tangent=np.tile(_unit(d), (n, 1)), curvature=np.zeros(n))
    ox, oy, dx, dy = model['ox'], model['oy'], model['dx'], model['dy']
    den_xy = dx * dx + dy * dy
    if den_xy <= 1e-18:
        s = np.full(n, 0.5 * (model['smin'] + model['smax']))
    else:
        s = ((points[:, 0] - ox) * dx + (points[:, 1] - oy) * dy) / den_xy
    s = np.clip(s, lo, hi)
    for _ in range(6):
        x = ox + dx * s
        y = oy + dy * s
        z, zp, zpp = _curve_z_derivs(model, s)
        fx, fy, fz = x - points[:, 0], y - points[:, 1], z - points[:, 2]
        f = fx * dx + fy * dy + fz * zp
        fp = dx * dx + dy * dy + zp * zp + fz * zpp
        good = np.abs(fp) > 1e-12
        step = np.zeros_like(s)
        step[good] = f[good] / fp[good]
        s_new = np.clip(s - step, lo, hi)
        if np.max(np.abs(s_new - s)) <= 1e-9:
            s = s_new
            break
        s = s_new
    x = ox + dx * s
    y = oy + dy * s
    z, zp, zpp = _curve_z_derivs(model, s)
    closest = np.column_stack([x, y, z])
    dist = np.linalg.norm(points - closest, axis=1)
    tangent = np.column_stack([np.full(n, dx), np.full(n, dy), zp])
    tangent = tangent / np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)[:, None]
    speed2 = dx * dx + dy * dy + zp * zp
    curvature = np.abs(zpp) / np.maximum(speed2, 1e-12) ** 1.5
    return dict(s=s, dist=dist, tangent=tangent, curvature=curvature)


def _assign_models(models, points):
    points = np.asarray(points, dtype=float)
    n = len(points)
    best = np.full(n, np.inf)
    second = np.full(n, np.inf)
    best_idx = np.full(n, -1, dtype=np.int64)
    best_s = np.zeros(n)
    best_tan = np.zeros((n, 3))
    best_curv = np.zeros(n)
    for mi, model in enumerate(models):
        proj = _project_to_model(model, points)
        d = proj['dist']
        better = d < best
        worse_better = (~better) & (d < second)
        second[worse_better] = d[worse_better]
        if np.any(better):
            second[better] = np.minimum(second[better], best[better])
            best[better] = d[better]
            best_idx[better] = mi
            best_s[better] = proj['s'][better]
            best_tan[better] = proj['tangent'][better]
            best_curv[better] = proj['curvature'][better]
    return dict(idx=best_idx, dist=best, second=second, s=best_s,
                tangent=best_tan, curvature=best_curv)


def _wire_model_summary(model):
    points = np.linspace(model['smin'], model['smax'], 25)
    if model['type'] == 'line':
        xy = _curve_xy(model, points)
        z = _curve_z(model, points)
    else:
        xy = _curve_xy(model, points)
        z = _curve_z(model, points)
    pts3 = np.column_stack([xy, z])
    arclen = float(np.linalg.norm(np.diff(pts3, axis=0), axis=1).sum()) if len(pts3) > 1 else 0.0
    if model['type'] == 'catenary':
        fill = dict(a=float(model['a']), b=float(model['b']),
                    c=float(model['c']), quadratic_A=float(model['A']),
                    quadratic_B=float(model['B']), quadratic_C=float(model['C']))
    else:
        fill = dict(quadratic_A=float(model.get('A', 0.0)),
                    quadratic_B=float(model.get('B', 0.0)),
                    quadratic_C=float(model.get('C', 0.0)))
    if model['type'] == 'line':
        mean_curvature = max_curvature = 0.0
    else:
        _z, zp, zpp = _curve_z_derivs(model, points)
        speed2 = model['dx'] * model['dx'] + model['dy'] * model['dy'] + zp * zp
        curv = np.abs(zpp) / np.maximum(speed2, 1e-12) ** 1.5
        mean_curvature = float(np.mean(curv))
        max_curvature = float(np.max(curv))
    return dict(type=model['type'], span_m=float(model['smax'] - model['smin']),
                arc_length_m=arclen, rms_m=float(model['rms']),
                fit_tolerance_m=float(model['fit_tol']),
                mean_curvature_1pm=mean_curvature,
                max_curvature_1pm=max_curvature,
                inlier_count=int(model['inlier_count']),
                catenary_used=bool(model['catenary_used']),
                quadratic_used=bool(model['quadratic_used']),
                start=[float(v) for v in model['end_start']],
                end=[float(v) for v in model['end_end']], **fill)


def _refine_wires(xyz, before, after, writable, wire_idx, wire_class,
                  candidate_idx, protected_classes, params, rng, check_cancel):
    report = dict(changed=0, restored=0, recovered=0, validated=0,
                  uncertain=0, rejected=0, clusters=0, models=0,
                  catenary_models=0, quadratic_models=0, line_models=0,
                  pcgrid_candidates=0, items=[])
    wire_models = []
    if not len(wire_idx):
        return after, report, wire_models
    wire_pts = xyz[wire_idx]
    cand_global = candidate_idx[~np.isin(after[candidate_idx], list(protected_classes))] \
        if len(candidate_idx) else np.empty(0, dtype=np.int64)
    if len(cand_global):
        pc_cell = float(params['pcgrid_cell_m'])
        hit = _pcgrid_filter(wire_pts, xyz[cand_global], pc_cell)
        cand_global = cand_global[hit]
    report['pcgrid_candidates'] = int(len(cand_global))
    cand_pts = xyz[cand_global] if len(cand_global) else np.empty((0, 3))
    work_pts = np.vstack([wire_pts, cand_pts]) if len(cand_pts) else wire_pts
    work_tree = cKDTree(work_pts)
    wire_n = len(wire_pts)
    cand_n = len(cand_pts)
    wire_pca = _pca_multiscale(work_tree, wire_pts,
                               k_small=min(8, len(work_pts)),
                               k_large=min(20, len(work_pts)))
    cand_pca = _pca_multiscale(work_tree, cand_pts,
                               k_small=min(8, len(work_pts)),
                               k_large=min(20, len(work_pts))) \
        if cand_n else None
    clusters = _slc_clusters(wire_pts, wire_pca, params)
    clusters = _slc_merge(clusters, wire_pts, params)
    report['clusters'] = int(len(clusters))
    for cluster in clusters:
        if check_cancel():
            raise InterruptedError('Cancelled; no classes changed.')
        if len(cluster) < 2:
            continue
        cluster_pts = wire_pts[cluster]
        subclusters = _split_transverse(cluster_pts, params)
        for sub in subclusters:
            if len(sub) < 2:
                continue
            model = _fit_wire_model(sub, params, rng)
            if model is not None:
                wire_models.append(model)
    # Keep only structurally supported models. Short clusters and clusters that
    # duplicate a stronger model are leakage or fragments, not new conductors.
    min_span = float(params['min_span_m'])
    strong_models = [m for m in wire_models if float(m['span']) >= min_span * 0.80]
    strong_models.sort(key=lambda m: float(m['span']) * max(1, int(m['inlier_count'])),
                       reverse=True)
    filtered = []
    for model in strong_models:
        sample_s = np.linspace(model['smin'], model['smax'], 25)
        curve_pts = np.asarray([_curve_point(model, float(s)) for s in sample_s])
        duplicate = False
        for kept in filtered:
            proj = _project_to_model(kept, curve_pts)
            tol = max(kept['fit_tol'] * 1.5, 0.15)
            if (float(np.median(proj['dist'])) <= tol
                    and float(np.percentile(proj['dist'], 90.0)) <= max(tol * 1.6, 0.25)):
                duplicate = True
                break
        if not duplicate:
            filtered.append(model)
    wire_models = filtered
    if not wire_models:
        report['uncertain'] = int(len(wire_pts))
        return after, report, wire_models
    report['models'] = int(len(wire_models))
    for model in wire_models:
        if model['type'] == 'catenary':
            report['catenary_models'] += 1
        elif model['type'] == 'line':
            report['line_models'] += 1
        if model.get('quadratic_used'):
            report['quadratic_models'] += 1
        report['items'].append(_wire_model_summary(model))

    before_here = before[wire_idx]
    before_is_wire = before_here == wire_class
    cos_angle = float(np.cos(np.radians(float(params.get('tangent_consistency_deg', 35.0)))))
    assign_w = _assign_models(wire_models, wire_pts)
    tol_models = np.array([m['fit_tol'] for m in wire_models], dtype=float)
    idx_w = np.clip(assign_w['idx'], 0, len(wire_models) - 1)
    tol_w = tol_models[idx_w]
    lin_w = wire_pca['linearity']
    v1_w = wire_pca['direction_large'] if 'direction_large' in wire_pca else wire_pca['direction']
    tan_w = assign_w['tangent']
    dot_w = np.abs(np.einsum('ij,ij->i', v1_w, tan_w))
    orient_w = (lin_w >= 0.25) & (dot_w >= cos_angle)
    strong_w = (assign_w['dist'] <= 0.95 * tol_w) & orient_w
    clear_bad = (
        (assign_w['dist'] > np.maximum(1.8 * tol_w, 0.25))
        | (assign_w['dist'] > 1.15 * tol_w)
        | ((assign_w['dist'] > 0.60 * tol_w) & ~orient_w)
        | ((lin_w < 0.15) & (assign_w['dist'] > 0.60 * tol_w))
    )
    restore = (~before_is_wire) & clear_bad & ~strong_w & writable[wire_idx]
    if np.any(restore):
        after[wire_idx[restore]] = before_here[restore]
        report['restored'] += int(restore.sum())
        report['rejected'] += int(restore.sum())
    accepted_existing = before_is_wire | strong_w
    report['validated'] += int(accepted_existing.sum())
    report['uncertain'] += int((~restore & ~accepted_existing).sum())

    # Directional region growing on candidate points around validated curves.
    if cand_n:
        assign_c = _assign_models(wire_models, cand_pts)
        idx_c = np.clip(assign_c['idx'], 0, len(wire_models) - 1)
        tol_c = tol_models[idx_c]
        lin_c = cand_pca['linearity']
        v1_c = cand_pca['direction_large'] if 'direction_large' in cand_pca else cand_pca['direction']
        dot_c = np.abs(np.einsum('ij,ij->i', v1_c, assign_c['tangent']))
        orient_c = (lin_c >= 0.25) & (dot_c >= cos_angle)
        near_tight = assign_c['dist'] <= 0.40 * tol_c
        margin = (assign_c['second'] - assign_c['dist']) > 0.10 * tol_c
        geom_c = (assign_c['dist'] <= 0.90 * tol_c) & orient_c & margin
        geom_c |= (near_tight & (assign_c['dist'] <= 0.90 * tol_c) & margin)
        s_lo = np.array([m['smin'] for m in wire_models])[idx_c]
        s_hi = np.array([m['smax'] for m in wire_models])[idx_c]
        ext = max(2.0 * float(params['grow_radius_m']), 1.0)
        geom_c &= (assign_c['s'] >= s_lo - ext) & (assign_c['s'] <= s_hi + ext)
        geometry_ok = geom_c
        # curvature of the fitted curve is part of model data; high curvature is
        # accepted only when the point-to-curve residual is within the same
        # adaptive tolerance.  Curvature is reported for each model.
        grow_r = float(params['grow_radius_m'])
        accepted_c = np.zeros(cand_n, dtype=bool)
        for mi in range(len(wire_models)):
            if check_cancel():
                raise InterruptedError('Cancelled; no classes changed.')
            seed_wire = np.flatnonzero(
                (after[wire_idx] == wire_class) & (assign_w['idx'] == mi)
                & (assign_w['dist'] <= tol_models[mi] * 1.5))
            cand_pos = np.flatnonzero(geometry_ok & (idx_c == mi) & ~accepted_c)
            if not len(seed_wire) or not len(cand_pos):
                continue
            seed_mask = np.zeros(work_pts.shape[0], dtype=bool)
            seed_mask[seed_wire] = True
            allowed_cand = np.zeros(cand_n, dtype=bool)
            allowed_cand[cand_pos] = True
            neighbors = work_tree.query_ball_point(cand_pts[cand_pos], r=grow_r,
                                                   workers=_worker_count())
            ci = []
            pj = []
            for local_i, hits in enumerate(neighbors):
                cp = int(cand_pos[local_i])
                for j in hits:
                    if j < wire_n:
                        if seed_mask[j]:
                            ci.append(cp); pj.append(j)
                    else:
                        other = int(j - wire_n)
                        if allowed_cand[other]:
                            ci.append(cp); pj.append(j)
            if not ci:
                continue
            ci = np.asarray(ci, dtype=np.int64)
            pj = np.asarray(pj, dtype=np.int64)
            accepted_work = np.zeros(work_pts.shape[0], dtype=bool)
            accepted_work[seed_mask] = True
            accepted_cand = np.zeros(cand_n, dtype=bool)
            for _ in range(30):
                seed_ready = accepted_work[pj]
                mask = seed_ready & ~accepted_cand[ci]
                if not np.any(mask):
                    break
                newly = np.unique(ci[mask])
                accepted_cand[newly] = True
                accepted_work[wire_n + newly] = True
            newly_accepted = accepted_cand & ~accepted_c
            if np.any(newly_accepted):
                accepted_c |= newly_accepted
                recovered = cand_global[newly_accepted]
                after[recovered] = wire_class
                report['recovered'] += int(len(recovered))
    report['changed'] = int(report['restored'] + report['recovered'])
    return after, report, wire_models


# ---------------------------------------------------------------------------
# Joint pole / conductor graph connectivity and selective recovery
# ---------------------------------------------------------------------------
def _pole_axis_distance(model, points):
    points = np.asarray(points, dtype=float)
    if not len(points):
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
    rel = points - model['origin']
    t = rel @ model['direction']
    tc = np.clip(t, model['tmin'], model['tmax'])
    attach = model['origin'] + tc[:, None] * model['direction']
    dist = np.linalg.norm(points - attach, axis=1)
    return dist, attach, t


def _connect_poles_and_wires(pole_models, wire_models, params):
    connect = float(params['connectivity_distance_m'])
    edges = []
    for wi, wm in enumerate(wire_models):
        for end_name, endpoint in (('start', wm['end_start']),
                                   ('end', wm['end_end'])):
            best = None
            for pi, pm in enumerate(pole_models):
                model = pm['model']
                dist, attach, t = _pole_axis_distance(model, endpoint.reshape(1, 3))
                d = float(dist[0])
                if d > connect:
                    continue
                top = model['origin'] + model['tmax'] * model['direction']
                # A conductor endpoint attaches near the top or upper shaft.
                if t[0] < model['tmin'] - 1.0:
                    continue
                if float(endpoint[2]) > float(top[2]) + connect:
                    continue
                if best is None or d < best[0]:
                    best = (d, pi, attach[0], float(t[0]))
            if best is not None:
                d, pi, attach, t_axis = best
                edges.append(dict(pole_index=int(pi), wire_index=int(wi),
                                  end=end_name, distance_m=float(d),
                                  attachment=[float(v) for v in attach],
                                  attachment_axis_t=float(t_axis),
                                  endpoint=[float(v) for v in endpoint]))
                pole_models[pi]['connections'] = pole_models[pi].get('connections', 0) + 1
    for pm in pole_models:
        base = float(pm.get('confidence', 0.5))
        pm['confidence'] = float(np.clip(base + 0.12 * min(2, pm.get('connections', 0)), 0.0, 1.0))
        pm['summary']['connections'] = int(pm.get('connections', 0))
        pm['summary']['confidence'] = float(pm['confidence'])
    return edges


def _joint_refine(xyz, before, after, writable, pole_models, wire_models,
                  edges, wire_class, pole_classes, candidate_classes,
                  protected_classes, ground_class, params, check_cancel):
    report = dict(recovered_poles=0, recovered_wires=0, tested_candidates=0,
                  edges=list(edges), junction_points=0)
    if not edges or not len(candidate_classes):
        return after, report
    connect = float(params['connectivity_distance_m'])
    grow = float(params['grow_radius_m'])
    cos_angle = float(np.cos(np.radians(float(params.get('tangent_consistency_deg', 35.0)))))
    anchors = []
    for edge in edges:
        anchors.append(np.asarray(edge['endpoint'], dtype=float))
        anchors.append(np.asarray(edge['attachment'], dtype=float))
    anchors = np.asarray(anchors, dtype=float)
    radius = connect + grow
    finite = np.isfinite(xyz).all(axis=1)
    cand_mask = (finite & writable & np.isin(before, list(candidate_classes))
                 & ~np.isin(after, list(protected_classes)))
    cand_global = np.flatnonzero(cand_mask)
    if not len(cand_global):
        return after, report
    lo = anchors.min(axis=0) - radius
    hi = anchors.max(axis=0) + radius
    cxy = xyz[cand_global]
    inside = np.all((cxy >= lo) & (cxy <= hi), axis=1)
    cand_global = cand_global[inside]
    if not len(cand_global):
        return after, report
    tree_anchor = cKDTree(anchors)
    d_anchor, _idx_a = tree_anchor.query(xyz[cand_global], k=1, workers=_worker_count())
    keep = np.asarray(d_anchor) <= radius
    cand_global = cand_global[keep]
    if not len(cand_global):
        return after, report
    report['tested_candidates'] = int(len(cand_global))
    # Structural seeds near the junction (already validated poles and conductors).
    struct_mask = (finite & writable & np.isin(after, list(protected_classes)))
    struct_global = np.flatnonzero(struct_mask)
    if len(struct_global):
        sxyz = xyz[struct_global]
        s_in = np.all((sxyz >= lo) & (sxyz <= hi), axis=1)
        struct_global = struct_global[s_in]
    struct_pts = xyz[struct_global] if len(struct_global) else np.empty((0, 3))
    cand_pts = xyz[cand_global]
    work = np.vstack([struct_pts, cand_pts]) if len(struct_pts) else cand_pts
    work_tree = cKDTree(work)
    cand_pca = _pca_multiscale(work_tree, cand_pts,
                               k_small=min(8, len(work)), k_large=min(20, len(work)))
    v1 = cand_pca['direction_large'] if 'direction_large' in cand_pca else cand_pca['direction']
    lin = cand_pca['linearity']
    n_c = len(cand_pts)
    pole_norm = np.full(n_c, np.inf)
    pole_target = np.full(n_c, -1, dtype=np.int64)
    pole_geom = np.zeros(n_c, dtype=bool)
    wire_norm = np.full(n_c, np.inf)
    wire_geom = np.zeros(n_c, dtype=bool)
    # Pole geometry near connected poles.
    connected_poles = sorted({int(e['pole_index']) for e in edges})
    for pi in connected_poles:
        pm = pole_models[pi]
        model = pm['model']
        t, radial, _perp = _project_pole(model, cand_pts)
        ext = max(model['slice_thickness'], 0.3)
        top_zone = t >= model['tmax'] - model['arm_zone'] - 0.5 * ext
        in_range = (t >= model['tmin'] - ext) & (t <= model['tmax'] + ext)
        shaft_ok = in_range & (radial <= model['keep_radius'] * 0.9)
        arm_ok = top_zone & (radial <= model['arm_radius']) & (lin >= 0.25)
        ok = shaft_ok | arm_ok
        if not np.any(ok):
            continue
        norm = radial / max(model['keep_radius'], 1e-6)
        better = ok & (norm < pole_norm)
        pole_norm[better] = norm[better]
        pole_target[better] = int(pm['target'])
        pole_geom |= ok
    # Conductor extension geometry near connected endpoints.
    wire_projections = []
    for edge in edges:
        wi = int(edge['wire_index'])
        wm = wire_models[wi]
        proj = _project_to_model_extended(wm, cand_pts, connect)
        endpoint_s = wm['smin'] if edge['end'] == 'start' else wm['smax']
        sign = -1.0 if edge['end'] == 'start' else 1.0
        beyond = (proj['s'] - endpoint_s) * sign
        in_ext = (beyond >= -wm['fit_tol']) & (beyond <= connect)
        dot = np.abs(np.einsum('ij,ij->i', v1, proj['tangent']))
        orient = (lin >= 0.25) & (dot >= cos_angle)
        near = proj['dist'] <= 0.40 * wm['fit_tol']
        ok = in_ext & (proj['dist'] <= 0.90 * wm['fit_tol']) & (orient | near)
        if not np.any(ok):
            continue
        norm = proj['dist'] / max(wm['fit_tol'], 1e-6)
        better = ok & (norm < wire_norm)
        wire_norm[better] = norm[better]
        wire_geom |= ok
    target = np.full(n_c, -1, dtype=np.int64)
    for i in range(n_c):
        p_ok = bool(pole_geom[i])
        w_ok = bool(wire_geom[i])
        if p_ok and w_ok:
            if pole_norm[i] < 0.6 * wire_norm[i]:
                target[i] = pole_target[i]
            elif wire_norm[i] < 0.6 * pole_norm[i]:
                target[i] = int(wire_class)
            # else ambiguous: leave unchanged
        elif p_ok:
            target[i] = pole_target[i]
        elif w_ok:
            target[i] = int(wire_class)
    if not np.any(target >= 0):
        return after, report
    # Directional region growth: junction candidates must connect to validated
    # structural points within the adaptive connectivity radius.
    n_s = len(struct_pts)
    seed_struct = np.ones(n_s, dtype=bool)
    neighbors = work_tree.query_ball_point(cand_pts, r=grow, workers=_worker_count())
    ci = []
    pj = []
    allowed = target >= 0
    lookup = np.full(len(work), -1, dtype=np.int64)
    if n_c:
        lookup[n_s:] = np.arange(n_c, dtype=np.int64)
    for i, hits in enumerate(neighbors):
        if not allowed[i]:
            continue
        for j in hits:
            if j < n_s:
                if seed_struct[j]:
                    ci.append(i); pj.append(j)
            else:
                other = int(lookup[j])
                if other >= 0 and allowed[other]:
                    ci.append(i); pj.append(j)
    if not ci:
        return after, report
    ci = np.asarray(ci, dtype=np.int64)
    pj = np.asarray(pj, dtype=np.int64)
    accepted_work = np.zeros(len(work), dtype=bool)
    accepted_work[:n_s] = True
    accepted_c = np.zeros(n_c, dtype=bool)
    for _ in range(30):
        ready = accepted_work[pj]
        mask = ready & ~accepted_c[ci] & allowed[ci]
        if not np.any(mask):
            break
        newly = np.unique(ci[mask])
        accepted_c[newly] = True
        accepted_work[n_s + newly] = True
    if np.any(accepted_c):
        idx = cand_global[accepted_c]
        tgt = target[accepted_c]
        after[idx] = tgt
        pole_hit = np.isin(tgt, list(pole_classes))
        report['recovered_poles'] += int(pole_hit.sum())
        report['recovered_wires'] += int((~pole_hit).sum())
        report['junction_points'] = int(len(idx))
    return after, report


def refine_classification(xyz, before, after, *, writable=None, ground_class=None,
                          wire_class=None, pole_classes=(), vegetation_classes=(),
                          candidate_classes=(), group_values=None, polygons=None,
                          check_cancel=lambda: None,
                          progress=lambda p, t: None):
    """Automatic post-classification geometric refinement.

    Existing classified objects and local candidate points only are processed.
    All parameters are derived automatically from the local point spacing,
    density, noise and fit residuals; no extra user parameters are required.
    """
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    after_in = np.asarray(after)
    if xyz.shape != (len(before), 3) or before.shape != after_in.shape:
        raise ValueError('Refinement XYZ and classification sizes differ.')
    work = after_in.copy()
    writable = (np.ones(len(before), dtype=bool) if writable is None
                else np.asarray(writable, dtype=bool))
    if writable.shape != before.shape:
        raise ValueError('The processing scope does not match the cloud.')
    finite = np.isfinite(xyz).all(axis=1)
    pole_set = {int(c) for c in pole_classes}
    wire_val = None if wire_class is None else int(wire_class)
    protected = set(pole_set)
    if wire_val is not None:
        protected.add(wire_val)
    protected_all = set(protected)
    if ground_class is not None:
        protected_all.add(int(ground_class))
    cand_set = {int(c) for c in candidate_classes}
    if not cand_set:
        cand_set = set(int(c) for c in np.unique(before)) - protected_all
    cand_set -= protected_all
    if vegetation_classes:
        cand_set |= {int(c) for c in vegetation_classes}
        cand_set -= protected_all
    pole_idx = np.flatnonzero(finite & writable & np.isin(work, list(pole_set))) if pole_set else np.empty(0, dtype=np.int64)
    wire_idx = (np.flatnonzero(finite & writable & (work == wire_val))
                if wire_val is not None else np.empty(0, dtype=np.int64))
    structure_idx = np.unique(np.concatenate([pole_idx, wire_idx]))
    report = dict(
        changed=0, pole=dict(changed=0, restored=0, recovered=0,
                             validated=0, uncertain=0, rejected=0,
                             groups=0, models=0, items=[]),
        wire=dict(changed=0, restored=0, recovered=0, validated=0,
                  uncertain=0, rejected=0, clusters=0, models=0,
                  items=[]),
        joint=dict(recovered_poles=0, recovered_wires=0,
                   tested_candidates=0, edges=[], junction_points=0),
        parameters={}, pole_models=0, wire_models=0,
        graph_edges=0, ground_elevation=dict(used=False),
        engine=('Native C++/OpenMP/SIMD kernels + vectorized NumPy/SciPy; host process_workers'
                if (_native is not None and _native.available())
                else 'CPU vectorized NumPy/SciPy; host process_workers'),
        native_backend=(_native.info() if _native is not None else dict(available=False)),
        coordinates_modified=False,
    )
    if not len(structure_idx):
        progress(100, 'Refinement: no pole or wire points to refine')
        return work, report
    progress(2, 'Refinement: automatic parameter estimation')
    base = estimate_refinement_parameters(xyz[structure_idx])
    pole_params = (estimate_refinement_parameters(xyz[pole_idx])
                   if len(pole_idx) else dict(base))
    wire_params = (estimate_refinement_parameters(xyz[wire_idx])
                   if len(wire_idx) else dict(base))
    joint_params = dict(base)
    joint_params['connectivity_distance_m'] = float(max(
        pole_params['connectivity_distance_m'], wire_params['connectivity_distance_m']))
    joint_params['grow_radius_m'] = float(max(
        pole_params['grow_radius_m'], wire_params['grow_radius_m']))
    report['parameters'] = dict(pole=pole_params, wire=wire_params,
                                joint=joint_params)
    # Ground elevation is reused for base reporting and support checks.
    ground_ref = None
    ground_z_fn = None
    if ground_class is not None:
        gmask = finite & ((work == int(ground_class)) | (before == int(ground_class)))
        gidx = np.flatnonzero(gmask)
        if len(gidx) >= 3:
            try:
                from .core import _ground_reference_points, _ground_surface_z
                ground_ref = _ground_reference_points(xyz[gidx])

                def ground_z_fn(xy):
                    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
                    return _ground_surface_z(ground_ref, xy, check_cancel=check_cancel)
            except Exception:
                ground_ref = None
                ground_z_fn = None
    rng = np.random.default_rng(9173)
    cand_idx = np.flatnonzero(
        finite & writable & np.isin(before, list(cand_set))
        & ~np.isin(work, list(protected_all)))
    progress(8, 'Refinement: pole occupancy, PCA and axis fitting')
    if len(pole_idx):
        work, pole_report, pole_models = _refine_poles(
            xyz, before, work, writable, pole_idx, pole_set,
            cand_idx, protected_all, group_values, pole_params, rng, check_cancel)
        report['pole'] = pole_report
        report['pole_models'] = len(pole_models)
        if ground_z_fn is not None:
            for pm in pole_models:
                model = pm['model']
                base_xy = (model['origin'] + model['tmin'] * model['direction'])[:2]
                try:
                    gz = float(ground_z_fn(base_xy.reshape(1, 2))[0])
                except Exception:
                    gz = float('nan')
                pm['summary']['ground_elevation_m'] = gz if np.isfinite(gz) else None
            report['ground_elevation'] = dict(used=True, points=int(len(ground_ref)) if ground_ref is not None else 0)
    else:
        pole_models = []
    progress(45, 'Refinement: conductor clustering, catenary fitting and growth')
    if len(wire_idx):
        wire_cand_idx = np.flatnonzero(
            finite & writable & np.isin(before, list(cand_set))
            & ~np.isin(work, list(protected_all)))
        work, wire_report, wire_models = _refine_wires(
            xyz, before, work, writable, wire_idx, wire_val,
            wire_cand_idx, protected_all, wire_params, rng, check_cancel)
        report['wire'] = wire_report
        report['wire_models'] = len(wire_models)
    else:
        wire_models = []
    progress(80, 'Refinement: joint pole and conductor connectivity')
    edges = _connect_poles_and_wires(pole_models, wire_models, joint_params) if pole_models and wire_models else []
    report['graph_edges'] = len(edges)
    if edges:
        joint_cand = np.flatnonzero(
            finite & writable & np.isin(before, list(cand_set))
            & ~np.isin(work, list(protected_all)))
        work, joint_report = _joint_refine(
            xyz, before, work, writable, pole_models, wire_models, edges,
            wire_val, pole_set, cand_set, protected_all,
            ground_class, joint_params, check_cancel)
        report['joint'] = joint_report
        for pm in pole_models:
            report['pole']['items'].append(dict(confidence=float(pm['confidence']),
                                                target=int(pm['target']),
                                                connections=int(pm.get('connections', 0))))
    # Report changed indices only; coordinates and point attributes are untouched.
    report['changed'] = int(np.count_nonzero(work != after_in))
    if _native is not None:
        report['native_backend'] = _native.info()
    progress(100, f'Refinement complete: {report["changed"]:,} class changes')
    return work, report

