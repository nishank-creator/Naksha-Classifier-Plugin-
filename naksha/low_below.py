"""Robust Low Point and Below Surface classification.

The plugin keeps the existing controls and pass structure.
This module replaces the plain lowest-tier low-point test and ordinary
least-squares below-surface fit with robust, adaptive geometry:

Low Points
    k-nearest local robust plane (MAD / IQR scale, IRLS Tukey weights),
    slope-compensated residual, local spacing/slope adaptive threshold,
    multi-scale coarse-surface validation, neighbourhood support checks and
    spatial connectivity validation.  Small compact low clusters are kept;
    extended terrain features (drainage channels, trenches, depressions,
    steep slopes and vegetation/ground scatter) are protected.  Existing
    low-class points that are valid terrain are restored to the local source
    class.

Below Surface
    A validated-ground TIN is used when available; before ground
    classification a temporary lower-envelope terrain surface is built from
    reliable local surface candidates after low-outlier removal.  Signed
    residuals are tested with adaptive thresholds from robust local
    roughness, slope, spacing, interpolation uncertainty and noise.  TIN
    support (gaps, cliffs, bridges), connected group validation and selective
    local TIN refinement in ambiguous areas protect valid terrain and leave
    unsupported or uncertain points unchanged.
"""
from __future__ import annotations

import itertools
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from . import threads


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------
def _finite_tags(xyz):
    return np.isfinite(xyz).all(axis=1)


def _check_stop(check_cancel):
    if check_cancel is None:
        return False
    try:
        return bool(check_cancel())
    except Exception:
        return False


def _sample_spacing(xy, max_sample=20000):
    """Deterministic median nearest-neighbour spacing of a 2D point set."""
    pts = np.asarray(xy, dtype=float)
    n = len(pts)
    if n < 2:
        return 1.0
    count = min(n, int(max_sample))
    idx = np.linspace(0, n - 1, count).astype(np.intp)
    sample = pts[idx]
    try:
        tree = cKDTree(pts)
        d, _ = tree.query(sample, k=min(2, n), workers=threads.count())
        if np.ndim(d) == 2:
            d = d[:, 1]
        d = np.asarray(d, dtype=float)
        d = d[np.isfinite(d) & (d > 1e-9)]
        if len(d):
            return float(np.median(d))
    except Exception:
        pass
    return 1.0


def _cell_keys(points, cell):
    xy = np.asarray(points[:, :2], dtype=float)
    origin = xy.min(axis=0)
    ix = np.floor((xy[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - origin[1]) / cell).astype(np.int64)
    ny = int(iy.max()) + 1 if len(iy) else 1
    nx = int(ix.max()) + 1 if len(ix) else 1
    keys = ix * ny + iy
    return keys, nx, ny, origin


def _cell_mean(points, cell):
    """Cell centroid / mean elevation aggregation with a compact cell map."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if not n:
        empty = np.empty((0, 3), dtype=float)
        meta = {'mode': 'empty', 'origin': np.zeros(2), 'cell': float(cell),
                'ny': 1, 'compact': np.empty(0, dtype=np.int64)}
        return empty, np.empty(0, dtype=np.int64), meta
    # Guard against silly cell sizes.
    cell = max(float(cell), 1e-6)
    keys, nx, ny, origin = _cell_keys(pts, cell)
    grid = nx * ny
    if grid <= max(1_000_000, 10 * n) and grid <= 80_000_000:
        cid = keys
        count = np.bincount(cid, minlength=grid)
        nz = np.flatnonzero(count > 0)
        sx = np.bincount(cid, weights=pts[:, 0], minlength=grid)[nz]
        sy = np.bincount(cid, weights=pts[:, 1], minlength=grid)[nz]
        sz = np.bincount(cid, weights=pts[:, 2], minlength=grid)[nz]
        cnt = count[nz].astype(float)
        out = np.column_stack([sx / cnt, sy / cnt, sz / cnt])
        compact = np.full(grid, -1, dtype=np.int64)
        compact[nz] = np.arange(len(nz), dtype=np.int64)
        meta = {'mode': 'dense', 'nx': nx, 'ny': ny, 'origin': origin,
                'cell': cell, 'compact': compact}
        return out, count[nz], meta
    uniq, inv = np.unique(keys, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).reshape(-1)
    count = np.bincount(inv, minlength=len(uniq))
    cnt = count.astype(float)
    sx = np.bincount(inv, weights=pts[:, 0], minlength=len(uniq))
    sy = np.bincount(inv, weights=pts[:, 1], minlength=len(uniq))
    sz = np.bincount(inv, weights=pts[:, 2], minlength=len(uniq))
    out = np.column_stack([sx / cnt, sy / cnt, sz / cnt])
    meta = {'mode': 'keys', 'keys': uniq, 'ny': ny, 'origin': origin,
            'cell': cell}
    return out, count, meta


def _cell_q20_surface(points, cell):
    """Lower-envelope (20th percentile) cell surface samples with source index."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if not n:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=np.intp), {
            'mode': 'empty', 'origin': np.zeros(2), 'cell': float(cell),
            'ny': 1, 'compact': np.empty(0, dtype=np.int64)}
    cell = max(float(cell), 1e-6)
    keys, nx, ny, origin = _cell_keys(pts, cell)
    if n <= 2_500_000:
        order = np.lexsort((pts[:, 2], keys))
        k_s = keys[order]
        first = np.r_[True, k_s[1:] != k_s[:-1]]
        starts = np.flatnonzero(first)
        ends = np.r_[starts[1:], n]
        counts = ends - starts
        rank = np.rint(0.20 * (counts - 1)).astype(np.int64)
        rank = np.clip(rank, 0, counts - 1)
        sel = order[starts + rank]
        # A cell map is kept so callers can leave out a candidate's own cell.
        uniq_keys = k_s[starts]
        meta = {'mode': 'keys', 'keys': uniq_keys, 'ny': ny,
                'origin': origin, 'cell': cell}
        return pts[sel], sel, meta
    # Very large clouds: cell minimum after low-class removal is already a
    # clean terrain envelope; avoid a full-cloud lexsort.
    grid = nx * ny
    if grid <= 80_000_000:
        cid = keys
        min_z = np.full(grid, np.inf, dtype=float)
        np.minimum.at(min_z, cid, pts[:, 2])
        valid_cells = np.flatnonzero(np.isfinite(min_z))
        at_min = pts[:, 2] <= min_z[cid] + 1e-12
        cand = np.flatnonzero(at_min)
        idx_min = np.full(grid, n, dtype=np.int64)
        np.minimum.at(idx_min, cid[cand], cand.astype(np.int64))
        sel = idx_min[valid_cells]
        sel = sel[sel < n]
        count = np.bincount(cid, minlength=grid)
        compact = np.full(grid, -1, dtype=np.int64)
        compact[valid_cells] = np.arange(len(valid_cells), dtype=np.int64)
        meta = {'mode': 'dense', 'nx': nx, 'ny': ny, 'origin': origin,
                'cell': cell, 'compact': compact}
        return pts[sel], sel, meta
    uniq, inv = np.unique(keys, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).reshape(-1)
    min_z = np.full(len(uniq), np.inf, dtype=float)
    np.minimum.at(min_z, inv, pts[:, 2])
    at_min = pts[:, 2] <= min_z[inv] + 1e-12
    cand = np.flatnonzero(at_min)
    idx_min = np.full(len(uniq), n, dtype=np.int64)
    np.minimum.at(idx_min, inv[cand], cand.astype(np.int64))
    sel = idx_min[idx_min < n]
    meta = {'mode': 'keys', 'keys': uniq, 'ny': ny, 'origin': origin,
            'cell': cell}
    return pts[sel], sel, meta


def _map_cells(xy, meta):
    xy = np.asarray(xy, dtype=float)
    out = np.full(len(xy), -1, dtype=np.int64)
    if not len(xy) or meta.get('mode') in ('empty', None):
        return out
    origin = meta['origin']; cell = meta['cell']; ny = meta['ny']
    ix = np.floor((xy[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - origin[1]) / cell).astype(np.int64)
    if meta['mode'] == 'dense':
        nx = meta.get('nx', ny)
        inside = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        cid = np.clip(ix * ny + iy, 0, len(meta['compact']) - 1)
        mapped = meta['compact'][cid]
        out[inside] = mapped[inside]
        return out
    keys = ix * ny + iy
    uniq = meta['keys']
    pos = np.searchsorted(uniq, keys)
    pos_c = np.clip(pos, 0, max(len(uniq) - 1, 0))
    ok = (pos < len(uniq))
    if len(uniq):
        ok &= uniq[pos_c] == keys
    out[ok] = pos_c[ok]
    return out


def _row_sorted_stats(values, valid):
    """Median/quantiles from a sorted valid-valued matrix (NaNs at the end)."""
    n = valid.sum(axis=1)
    safe = np.where(valid, values, np.nan)
    s = np.sort(safe, axis=1)
    out = {}
    for q in (0.10, 0.12, 0.20, 0.25, 0.40, 0.45, 0.50, 0.60, 0.75, 0.80, 0.90):
        idx = np.clip(np.floor(q * np.maximum(n - 1, 0)).astype(np.int64), 0,
                      max(s.shape[1] - 1, 0))
        out[q] = np.take_along_axis(s, idx[:, None], axis=1)[:, 0]
    out['min'] = s[:, 0] if s.shape[1] else np.full(len(s), np.nan)
    max_idx = np.clip(n - 1, 0, max(s.shape[1] - 1, 0))
    out['max'] = np.take_along_axis(s, max_idx[:, None], axis=1)[:, 0]
    return out, s, n


def _plane_metrics_batches(q_xy, q_z, tree, ctx_xyz, k, *, radius=None, inner=0.,
                           exclude_idx=None, batch_size=32768, workers=-1,
                           check_cancel=None):
    """Yield robust local plane metrics for batches of query points.

    Fits z = a + b*(x-qx) + c*(y-qy) with Tukey-biweight IRLS.  The plane
    value at the query is ``a``.  Returns local slope, robust vertical sigma
    (MAD / IQR), inlier fraction, support counts and local spacing.
    """
    workers = threads.count() if workers == -1 else workers
    q_xy = np.asarray(q_xy, dtype=float)
    q_z = np.asarray(q_z, dtype=float)
    ctx_xyz = np.asarray(ctx_xyz, dtype=float)
    m = len(ctx_xyz)
    total = len(q_xy)
    if not total or m < 3:
        return
    has_exclude = exclude_idx is not None and np.any(np.asarray(exclude_idx) >= 0)
    k_req = min(int(k) + (1 if has_exclude else 0), m)
    k_req = max(3, k_req)
    step = max(1, int(batch_size))
    for start in range(0, total, step):
        if _check_stop(check_cancel):
            return
        stop = min(start + step, total)
        qxy = q_xy[start:stop]
        qz = q_z[start:stop]
        b = stop - start
        if k_req == 1:
            dist, idx = tree.query(qxy, k=1, distance_upper_bound=np.inf,
                                   workers=workers)
            dist = np.asarray(dist).reshape(b, 1)
            idx = np.asarray(idx).reshape(b, 1)
        else:
            dist, idx = tree.query(
                qxy, k=k_req,
                distance_upper_bound=(np.inf if radius is None else float(radius)),
                workers=workers)
            dist = np.asarray(dist).reshape(b, k_req)
            idx = np.asarray(idx).reshape(b, k_req)
        idx_c = np.clip(idx, 0, m - 1)
        valid = idx < m
        valid &= np.isfinite(dist) & (dist >= inner)
        if radius is not None:
            valid &= dist <= float(radius) + 1e-12
        if exclude_idx is not None:
            ex = np.asarray(exclude_idx[start:stop], dtype=np.int64)
            valid &= idx != ex[:, None]
        if k_req > int(k):
            # Keep at most k nearest valid neighbours (extra query col was
            # only requested in case the candidate itself was present).
            rank = np.cumsum(valid, axis=1)
            valid &= rank <= int(k)
        n = valid.sum(axis=1)
        pts = ctx_xyz[idx_c]
        dx = np.where(valid, pts[:, :, 0] - qxy[:, 0, None], 0.0)
        dy = np.where(valid, pts[:, :, 1] - qxy[:, 1, None], 0.0)
        zz = np.where(valid, pts[:, :, 2], 0.0)

        # Local planarity / geometry check (XY cannot be collinear).
        sxx = np.einsum('nk,nk->n', np.where(valid, dx * dx, 0.0), np.ones_like(dx))
        syy = np.einsum('nk,nk->n', np.where(valid, dy * dy, 0.0), np.ones_like(dy))
        sxy = np.einsum('nk,nk->n', np.where(valid, dx * dy, 0.0), np.ones_like(dx))
        det = sxx * syy - sxy * sxy
        geom_ok = (n >= 3) & (sxx > 1e-12) & (syy > 1e-12) & \
                  (det > 1e-7 * np.maximum(sxx * syy, 1e-18))

        def solve_w(w):
            sw = w.sum(axis=1)
            a00 = sw
            a01 = np.einsum('nk,nk->n', w, dx)
            a02 = np.einsum('nk,nk->n', w, dy)
            a11 = np.einsum('nk,nk->n', w, dx * dx)
            a12 = np.einsum('nk,nk->n', w, dx * dy)
            a22 = np.einsum('nk,nk->n', w, dy * dy)
            b0 = np.einsum('nk,nk->n', w, zz)
            b1 = np.einsum('nk,nk->n', w, dx * zz)
            b2 = np.einsum('nk,nk->n', w, dy * zz)
            A = np.empty((b, 3, 3), dtype=float)
            A[:, 0, 0] = a00; A[:, 0, 1] = a01; A[:, 0, 2] = a02
            A[:, 1, 0] = a01; A[:, 1, 1] = a11; A[:, 1, 2] = a12
            A[:, 2, 0] = a02; A[:, 2, 1] = a12; A[:, 2, 2] = a22
            rhs = np.stack([b0, b1, b2], axis=1)
            ridge = 1e-8 * np.maximum(np.maximum(a11, a22), 1.0)
            A[:, 1, 1] += ridge
            A[:, 2, 2] += ridge
            A[:, 0, 0] += 1e-9
            bad = ~geom_ok | ~np.isfinite(sw) | (sw <= 0.0)
            A[bad] = np.eye(3)
            rhs[bad] = 0.0
            try:
                coef = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                coef = np.zeros((b, 3), dtype=float)
                for row in range(b):
                    try:
                        coef[row] = np.linalg.solve(A[row], rhs[row])
                    except Exception:
                        coef[row] = 0.0
            return coef

        def residuals(coef):
            pred = coef[:, 0, None] + coef[:, 1, None] * dx + coef[:, 2, None] * dy
            return np.where(valid, zz - pred, 0.0)

        def robust_stats(resid, mask=None):
            use = valid if mask is None else (mask & valid)
            stats, sorted_r, nv = _row_sorted_stats(resid, use)
            med = stats[0.50]
            absdev = np.where(use, np.abs(resid - med[:, None]), np.nan)
            sdev = np.sort(absdev, axis=1)
            mad_idx = np.clip(np.floor(0.5 * np.maximum(nv - 1, 0)).astype(np.int64),
                              0, max(sdev.shape[1] - 1, 0))
            mad = np.take_along_axis(sdev, mad_idx[:, None], axis=1)[:, 0]
            # MAD is the robust scale (resistant to roof/canopy or slope-break
            # tails).  q25/q75 remain available as diagnostics but the IQR is
            # not used as a scale floor: q75 is polluted when 25-40% of the
            # neighbourhood lies on a roof or across a terrain break.
            sigma = np.maximum(1.4826 * np.nan_to_num(mad, nan=0.0), 1e-6)
            return med, sigma, stats

        # Initial fit uses the lower-middle elevation band (q10..q45) so high
        # roofs/canopy and low outlier groups cannot tilt the first plane.
        zinit, _zsort, _nv0 = _row_sorted_stats(zz, valid)
        if np.any(valid):
            lo = np.nan_to_num(zinit[0.10], nan=np.inf)
            hi = np.nan_to_num(zinit[0.45], nan=-np.inf)
            init = valid & (zz >= lo[:, None] - 1e-12) & (zz <= hi[:, None] + 1e-12)
            few_init = init.sum(axis=1) < 4
            if np.any(few_init):
                init[few_init] = valid[few_init]
        else:
            init = valid.copy()
        w = init.astype(float)
        coef = solve_w(w)
        for _ in range(3):
            resid = residuals(coef)
            stats_mask = valid & (w > 0)
            few_stats = stats_mask.sum(axis=1) < 4
            if np.any(few_stats):
                stats_mask[few_stats] = valid[few_stats]
            _med, sigma, _stats = robust_stats(resid, stats_mask)
            scale = 3.5 * sigma
            u = np.where(valid, resid / np.maximum(scale[:, None], 1e-12), 0.0)
            w_new = np.where(valid & (np.abs(u) < 1.0),
                             (1.0 - u * u) ** 2, 0.0)
            # Keep at least a terrain band in every fit.
            few = (w_new > 0).sum(axis=1) < 3
            if np.any(few):
                w_new[few] = init[few].astype(float)
            w = w_new
            coef = solve_w(w)
        resid = residuals(coef)
        med_r, sigma, rstats = robust_stats(resid, valid)
        zstats, _zsorted, _nv = _row_sorted_stats(zz, valid)
        # Local distance / support properties.
        dvalid = np.where(valid, dist, 0.0)
        dmax = dvalid.max(axis=1)
        spacing = np.maximum(1.2 * dmax / np.sqrt(np.maximum(n, 1)), 1e-6)
        z_range = np.maximum(zstats['max'] - zstats['min'], 0.0)
        z_range = np.nan_to_num(z_range, nan=0.0)
        inlier_tol = np.maximum(3.0 * sigma, 1e-5)
        inliers = valid & (np.abs(resid - med_r[:, None]) <= inlier_tol[:, None])
        inlier_frac = inliers.sum(axis=1) / np.maximum(n, 1)
        plane_z = coef[:, 0]
        slope = np.hypot(coef[:, 1], coef[:, 2])
        ok = geom_ok & (n >= 3) & np.isfinite(plane_z) & np.isfinite(slope) & \
             np.isfinite(sigma) & np.isfinite(inlier_frac)
        # Invalid rows are masked for callers.
        metrics = {
            'ok': ok, 'plane_z': plane_z, 'slope': slope, 'sigma': sigma,
            'n': n, 'inlier_frac': inlier_frac,
            'spacing': spacing, 'dmax': dmax, 'z_range': z_range,
            'z_median': zstats[0.50], 'z_q25': zstats[0.25],
            'z_q75': zstats[0.75], 'z_q20': zstats[0.20],
            'z_q80': zstats[0.80],
        }
        yield start, stop, metrics, resid, valid


def _quadratic_surface_batches(q_xy, tree, ctx_xyz, k, *, exclude_idx=None,
                               batch_size=8192, workers=-1, check_cancel=None):
    """Batched robust local quadratic fit for curved terrain roughness.

    A plane's MAD is inflated by smooth valley/hill curvature; the quadratic
    residual isolates measurement noise and micro-roughness.  The quadratic
    value at the query (intercept of the centred basis) is also a better local
    reference on curved terrain than a plane.
    """
    workers = threads.count() if workers == -1 else workers
    q_xy = np.asarray(q_xy, dtype=float)
    ctx_xyz = np.asarray(ctx_xyz, dtype=float)
    m = len(ctx_xyz)
    total = len(q_xy)
    if total < 1 or m < 8:
        return
    has_exclude = exclude_idx is not None and np.any(np.asarray(exclude_idx) >= 0)
    k_req = min(int(k) + (1 if has_exclude else 0), m)
    k_req = max(8, k_req)
    step = max(1, int(batch_size))
    for start in range(0, total, step):
        if _check_stop(check_cancel):
            return
        stop = min(start + step, total)
        qxy = q_xy[start:stop]
        b = stop - start
        if k_req == 1:
            dist, idx = tree.query(qxy, k=1, workers=workers)
            dist = np.asarray(dist).reshape(b, 1)
            idx = np.asarray(idx).reshape(b, 1)
        else:
            dist, idx = tree.query(qxy, k=k_req, workers=workers)
            dist = np.asarray(dist).reshape(b, k_req)
            idx = np.asarray(idx).reshape(b, k_req)
        idx_c = np.clip(idx, 0, m - 1)
        valid = idx < m
        valid &= np.isfinite(dist)
        if exclude_idx is not None:
            ex = np.asarray(exclude_idx[start:stop], dtype=np.int64)
            valid &= idx != ex[:, None]
        if k_req > int(k):
            rank = np.cumsum(valid, axis=1)
            valid &= rank <= int(k)
        n = valid.sum(axis=1)
        pts = ctx_xyz[idx_c]
        dx = np.where(valid, pts[:, :, 0] - qxy[:, 0, None], 0.0)
        dy = np.where(valid, pts[:, :, 1] - qxy[:, 1, None], 0.0)
        zz = np.where(valid, pts[:, :, 2], 0.0)
        dmax_row = np.where(valid, np.hypot(dx, dy), 0.0).max(axis=1)
        scale = np.maximum(dmax_row, 1e-6)
        sx = dx / scale[:, None]
        sy = dy / scale[:, None]
        sxx = sx * sx; syy = sy * sy; sxy = sx * sy
        geom = (n >= 8) & (dmax_row > 1e-9)
        # XY geometry check for a well-posed quadratic surface.
        mxx = np.einsum('nk,nk->n', np.where(valid, sx * sx, 0.0), np.ones_like(sx))
        myy = np.einsum('nk,nk->n', np.where(valid, sy * sy, 0.0), np.ones_like(sy))
        mxy = np.einsum('nk,nk->n', np.where(valid, sx * sy, 0.0), np.ones_like(sx))
        geom &= (mxx * myy - mxy * mxy) > 1e-7 * np.maximum(mxx * myy, 1e-18)
        cols = (np.ones_like(sx), sx, sy, sxx, syy, sxy)

        def solve_w(w):
            A = np.empty((b, 6, 6), dtype=float)
            rhs = np.empty((b, 6), dtype=float)
            for i in range(6):
                rhs[:, i] = np.einsum('nk,nk->n', w * cols[i], zz)
                for j in range(i, 6):
                    val = np.einsum('nk,nk->n', w * cols[i], cols[j])
                    A[:, i, j] = val; A[:, j, i] = val
            ridge = 1e-8 * np.maximum(np.max(np.diagonal(A, axis1=1, axis2=2), axis=1), 1.0)
            for i in range(1, 6):
                A[:, i, i] += ridge
            A[:, 0, 0] += 1e-9
            bad = ~geom | (A[:, 0, 0] <= 0.0)
            A[bad] = np.eye(6); rhs[bad] = 0.0
            try:
                coef = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                coef = np.zeros((b, 6), dtype=float)
                for row in range(b):
                    try:
                        coef[row] = np.linalg.solve(A[row], rhs[row])
                    except Exception:
                        coef[row] = 0.0
            return coef

        def residuals(coef):
            pred = np.zeros_like(zz)
            for i in range(6):
                pred += coef[:, i, None] * cols[i]
            return np.where(valid, zz - pred, 0.0)

        def robust_sigma(resid):
            stats, sorted_r, nv = _row_sorted_stats(resid, valid)
            med = stats[0.50]
            absdev = np.where(valid, np.abs(resid - med[:, None]), np.nan)
            sdev = np.sort(absdev, axis=1)
            idxm = np.clip(np.floor(0.5 * np.maximum(nv - 1, 0)).astype(np.int64),
                           0, max(sdev.shape[1] - 1, 0))
            mad = np.take_along_axis(sdev, idxm[:, None], axis=1)[:, 0]
            return med, np.maximum(1.4826 * np.nan_to_num(mad, nan=0.0), 1e-6)

        w = valid.astype(float)
        coef = solve_w(w)
        for _ in range(2):
            resid = residuals(coef)
            med, sig = robust_sigma(resid)
            scale_u = 3.5 * sig
            u = np.where(valid, resid / np.maximum(scale_u[:, None], 1e-12), 0.0)
            w_new = np.where(valid & (np.abs(u) < 1.0), (1.0 - u * u) ** 2, 0.0)
            few = (w_new > 0).sum(axis=1) < 8
            if np.any(few):
                w_new[few] = valid[few].astype(float)
            w = w_new
            coef = solve_w(w)
        resid = residuals(coef)
        _med, sig = robust_sigma(resid)
        qz = coef[:, 0]
        ok = geom & (n >= 8) & np.isfinite(qz) & np.isfinite(sig)
        qm = {'ok': ok, 'qz': qz, 'sigma': sig, 'n': n}
        yield start, stop, qm, resid, valid


def _groups(labels):
    """Member positions of each label, labels ascending, positions ascending."""
    if not len(labels):
        return []
    order = np.argsort(labels, kind='stable')
    ordered = np.asarray(labels)[order]
    return np.split(order, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1)


def _terrain_like_components(src_xyz, seed_local_idx, connect_dist, z_band,
                             max_group, extent_cap, temporary=False):
    """Find seeds that belong to extended same-elevation terrain features.

    Source points near each seed at a similar elevation are included, even if
    they are not candidates.  A narrow trench/depression floor therefore
    connects as one long feature, while a compact below-noise cluster stays a
    small component.
    """
    src_xyz = np.asarray(src_xyz, dtype=float)
    n_src = len(src_xyz)
    out = np.zeros(n_src, dtype=bool)
    if not len(seed_local_idx) or n_src == 0:
        return out, 0
    seed_local_idx = np.asarray(seed_local_idx, dtype=np.int64)
    tree = cKDTree(src_xyz[:, :2])
    kq = int(min(64, n_src))
    dist, nb = tree.query(
        src_xyz[seed_local_idx, :2], k=kq,
        distance_upper_bound=(2.0 if temporary else 1.0) * max(float(connect_dist), 1e-6), workers=threads.count())
    if kq == 1:
        nb = np.asarray(nb).reshape(-1, 1)
    else:
        nb = np.asarray(nb).reshape(len(seed_local_idx), kq)
    valid = nb < n_src
    union = np.unique(np.concatenate([seed_local_idx,
                                      nb[valid].astype(np.int64)]))
    if len(union) == 1:
        return out, 0
    xy_u = src_xyz[union, :2]
    z_u = src_xyz[union, 2]
    try:
        utree = cKDTree(xy_u)
        pairs = utree.query_pairs(r=float(connect_dist), output_type='ndarray')
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if len(pairs):
            dz = np.abs(z_u[pairs[:, 0]] - z_u[pairs[:, 1]])
            pairs = pairs[dz <= float(z_band)]
    except Exception:
        pairs = np.empty((0, 2), dtype=np.int64)
    labels, _ = _component_labels(len(union), pairs)
    seeds = set(map(int, seed_local_idx))
    rejected_components = 0
    for comp in _groups(labels):
        xy_c = xy_u[comp]
        span = np.hypot(np.ptp(xy_c[:, 0]), np.ptp(xy_c[:, 1])) if len(comp) > 1 else 0.0
        # Long linear floors may have gaps between anomalous samples.
        linear = False
        if temporary and len(comp) >= 5 and span >= 2.5 * connect_dist:
            spread = np.linalg.eigvalsh(np.cov(xy_c.T))
            linear = spread[0] < 0.04 * spread[1]
        if linear or len(comp) > max_group or span > extent_cap:
            rejected_components += 1
            for pos in comp:
                g = int(union[pos])
                # Only seeds need marking; terrain supports are not candidates.
                if g in seeds:
                    out[g] = True
    return out, rejected_components


def _robust_surface_from_xyz(points, cell):
    """Simple cell lower-envelope surface (used for coarse low validation)."""
    pts = np.asarray(points, dtype=float)
    if not len(pts):
        return np.empty((0, 3)), np.empty(0, dtype=np.int64), {
            'mode': 'empty', 'origin': np.zeros(2), 'cell': float(cell),
            'ny': 1, 'compact': np.empty(0, dtype=np.int64)}
    return _cell_mean(pts, cell)


def _component_labels(n, pairs):
    """Deterministic connected-component labels from undirected edges."""
    if n <= 0:
        return np.empty(0, dtype=np.int64), []
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        if len(pairs):
            mat = coo_matrix((np.ones(len(pairs), dtype=np.int8),
                              (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, labels = connected_components(mat, directed=False)
        else:
            labels = np.arange(n, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)
        return labels, []
    except Exception:
        parent = np.arange(n, dtype=np.int64)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in pairs:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
        labels = np.array([find(i) for i in range(n)], dtype=np.int64)
        # Compact in deterministic order.
        uniq, inv = np.unique(labels, return_inverse=True)
        return inv.astype(np.int64), []


def _connectivity(xy, dist, component_indices=None):
    """Connected-component labels for points connected within ``dist``."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    try:
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=max(float(dist), 1e-9), output_type='ndarray')
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    except Exception:
        pairs = np.empty((0, 2), dtype=np.int64)
    labels, _ = _component_labels(n, pairs)
    return labels


def _infer_classes(xyz, before, q_idx, from_classes, tree, ctx_idx, radius,
                   default_class=None):
    """Majority source class near the same terrain elevation for restoration."""
    q_idx = np.asarray(q_idx, dtype=np.intp)
    out = {}
    if not len(q_idx) or len(ctx_idx) < 1:
        if default_class is not None:
            for i in q_idx:
                out[int(i)] = int(default_class)
        return out
    src_set = set(map(int, from_classes)) if from_classes is not None else None
    k = min(32, len(ctx_idx))
    q_xy = xyz[q_idx, :2]
    try:
        dist, nb = tree.query(q_xy, k=k,
                              distance_upper_bound=max(float(radius), 1e-6),
                              workers=threads.count())
    except Exception:
        dist = np.full((len(q_idx), k), np.inf)
        nb = np.full((len(q_idx), k), len(ctx_idx), dtype=np.int64)
    dist = np.asarray(dist).reshape(len(q_idx), k)
    nb = np.asarray(nb).reshape(len(q_idx), k)
    band = max(0.75, 0.15 * float(radius))
    for row, gi in enumerate(q_idx):
        valid = nb[row] < len(ctx_idx)
        if src_set is None:
            classes_ok = np.ones(len(ctx_idx), dtype=bool)
        else:
            classes_ok = np.isin(before[ctx_idx], list(src_set))
        sel = valid.copy()
        if sel.any():
            gsel = ctx_idx[nb[row, sel]]
            keep = classes_ok[nb[row, sel]]
            # Prefer points of the source class near the candidate elevation.
            zok = np.abs(xyz[gsel, 2] - xyz[gi, 2]) <= band
            pool = gsel[keep & zok]
            if not len(pool):
                pool = gsel[keep]
            if len(pool):
                vals, counts = np.unique(before[pool], return_counts=True)
                # Highest count, ties broken by smallest class code.
                best = np.lexsort((vals, -counts))[0]
                out[int(gi)] = int(vals[best])
                continue
        if default_class is not None:
            out[int(gi)] = int(default_class)
    return out


# ---------------------------------------------------------------------------
# Low Points
# ---------------------------------------------------------------------------
def _screen_below(ref_surface, xyz, eval_idx, n_new, floor, sample_size=100_000):
    """Rows of ``eval_idx`` that need the full surface test.

    The reference height is never above the TIN and the threshold is never
    below ``floor``, so a new candidate within 0.35 * floor of the TIN, or
    above it, or outside it, cannot be flagged or seed a component.  Existing
    below-surface points are always tested, as is an even sample of the new
    candidates for the threshold statistics.
    """
    need = np.ones(len(eval_idx), dtype=bool)
    for start in range(0, n_new, 500_000):
        idx = eval_idx[start:min(start + 500_000, n_new)]
        points = xyz[idx]
        tin = ref_surface.query_tin(points[:, :2])
        need[start:start + len(idx)] = points[:, 2] - tin <= -0.35 * floor
    sample = np.arange(0, n_new, max(1, n_new // sample_size))
    need[sample] = True
    return np.flatnonzero(need), sample


def _chunk_workers():
    return threads.count()

def _merge_lowest(a, b):
    """K smallest of two (nx, ny, K) stacks of ascending elevations."""
    return np.sort(np.concatenate([a, b], axis=2), axis=2)[:, :, :a.shape[2]]


def _window_lowest(grid, half, axis):
    """K lowest elevations over the cells within +-half along one axis."""
    width = 2 * half + 1
    pad = [(0, 0), (0, 0), (0, 0)]
    pad[axis] = (half, half)
    block = np.pad(grid, pad, constant_values=np.inf)
    n = grid.shape[axis]
    out, offset, size = None, 0, 1
    take = lambda a, start: a.take(np.arange(start, start + n), axis=axis)
    while size <= width:
        # Non-overlapping power-of-two pieces: no point is counted twice.
        if width & size:
            piece = take(block, offset)
            out = piece if out is None else _merge_lowest(out, piece)
            offset += size
        if size * 2 <= width:
            shifted = np.full_like(block, np.inf)
            keep = block.shape[axis] - size
            index = [slice(None)] * 3
            index[axis] = slice(0, keep)
            source = [slice(None)] * 3
            source[axis] = slice(size, None)
            shifted[tuple(index)] = block[tuple(source)]
            block = _merge_lowest(block, shifted)
        size *= 2
    return out


def _terrain_trend(local, cell=2.0):
    """Broad terrain elevation under each point: the median of neighbouring
    lowest-per-cell elevations, interpolated between cell centres.  A median
    follows slopes and ignores isolated low noise and sparse canopy."""
    from scipy.ndimage import distance_transform_edt, grey_opening, median_filter
    span = local[:, :2].max(axis=0)
    cell = max(cell, float(np.sqrt(max(span[0] * span[1], 1.0) / 4_000_000.0)))
    shape = (span / cell).astype(np.int64) + 1
    ij = (local[:, :2] / cell).astype(np.int64)
    grid = np.full(int(shape[0] * shape[1]), np.inf)
    np.minimum.at(grid, ij[:, 0] * shape[1] + ij[:, 1], local[:, 2])
    grid = grid.reshape(int(shape[0]), int(shape[1]))
    empty = ~np.isfinite(grid)
    if empty.any():
        near = distance_transform_edt(empty, return_distances=False, return_indices=True)
        grid = grid[tuple(near)]
    trend = median_filter(grid, size=5, mode='nearest')
    # A wide roof has no terrain below it, so its cells stand above the
    # surroundings.  Opening keeps slopes and removes such raised blocks.
    opened = grey_opening(trend, size=13, mode='nearest')
    return np.where(trend - opened > 2.0, opened, trend), cell


def _low_point_groups(xyz, ctx_idx, query_idx, group_limit, more_than, within,
                      check_cancel, progress):
    """Low Points: a group of at most ``group_limit`` points lying
    more than ``more_than`` below every other point within ``within``.

    Returns (low, window_values, query_cell) for ``query_idx``.  The search
    window is the square with the same area as the ``within`` circle.
    """
    pts = xyz[ctx_idx]
    origin = pts.min(axis=0)
    cell = max(within / 10.0, 0.1)
    span = pts[:, :2].max(axis=0) - origin[:2]
    cell = max(cell, float(np.sqrt(max(span[0] * span[1], 1.0) / 8_000_000.0)))
    half = max(1, int(round((within * np.sqrt(np.pi) / cell - 1.0) / 2.0)))
    shape = (span / cell).astype(np.int64) + 1
    levels = int(group_limit) + 1

    ij = ((pts[:, :2] - origin[:2]) / cell).astype(np.int64)
    key = ij[:, 0] * shape[1] + ij[:, 1]
    local = pts - origin
    trend, trend_cell = _terrain_trend(local)

    def detrended(p):
        from scipy.ndimage import map_coordinates
        at = (p[:, :2] / trend_cell - 0.5).T
        return (p[:, 2] - map_coordinates(trend, at, order=1, mode='nearest')).astype(np.float32)

    z = detrended(local)
    del local
    order = np.lexsort((z, key))
    key, z = key[order], z[order]
    first = np.r_[True, key[1:] != key[:-1]]
    rank = np.arange(len(key)) - np.flatnonzero(first)[np.cumsum(first) - 1]
    keep = rank < levels
    grid = np.full((int(shape[0]), int(shape[1]), levels), np.inf, np.float32)
    flat = grid.reshape(-1, levels)
    flat[key[keep], rank[keep]] = z[keep]
    del ij, key, z, order, first, rank, keep, pts
    progress(30, 'Low Points: searching neighbourhoods')
    if _check_stop(check_cancel):
        return None
    grid = _window_lowest(grid, half, 0)
    progress(55, 'Low Points: searching neighbourhoods')
    if _check_stop(check_cancel):
        return None
    grid = _window_lowest(grid, half, 1)

    q = ((xyz[query_idx, :2] - origin[:2]) / cell).astype(np.int64)
    np.clip(q, 0, shape - 1, out=q)
    values = grid.reshape(-1, levels)[q[:, 0] * shape[1] + q[:, 1]]
    qz = detrended(xyz[query_idx] - origin)
    # Low: no more than ``group_limit`` points of the neighbourhood lie below
    # this point plus ``more_than``.  Real low noise is often spread in depth,
    # so no empty band between the noise points themselves is required.
    upper = values[:, group_limit]
    low = np.isfinite(upper) & (upper - qz > more_than)
    # Points already in the destination class are not in the context, so one
    # fewer neighbour may sit below them.
    existing = ~np.isin(query_idx, ctx_idx, assume_unique=True)
    upper = values[existing, group_limit - 1]
    low[existing] = np.isfinite(upper) & (upper - qz[existing] > more_than)
    return low


def classify_low_points(xyz, before, to_class, from_classes, params, *,
                        writable=None, ground_class=None,
                        check_cancel=lambda: False,
                        progress=lambda p, t: None):
    started = time.perf_counter()
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    n_all = len(before)
    after = before.copy()
    writable = (np.ones(n_all, dtype=bool) if writable is None
                else np.asarray(writable, dtype=bool))
    to_class = int(to_class)
    from_list = (None if from_classes is None
                 else sorted(set(map(int, from_classes)) - {to_class}))
    finite = _finite_tags(xyz)
    if from_list is None:
        candidate_mask = finite & writable & (before != to_class)
        context_mask = candidate_mask.copy()
    else:
        candidate_mask = finite & writable & np.isin(before, from_list) & (before != to_class)
        context_mask = candidate_mask.copy()
    if not len(np.flatnonzero(candidate_mask)):
        raw = dict(changed=0, candidates=0, restored=0,
                   restored_classes=[], elapsed_s=0.0)
        return after, raw

    # All-class context: use other classes only as neighbours, never as
    # candidates.  Existing low-class points never support or hide each other.
    if getattr(params, 'all_classes_as_context', True):
        ctx_mask = finite & (before != to_class)
        # Use the same write scope as interference fence for context; points
        # outside a selected scope should not steer classification inside it.
        ctx_mask &= writable
    else:
        ctx_mask = finite & (before != to_class) & (
            np.isin(before, from_list) if from_list is not None else True)
        ctx_mask &= writable
    # Ground-reference mode: compare against ground class points when present.
    use_ground_ref = bool(getattr(params, 'below_ground_reference', False)) and \
                     ground_class is not None and int(ground_class) != to_class
    ground_idx = np.empty(0, dtype=np.intp)
    if use_ground_ref:
        gm = finite & (before == int(ground_class))
        ground_idx = np.flatnonzero(gm)
    if use_ground_ref and len(ground_idx) >= 8:
        ctx_idx = ground_idx
        ref_mode = 'ground'
    else:
        use_ground_ref = False
        ctx_idx = np.flatnonzero(ctx_mask)
        ref_mode = 'local_surface'

    if len(ctx_idx) < 8:
        raw = dict(changed=0, candidates=int(candidate_mask.sum()), restored=0,
                   restored_classes=[], reference=ref_mode,
                   message='insufficient local context', elapsed_s=time.perf_counter() - started)
        return after, raw

    if not use_ground_ref:
        group_limit = (1 if str(params.search_mode) == 'single'
                       else max(1, int(params.max_count)))
        more_than = max(0.0, float(params.more_than_m))
        within = max(float(params.within_m), 0.1)
        cand = np.flatnonzero(candidate_mask)
        existing = np.flatnonzero(finite & writable & (before == to_class))
        low = _low_point_groups(xyz, ctx_idx, np.concatenate([cand, existing]),
                                group_limit, more_than, within,
                                check_cancel, progress)
        changed, restored, restored_classes = 0, 0, []
        if low is not None:
            flagged = cand[low[:len(cand)]]
            # A connected run longer than a group (trench, ditch) is terrain,
            # even though each window sees only part of it.
            if len(flagged) > group_limit:
                link = min(max(1.5 * _sample_spacing(xyz[ctx_idx, :2]), 0.25),
                           0.5 * within)
                labels = _connectivity(xyz[flagged, :2], link)
                _, inverse, size = np.unique(labels, return_inverse=True,
                                             return_counts=True)
                flagged = flagged[size[inverse] <= group_limit]
            after[flagged] = to_class
            changed = int(len(flagged))
            valid = existing[~low[len(cand):]]
            if len(valid):
                progress(75, 'Low Points: restoring valid previously labelled points')
                inferred = _infer_classes(
                    xyz, before, valid,
                    from_list if from_list is not None else list(np.unique(before)),
                    cKDTree(xyz[ctx_idx, :2]), ctx_idx, within)
                for gi, cls in inferred.items():
                    if int(before[gi]) != int(cls):
                        after[gi] = int(cls)
                        restored += 1
                        restored_classes.append(int(cls))
        progress(95, 'Low Points complete')
        return after, {
            'reference': ref_mode, 'candidates': int(len(cand)),
            'detected': changed, 'changed': int((after != before).sum()),
            'restored': restored,
            'restored_classes': sorted(set(restored_classes) - {to_class}),
            'within_m': within, 'min_diff_m': more_than,
            'max_group': group_limit, 'search_mode': str(params.search_mode),
            'aborted': low is None,
            'elapsed_s': float(time.perf_counter() - started),
        }

    ctx_xyz = xyz[ctx_idx]
    context_tree = cKDTree(ctx_xyz[:, :2])
    context_idx_map = np.full(n_all, -1, dtype=np.int64)
    context_idx_map[ctx_idx] = np.arange(len(ctx_idx), dtype=np.int64)
    spacing = _sample_spacing(ctx_xyz[:, :2])

    # Adaptive radius: honour Within, but ensure at least ~2.5 point spacings
    # so slope and roughness are measurable; cap the automatic growth.
    radius_user = float(params.within_m)
    radius_eff = min(max(radius_user, 2.5 * spacing), max(radius_user * 2.0, radius_user + 2.0))
    radius_eff = max(radius_eff, 0.1)
    group_limit = max(1, int(params.max_count))
    if str(params.search_mode) == 'single':
        group_limit = 1
    more_than = max(0.0, float(params.more_than_m))
    k_fine = int(min(max(32, 6 * (group_limit + 1)), 64))
    k_fine = min(k_fine, max(3, len(ctx_idx) - 1))
    # Fine-scale candidate queries include candidate itself in context; remove
    # self per row.  If the candidate is not in the context (ground mode or
    # filtered context), exclude idx is -1.
    cand_idx_all = np.flatnonzero(candidate_mask & (before != to_class))
    n_cand = len(cand_idx_all)
    if not n_cand:
        return after, dict(changed=0, candidates=0, restored=0, restored_classes=[],
                           reference=ref_mode, elapsed_s=time.perf_counter() - started)

    # Candidate arrays for first scale.
    cand_xyz = xyz[cand_idx_all]
    ex1 = context_idx_map[cand_idx_all]
    fine = {key: np.zeros(n_cand, dtype=float) for key in (
        'plane_z', 'slope', 'sigma', 'spacing', 'dmax', 'z_range',
        'z_median', 'z_q25', 'z_q75', 'inlier_frac')}
    fine_ok = np.zeros(n_cand, dtype=bool)
    fine_n = np.zeros(n_cand, dtype=np.int64)
    fine_below_support = np.zeros(n_cand, dtype=np.int64)
    fine_below = np.zeros(n_cand, dtype=bool)
    fine_thr = np.full(n_cand, np.nan, dtype=float)
    fine_dz = np.full(n_cand, np.nan, dtype=float)

    # Pre-compute coarse terrain reference cells for multi-scale validation.
    cell_size = max(radius_eff / 5.0, 1.0)
    if len(ctx_idx) <= 2_500_000:
        # Median-ish robust cell summary via mean is enough for validation;
        # an isolated cell's own contribution is excluded when queried.
        coarse_xyz, coarse_count, coarse_meta = _cell_mean(ctx_xyz, cell_size)
    else:
        coarse_xyz, coarse_count, coarse_meta = _cell_mean(ctx_xyz, cell_size)
    coarse_tree = cKDTree(coarse_xyz[:, :2]) if len(coarse_xyz) >= 4 else None

    progress(5, f'Low Points: robust neighbourhood statistics ({n_cand:,} candidates)')
    # Fine scale (populate metrics for all candidates).
    if ref_mode == 'ground':
        batches = _plane_metrics_batches(
            cand_xyz[:, :2], cand_xyz[:, 2], context_tree, ctx_xyz, k_fine,
            radius=None, exclude_idx=None, batch_size=16384, workers=threads.count(),
            check_cancel=check_cancel)
    else:
        batches = _plane_metrics_batches(
            cand_xyz[:, :2], cand_xyz[:, 2], context_tree, ctx_xyz, k_fine,
            radius=radius_eff, exclude_idx=ex1, batch_size=16384, workers=threads.count(),
            check_cancel=check_cancel)
    processed = 0
    for start, stop, m, resid, valid in batches:
        for key in fine:
            fine[key][start:stop] = m.get(key, 0.0)
        fine_ok[start:stop] = m['ok']
        fine_n[start:stop] = m['n']
        # Threshold at fine scale: slope-compensated plane residual, MAD/IQR
        # noise, user More-than floor and automatic slope allowance.
        slope_term = m['slope'] * np.maximum(m['spacing'], 0.15 * radius_eff) * 0.25
        thr = np.maximum.reduce([
            np.full(stop - start, more_than),
            4.5 * m['sigma'],
            slope_term,
        ])
        if ref_mode == 'ground':
            # Ground reference uses the same residual logic but no coarse
            # surface support count from the local non-ground context.
            support_ok = np.ones(stop - start, dtype=bool)
            below_support = np.zeros(stop - start, dtype=np.int64)
        else:
            # Connectivity validation below uses all anomalous candidates;
            # a raw neighbour count would wrongly reject an isolated outlier
            # that merely sits near an unrelated trench or slope break.
            below_support = ((resid <= -thr[:, None]) & valid).sum(axis=1)
            support_ok = np.ones(stop - start, dtype=bool)
        good = m['ok'] & (m['n'] >= min(8, max(3, k_fine // 2))) & \
               (m['inlier_frac'] >= 0.50) & support_ok
        res_cand = cand_xyz[start:stop, 2] - m['plane_z']
        fine_below_support[start:stop] = below_support
        fine_thr[start:stop] = thr
        fine_dz[start:stop] = res_cand
        fine_below[start:stop] = good & np.isfinite(res_cand) & (res_cand <= -thr)
        processed = stop
        progress(5 + int(40 * processed / max(n_cand, 1)),
                 f'Low Points: fine-scale validation {processed:,}/{n_cand:,}')
    aborted = processed < n_cand

    # Coarse multi-scale validation only for candidates surviving fine scale.
    coarse_pass = np.zeros(n_cand, dtype=bool)
    coarse_support = np.zeros(n_cand, dtype=np.int64)
    coarse_thr_used = np.full(n_cand, np.nan, dtype=float)
    fine_pass_idx = np.flatnonzero(fine_below) if not aborted else np.empty(0, dtype=np.intp)
    refined_coarse = 0
    if len(fine_pass_idx) and coarse_tree is not None and len(coarse_xyz) >= 8:
        q_xyz = cand_xyz[fine_pass_idx]
        own_cell = _map_cells(q_xyz[:, :2], coarse_meta)
        # coarse neighbours: ~64 cells (roughly 1-2 local radii) robust plane
        k_coarse = int(min(64, max(24, len(coarse_xyz) - 1)))
        k_coarse = min(k_coarse, len(coarse_xyz) - 1)
        coarse_xyz_q = np.zeros((len(q_xyz), 0))
        c_metrics = {key: np.zeros(len(fine_pass_idx), dtype=float) for key in (
            'plane_z', 'slope', 'sigma', 'spacing', 'dmax', 'z_range', 'inlier_frac')}
        c_ok = np.zeros(len(fine_pass_idx), dtype=bool)
        c_n = np.zeros(len(fine_pass_idx), dtype=np.int64)
        c_sup = np.zeros(len(fine_pass_idx), dtype=np.int64)
        c_bad = np.zeros(len(fine_pass_idx), dtype=bool)
        for start, stop, m, resid, valid in _plane_metrics_batches(
                q_xyz[:, :2], q_xyz[:, 2], coarse_tree, coarse_xyz,
                k_coarse, radius=None, exclude_idx=own_cell, batch_size=16384,
                workers=threads.count(), check_cancel=check_cancel):
            for key in c_metrics:
                if key in m:
                    c_metrics[key][start:stop] = m[key]
            c_ok[start:stop] = m['ok']
            c_n[start:stop] = m['n']
            slope_term = m['slope'] * np.maximum(m['spacing'], 0.15 * radius_eff) * 0.30
            thr = np.maximum.reduce([
                np.full(stop - start, more_than),
                2.5 * m['sigma'],
                slope_term,
            ])
            sup = ((resid <= -thr[:, None]) & valid).sum(axis=1)
            c_sup[start:stop] = sup
            dz = q_xyz[start:stop, 2] - m['plane_z']
            c_bad[start:stop] = (~m['ok']) | (m['n'] < min(12, max(4, k_coarse // 3)))
            coarse_thr_used[fine_pass_idx[start:stop]] = thr
            coarse_pass[fine_pass_idx[start:stop]] = (
                m['ok'] & (m['n'] >= min(12, max(4, k_coarse // 3))) &
                (m['inlier_frac'] >= 0.40) &
                np.isfinite(dz) & (dz <= -thr)
            )
            refined_coarse = stop
        coarse_support[fine_pass_idx] = c_sup
        progress(50, f'Low Points: multi-scale validation {len(fine_pass_idx):,} candidates')
    elif len(fine_pass_idx):
        # No coarse support: conservative leave unchanged.
        coarse_pass[:] = False

    surviving = fine_pass_idx[coarse_pass[fine_pass_idx]] if len(fine_pass_idx) else np.empty(0, dtype=np.intp)

    # Spatial connectivity is checked over ALL clearly anomalous candidates
    # (not only the final subset), so a trench/depression line whose endpoint
    # points fall below threshold is still rejected as one extended feature.
    connect_dist = max(1.5 * spacing, 0.05 * radius_eff)
    connect_dist = min(connect_dist, max(radius_eff, 0.5))
    max_comp_size = group_limit if str(params.search_mode) != 'single' else 1
    extent_cap = max(4.0 * connect_dist, 8.0 * spacing)
    terrain_like = np.zeros(n_cand, dtype=bool)
    provisional = np.flatnonzero(
        fine_ok & np.isfinite(fine_dz) & np.isfinite(fine_thr) &
        (fine_dz <= -0.35 * fine_thr))
    components_rejected = 0
    if len(provisional):
        p_xy = cand_xyz[provisional, :2]
        labels = _connectivity(p_xy, connect_dist)
        for lab in np.unique(labels):
            sel = np.flatnonzero(labels == lab)
            reject = len(sel) > max_comp_size
            if not reject and len(sel) > 1:
                span = np.hypot(np.ptp(p_xy[sel, 0]), np.ptp(p_xy[sel, 1]))
                reject = span > extent_cap
            if reject:
                terrain_like[provisional[sel]] = True
                components_rejected += 1
    surviving = surviving[~terrain_like[surviving]] if len(surviving) else surviving
    accepted = np.ones(len(surviving), dtype=bool)
    flags = surviving if len(surviving) else np.empty(0, dtype=np.intp)
    # In single mode require strict isolation: one point only.
    progress(75, 'Low Points: restoring valid previously labelled points')

    # Restore existing to-class points that are valid terrain.  They are
    # evaluated with the same robust model and restored to the local majority
    # source class when they are not clear isolated/small-group low outliers.
    restored_classes = []
    restored = 0
    existing_low_idx = np.flatnonzero(finite & writable & (before == to_class))
    if len(existing_low_idx) and not aborted:
        ex_low = context_idx_map[existing_low_idx]
        ex_xyz = xyz[existing_low_idx]
        restore_candidates = []
        if ref_mode == 'ground':
            batches2 = _plane_metrics_batches(
                ex_xyz[:, :2], ex_xyz[:, 2], context_tree, ctx_xyz, k_fine,
                radius=None, exclude_idx=None, batch_size=16384, workers=threads.count(),
                check_cancel=check_cancel)
        else:
            batches2 = _plane_metrics_batches(
                ex_xyz[:, :2], ex_xyz[:, 2], context_tree, ctx_xyz, k_fine,
                radius=radius_eff, exclude_idx=ex_low, batch_size=16384,
                workers=threads.count(), check_cancel=check_cancel)
        ex_clear = np.zeros(len(existing_low_idx), dtype=bool)
        ex_terrain = np.zeros(len(existing_low_idx), dtype=bool)
        ex_ok = np.zeros(len(existing_low_idx), dtype=bool)
        for start, stop, m, resid, valid in batches2:
            slope_term = m['slope'] * np.maximum(m['spacing'], 0.15 * radius_eff) * 0.25
            thr = np.maximum.reduce([
                np.full(stop - start, more_than),
                4.5 * m['sigma'], slope_term])
            if ref_mode != 'ground':
                below_sup = ((resid <= -thr[:, None]) & valid).sum(axis=1)
                sup_ok = below_sup <= group_limit
            else:
                sup_ok = np.ones(stop - start, dtype=bool)
            dz = ex_xyz[start:stop, 2] - m['plane_z']
            base_ok = (m['ok'] & (m['n'] >= min(8, max(3, k_fine // 2))) &
                       np.isfinite(dz))
            clear = base_ok & (dz <= -thr)
            ex_clear[start:stop] = clear
            ex_ok[start:stop] = base_ok
            # Clearly near the local terrain plane: valid misclassified point.
            ex_terrain[start:stop] = base_ok & (dz > -0.5 * thr)
        # Large connected low regions are terrain (depressions/trenches), not
        # isolated low noise: their clear flags are rejected for restoration.
        broad_region = np.zeros(len(existing_low_idx), dtype=bool)
        if len(existing_low_idx) > 1 and ex_clear.any():
            clr_pos = np.flatnonzero(ex_clear)
            labels = _connectivity(ex_xyz[clr_pos, :2], connect_dist)
            max_sz = group_limit if str(params.search_mode) != 'single' else 1
            for lab in np.unique(labels):
                comp = clr_pos[labels == lab]
                if len(comp) > max_sz:
                    broad_region[comp] = True
        # Restore valid terrain points (near the plane, or part of an extended
        # depression that is not a low outlier).  Uncertain points stay.
        restore_mask = ex_terrain | broad_region
        restore_sel = np.flatnonzero(restore_mask)
        if len(restore_sel):
            restore_global = existing_low_idx[restore_sel]
            inferred = _infer_classes(
                xyz, before, restore_global,
                from_list if from_list is not None else list(np.unique(before)),
                context_tree, ctx_idx, max(radius_eff, 2.0 * spacing))
            for gi, cls in inferred.items():
                if int(before[gi]) != int(cls):
                    after[gi] = int(cls)
                    restored += 1
                    restored_classes.append(int(cls))

    # Apply accepted low-point classifications.
    changed = 0
    if len(flags) and not aborted:
        gidx = cand_idx_all[flags]
        after[gidx] = to_class
        changed = int(len(gidx))
    # Remove any duplicate restored classes from report and sort.
    restored_classes = sorted(set(int(c) for c in restored_classes if int(c) != to_class))
    elapsed = time.perf_counter() - started
    progress(95, 'Low Points complete')
    raw = {
        'reference': ref_mode,
        'candidates': int(n_cand),
        'fine_pass': int(len(fine_pass_idx)),
        'coarse_pass': int(len(surviving)),
        'detected': int(changed),
        'changed': int((after != before).sum()),
        'restored': int(restored),
        'restored_classes': restored_classes,
        'components_rejected': int(components_rejected),
        'adaptive_radius_m': float(radius_eff),
        'within_m': float(radius_user),
        'min_diff_m': float(more_than),
        'max_group': int(group_limit),
        'search_mode': str(params.search_mode),
        'k_fine': int(k_fine),
        'mad_sigma_k': 4.5,
        'slope_compensation': True,
        'connectivity_m': float(connect_dist),
        'spacing_m': float(spacing),
        'coarse_cell_m': float(cell_size),
        'median_sigma_m': float(np.nanmedian(fine['sigma'][fine_ok])) if np.any(fine_ok) else 0.0,
        'median_slope_deg': float(np.degrees(np.arctan(np.nanmedian(fine['slope'][fine_ok]))))
        if np.any(fine_ok) else 0.0,
        'median_threshold_m': float(np.nanmedian(fine_thr[np.isfinite(fine_thr)]))
        if np.any(np.isfinite(fine_thr)) else float(more_than),
        'length_scale_validated': bool(coarse_tree is not None),
        'coarse_threshold_median_m': float(np.nanmedian(coarse_thr_used)) if np.any(np.isfinite(coarse_thr_used)) else None,
        'aborted': bool(aborted),
        'elapsed_s': float(elapsed),
    }
    # Keep raw diagnostics JSON-safe (floats/bools/ints/lists only).
    return after, raw


# ---------------------------------------------------------------------------
# Reference surface for Below Surface
# ---------------------------------------------------------------------------
class _ReferenceSurface:
    """TIN + robust local reference with gap/cliff support checks."""

    def __init__(self, ref_xyz, ref_src_idx, cell_size, max_ref_points=400_000):
        from scipy.spatial import cKDTree as _KD
        self.ref_xyz = np.asarray(ref_xyz, dtype=float)
        self.ref_src_idx = np.asarray(ref_src_idx, dtype=np.int64)
        self.cell_size = float(cell_size)
        self.valid = len(self.ref_xyz) >= 3
        self.ref_spacing = _sample_spacing(self.ref_xyz[:, :2]) if len(self.ref_xyz) >= 2 else 1.0
        self.max_edge_m = max(4.0 * self.ref_spacing, 3.0 * self.cell_size, 2.5)
        self.global_noise = 0.0
        self.tree = None
        self.ref_xy = None
        self.tin = None
        self.tin_origin = np.zeros(2, dtype=float)
        self.tin_max_edge = np.empty(0, dtype=float)
        self.tin_slope = np.empty(0, dtype=float)
        self.tin_area = np.empty(0, dtype=float)
        # Dense lookup via sorted source indices (no giant Python dict).
        valid_src = self.ref_src_idx >= 0
        self._src_idx = self.ref_src_idx[valid_src]
        self._src_pos = np.flatnonzero(valid_src).astype(np.int64)
        if len(self._src_idx):
            order = np.argsort(self._src_idx, kind='stable')
            self._src_sorted = self._src_idx[order]
            self._src_pos_sorted = self._src_pos[order]
        else:
            self._src_sorted = np.empty(0, dtype=np.int64)
            self._src_pos_sorted = np.empty(0, dtype=np.int64)
        if len(self.ref_xyz):
            self.tree = _KD(self.ref_xyz[:, :2])
        if len(self.ref_xyz) >= 3:
            # Build the TIN once; queries reuse it instead of rebuilding per
            # batch.  Per-triangle edge/slope/support guards reject gaps,
            # bridges and cliff-spanning triangles.
            try:
                xy = np.round(self.ref_xyz[:, :2], 9)
                _, first = np.unique(xy, axis=0, return_index=True)
                uniq_xyz = self.ref_xyz[np.sort(first)]
                if len(uniq_xyz) >= 3:
                    self.tin_origin = uniq_xyz[0, :2].copy()
                    self.tin = Delaunay(uniq_xyz[:, :2] - self.tin_origin)
                    simp = self.tin.simplices
                    verts = uniq_xyz[simp]
                    e01 = np.linalg.norm(verts[:, 1, :2] - verts[:, 0, :2], axis=1)
                    e12 = np.linalg.norm(verts[:, 2, :2] - verts[:, 1, :2], axis=1)
                    e20 = np.linalg.norm(verts[:, 0, :2] - verts[:, 2, :2], axis=1)
                    self.tin_max_edge = np.maximum.reduce([e01, e12, e20])
                    normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
                    nlen = np.linalg.norm(normal, axis=1)
                    ok = nlen > 1e-12
                    nz = np.clip(np.abs(normal[:, 2]) / np.maximum(nlen, 1e-12), 0.0, 1.0)
                    self.tin_slope = np.where(ok, np.arccos(nz), np.pi / 2.0)
                    self.tin_area = 0.5 * np.abs(
                        (verts[:, 1, 0] - verts[:, 0, 0]) * (verts[:, 2, 1] - verts[:, 0, 1]) -
                        (verts[:, 2, 0] - verts[:, 0, 0]) * (verts[:, 1, 1] - verts[:, 0, 1]))
                    self._uniq_xyz = uniq_xyz
            except Exception:
                self.tin = None
        if self.valid:
            # Estimate reference measurement noise from a deterministic sample
            # of reference points using robust local planes.
            count = min(len(self.ref_xyz), 4096)
            sample_pos = np.linspace(0, len(self.ref_xyz) - 1, count).astype(np.intp)
            k_noise = int(min(12, max(4, len(self.ref_xyz) - 1)))
            sigmas = []
            for start in range(0, count, 1024):
                pos = sample_pos[start:start + 1024]
                ex = pos  # exclude self row in reference tree
                for _s, _e, m, _r, _v in _plane_metrics_batches(
                        self.ref_xyz[pos, :2], self.ref_xyz[pos, 2], self.tree,
                        self.ref_xyz, k_noise, radius=None, exclude_idx=ex,
                        batch_size=1024, workers=threads.count()):
                    ok = m['ok'] & (m['n'] >= 3)
                    if np.any(ok):
                        sigmas.append(m['sigma'][ok])
            if sigmas:
                allsig = np.concatenate(sigmas)
                self.global_noise = float(np.median(allsig)) if len(allsig) else 0.0
                self.global_noise = max(self.global_noise, 0.0)

    def self_ref_index(self, global_idx):
        arr = np.asarray(global_idx, dtype=np.int64)
        out = np.full(len(arr), -1, dtype=np.int64)
        if not len(self._src_sorted) or not len(arr):
            return out
        pos = np.searchsorted(self._src_sorted, arr)
        pos_c = np.clip(pos, 0, len(self._src_sorted) - 1)
        match = (pos < len(self._src_sorted)) & (self._src_sorted[pos_c] == arr)
        out[match] = self._src_pos_sorted[pos_c[match]]
        return out

    def query_tin(self, q_xy):
        q_xy = np.asarray(q_xy, dtype=float)
        out = np.full(len(q_xy), np.nan, dtype=float)
        if self.tin is None or not len(q_xy):
            return out
        inside = np.flatnonzero(np.all(np.isfinite(q_xy), axis=1))
        if not len(inside):
            return out
        from .core import _walk_order
        inside = inside[_walk_order(q_xy[inside])]
        xy = q_xy[inside] - self.tin_origin
        try:
            simplex = self.tin.find_simplex(xy)
        except Exception:
            return out
        ok_pos = np.flatnonzero(simplex >= 0)
        if not len(ok_pos):
            return out
        s = simplex[ok_pos]
        max_edge_ok = self.tin_max_edge[s] <= self.max_edge_m + 1e-9
        slope_ok = self.tin_slope[s] <= np.radians(72.0)
        area_ok = self.tin_area[s] > 1e-12
        supported = max_edge_ok & slope_ok & area_ok
        if not np.any(supported):
            return out
        s_ok = s[supported]
        q_ok = xy[ok_pos[supported]]
        try:
            bary = np.einsum('nij,nj->ni', self.tin.transform[s_ok, :2],
                             q_ok - self.tin.transform[s_ok, 2])
            weights = np.c_[bary, 1.0 - bary.sum(axis=1)]
            z = np.sum(weights * self._uniq_xyz[self.tin.simplices[s_ok], 2], axis=1)
            out[inside[ok_pos[supported]]] = z
        except Exception:
            pass
        return out

    def query(self, q_idx, xyz, k_local, xy, max_candidates_per_batch=20000,
              check_cancel=None, progress=None, workers=-1):
        """Return local reference metrics and TIN elevation at query XY."""
        workers = threads.count() if workers == -1 else workers
        q_idx = np.asarray(q_idx, dtype=np.intp)
        n = len(q_idx)
        out = {
            'tin_z': np.full(n, np.nan, dtype=float),
            'plane_z': np.full(n, np.nan, dtype=float),
            'slope': np.full(n, np.nan, dtype=float),
            'sigma': np.full(n, np.nan, dtype=float),
            'spacing': np.full(n, np.nan, dtype=float),
            'dmax': np.full(n, np.nan, dtype=float),
            'z_range': np.full(n, np.nan, dtype=float),
            'n': np.zeros(n, dtype=np.int64),
            'inlier_frac': np.zeros(n, dtype=float),
            'geom_ok': np.zeros(n, dtype=bool),
            'ref_z': np.full(n, np.nan, dtype=float),
            'confidence': np.zeros(n, dtype=float),
            'supported': np.zeros(n, dtype=bool),
        }
        if not n:
            return out
        q_xy = np.asarray(xy, dtype=float)
        try:
            out['tin_z'] = self.query_tin(q_xy)
        except Exception:
            pass
        ex = self.self_ref_index(q_idx)
        # Local robust plane / roughness / support statistics.
        if self.tree is not None and len(self.ref_xyz) >= 3:
            for start, stop, m, _resid, _valid in _plane_metrics_batches(
                    q_xy, xyz[q_idx, 2], self.tree, self.ref_xyz, int(k_local),
                    radius=getattr(self, "support_radius", None), exclude_idx=ex, batch_size=16384, workers=workers,
                    check_cancel=check_cancel):
                for key in ('plane_z', 'slope', 'sigma', 'spacing', 'dmax', 'z_range'):
                    out[key][start:stop] = m[key]
                out['n'][start:stop] = m['n']
                out['inlier_frac'][start:stop] = m['inlier_frac']
                out['geom_ok'][start:stop] = m['ok']
        # Curvature-aware refinement only where plane MAD is large enough to
        # affect the adaptive threshold (smooth planar areas skip this cost).
        plane_sigma = out['sigma'].copy()
        quad_z = np.full(n, np.nan, dtype=float)
        quad_sigma = np.full(n, np.nan, dtype=float)
        needs_quad = (out['geom_ok'] & np.isfinite(plane_sigma) &
                      (plane_sigma > max(0.05, 3.0 * self.global_noise)))
        if np.any(needs_quad) and self.tree is not None:
            qpos = np.flatnonzero(needs_quad)
            for start, stop, qm, _qr, _qv in _quadratic_surface_batches(
                    q_xy[qpos], self.tree, self.ref_xyz, int(k_local),
                    exclude_idx=ex[qpos], batch_size=8192, workers=workers,
                    check_cancel=check_cancel):
                sl = qpos[start:stop]
                quad_z[sl] = qm['qz']
                quad_sigma[sl] = qm['sigma']
        quad_ok = np.isfinite(quad_z) & np.isfinite(quad_sigma)
        use_quad = quad_ok & (quad_sigma < plane_sigma)
        rough_sigma = np.where(use_quad, quad_sigma, plane_sigma)
        # Compute support confidence and conservative effective reference.
        min_k = min(max(6, int(k_local) // 3), max(3, len(self.ref_xyz) - 1))
        dmax = out['dmax']; spacing = np.nan_to_num(out['spacing'], nan=self.ref_spacing)
        max_edge = self.max_edge_m
        slope_ok = np.isfinite(out['slope']) & (out['slope'] <= np.tan(np.radians(72.0)))
        # A discontinuity / cliff shows a much larger vertical range than the
        # local horizontal support can explain.
        range_limit = np.maximum(2.0, 3.0 * np.maximum(dmax, spacing))
        range_ok = np.isfinite(out['z_range']) & (out['z_range'] <= range_limit)
        support_ok = (out['n'] >= min_k) & (dmax <= max_edge + 1e-9) & \
                     np.isfinite(out['tin_z']) & np.isfinite(out['plane_z']) & \
                     out['geom_ok'] & slope_ok & range_ok
        dist_factor = np.clip(1.0 - 0.5 * dmax / max(max_edge, 1e-6), 0.0, 1.0)
        rough_factor = 1.0 / (1.0 + np.maximum(rough_sigma, 0.0) / 2.0)
        out['confidence'] = (out['inlier_frac'] * dist_factor * rough_factor *
                             (0.5 + 0.5 * dist_factor))
        out['supported'] = support_ok & (out['confidence'] >= 0.25)
        out['sigma'] = rough_sigma
        # Conservative surrogate: require the point to be below both the TIN
        # and the robust local surface (quadratic when it beats the plane).
        local_z = np.where(use_quad, quad_z, out['plane_z'])
        both = np.isfinite(out['tin_z']) & np.isfinite(local_z)
        out['ref_z'] = np.where(both, np.minimum(out['tin_z'], local_z),
                                np.where(np.isfinite(out['tin_z']), out['tin_z'],
                                         local_z))
        return out


def candidate_is_int(v):
    return isinstance(v, (int, np.integer))


def _screen_temp_reference(ref_xyz, cell_size, spacing, check_cancel=None):
    """Drop isolated low reference cells while keeping broad depressions."""
    pts = np.asarray(ref_xyz, dtype=float)
    if len(pts) < 8:
        return np.ones(len(pts), dtype=bool), 0
    tree = cKDTree(pts[:, :2])
    k = int(min(16, len(pts) - 1))
    radius = max(4.0 * spacing, 3.0 * cell_size, 1.0)
    ok_all = np.zeros(len(pts), dtype=bool)
    plane_z = np.full(len(pts), np.nan)
    slope = np.zeros(len(pts)); sigma = np.zeros(len(pts))
    for start, stop, m, _r, _v in _plane_metrics_batches(
            pts[:, :2], pts[:, 2], tree, pts, k, radius=radius, inner=cell_size,
            exclude_idx=np.arange(len(pts)), batch_size=8192, workers=threads.count(),
            check_cancel=check_cancel):
        ok_all[start:stop] = m['ok']
        plane_z[start:stop] = m['plane_z']
        slope[start:stop] = m['slope']
        sigma[start:stop] = m['sigma']
    dz = pts[:, 2] - plane_z
    thr = np.maximum.reduce([
        np.full(len(pts), 0.35),
        4.5 * sigma,
        slope * np.maximum(spacing, cell_size) * 0.25,
    ])
    flagged = ok_all & np.isfinite(dz) & (dz <= -thr)
    keep = np.ones(len(pts), dtype=bool)
    dropped = 0
    if not np.any(flagged):
        return keep, 0
    fpos = np.flatnonzero(flagged)
    conn = max(2.0 * spacing, 1.0 * cell_size, 0.5)
    labels = _connectivity(pts[fpos, :2], conn)
    max_small = 4
    extent_cap = max(4.0 * conn, 8.0 * cell_size)
    for lab in np.unique(labels):
        sel = fpos[labels == lab]
        if len(sel) <= max_small:
            xy = pts[sel, :2]
            span = np.hypot(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))
            if span <= extent_cap:
                keep[sel] = False
                dropped += len(sel)
    return keep, dropped


def _build_temp_reference(xyz, before, ctx_mask, cell_size, spacing,
                          check_cancel=None, max_ref_points=400_000):
    idx = np.flatnonzero(ctx_mask)
    if len(idx) < 3:
        return np.empty((0, 3)), np.empty(0, dtype=np.int64), 0, 'empty'
    pts = xyz[idx]
    # Use a lower-envelope cell sample; increase cell size on very large clouds
    # so the reference TIN stays bounded and fast.
    area = max(float(np.ptp(pts[:, 0])) * float(np.ptp(pts[:, 1])), 1.0)
    min_cell = np.sqrt(area / float(max(max_ref_points, 1000)))
    cell = max(float(cell_size), float(min_cell), 1e-4)
    ref, src_local, _meta = _cell_q20_surface(pts, cell)
    ref_src = idx[src_local] if len(src_local) else np.empty(0, dtype=np.int64)
    keep, dropped = _screen_temp_reference(ref, cell, spacing, check_cancel)
    if dropped:
        ref = ref[keep]
        ref_src = ref_src[keep]
    return ref, ref_src, int(dropped), 'temporary_robust'


def _local_tin_refine(q_global_idx, q_xyz, ref_surface, context_tree, ctx_xyz,
                      ctx_global_idx, z_ref, threshold, band_scale,
                      check_cancel=None):
    """Selective local TIN refinement for ambiguous candidates.

    Adds reliable local surface candidates (near the reference plane) to the
    nearest reference points and interpolates a small local TIN.  Returns a
    refined reference z (NaN where no valid local TIN exists).
    """
    n = len(q_global_idx)
    out = np.full(n, np.nan, dtype=float)
    if not n:
        return out, 0
    ref_xyz = ref_surface.ref_xyz
    ref_tree = ref_surface.tree
    ref_spacing = ref_surface.ref_spacing
    max_edge = ref_surface.max_edge_m
    k_ref = int(min(15, max(6, len(ref_xyz))))
    k_ctx = int(min(48, max(12, 24)))
    refined = 0
    from . import native_kernels
    if native_kernels.has_local_tin() and len(ctx_xyz):
        # Same searches as the loop below, made once for all rows.
        rr = max(4.0 * ref_spacing, ref_surface.cell_size * 2.0, 1.0)
        xy = q_xyz[:, :2]
        _, rnb = ref_tree.query(xy, k=k_ref, distance_upper_bound=rr * 2.0 + max_edge,
                                workers=1)
        _, cnb = context_tree.query(
            xy, k=min(64, len(ctx_xyz)),
            distance_upper_bound=max(4.0 * ref_spacing, 2.0, rr), workers=1)
        out = native_kernels.local_tin(
            q_xyz, q_global_idx, rnb.reshape(n, -1), ref_xyz, cnb.reshape(n, -1),
            ctx_xyz, ctx_global_idx, z_ref, threshold, band_scale, max_edge)
        return out, int(np.isfinite(out).sum())
    for row in range(n):
        if (row & 1023) == 0 and _check_stop(check_cancel):
            break
        gi = int(q_global_idx[row])
        xy = q_xyz[row, :2]
        zr = float(z_ref[row])
        if not np.isfinite(zr):
            continue
        rr = max(4.0 * ref_spacing, ref_surface.cell_size * 2.0, 1.0)
        try:
            _, rnb = ref_tree.query(xy, k=k_ref, distance_upper_bound=rr * 2.0 + max_edge,
                                    workers=1)
            rnb = np.asarray(rnb).reshape(-1)
            rnb = rnb[rnb < len(ref_xyz)]
            rpts = ref_xyz[rnb]
        except Exception:
            continue
        if len(rpts) < 3:
            continue
        # Robust local reference plane for filtering local surface candidates.
        cx, cy = rpts[:, 0].mean(), rpts[:, 1].mean()
        A = np.column_stack([rpts[:, 0] - cx, rpts[:, 1] - cy, np.ones(len(rpts))])
        try:
            coef, *_ = np.linalg.lstsq(A, rpts[:, 2], rcond=None)
        except Exception:
            continue
        band = max(float(band_scale) * max(float(threshold[row]), 0.05), 0.35)
        try:
            dist, cnb = context_tree.query(
                xy, k=min(64, len(ctx_xyz)), distance_upper_bound=max(4.0 * ref_spacing, 2.0, rr),
                workers=1)
            cnb = np.asarray(cnb).reshape(-1)
            cnb = cnb[cnb < len(ctx_xyz)]
            cidx_global = ctx_global_idx[cnb]
            keep_ctx = cidx_global != gi
            cpts = ctx_xyz[cnb[keep_ctx]]
        except Exception:
            cpts = np.empty((0, 3))
        if len(cpts):
            pred = coef[0] * (cpts[:, 0] - cx) + coef[1] * (cpts[:, 1] - cy) + coef[2]
            near = np.abs(cpts[:, 2] - pred) <= band
            aux = cpts[near]
        else:
            aux = cpts
        if len(aux):
            combined = np.vstack([rpts, aux])
        else:
            combined = rpts
        # Deduplicate XY deterministically.
        if len(combined) > 3:
            rxy = np.round(combined[:, :2], 9)
            _, first = np.unique(rxy, axis=0, return_index=True)
            if len(first) >= 3:
                combined = combined[np.sort(first)]
        if len(combined) < 4:
            continue
        try:
            tri = Delaunay(combined[:, :2])
            # Candidate must be supported by a local triangle.
            simplex = int(tri.find_simplex(xy.reshape(1, 2))[0])
        except Exception:
            continue
        if simplex < 0:
            continue
        verts = combined[tri.simplices[simplex]]
        edges = np.array([
            np.linalg.norm(verts[0, :2] - verts[1, :2]),
            np.linalg.norm(verts[1, :2] - verts[2, :2]),
            np.linalg.norm(verts[2, :2] - verts[0, :2]),
        ])
        if float(edges.max()) > max_edge * 1.15 + 1e-9:
            continue
        normal = np.cross(verts[1] - verts[0], verts[2] - verts[0])
        nlen = np.linalg.norm(normal)
        if nlen < 1e-12:
            continue
        nz = abs(float(normal[2] / nlen))
        if np.arccos(np.clip(nz, 0.0, 1.0)) > np.radians(72.0):
            continue
        if float(np.ptp(verts[:, 2])) > max(2.0, 2.5 * edges.max()):
            continue
        # Barycentric interpolation on XY.
        v0, v1, v2 = verts[:, :2]
        denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
        if abs(denom) < 1e-12:
            continue
        w0 = ((v1[1] - v2[1]) * (xy[0] - v2[0]) + (v2[0] - v1[0]) * (xy[1] - v2[1])) / denom
        w1 = ((v2[1] - v0[1]) * (xy[0] - v2[0]) + (v0[0] - v2[0]) * (xy[1] - v2[1])) / denom
        w2 = 1.0 - w0 - w1
        if min(w0, w1, w2) < -1e-7:
            continue
        zloc = float(w0 * verts[0, 2] + w1 * verts[1, 2] + w2 * verts[2, 2])
        if np.isfinite(zloc):
            out[row] = zloc
            refined += 1
    return out, refined


# ---------------------------------------------------------------------------
# Below Surface
# ---------------------------------------------------------------------------
def classify_below_surface(xyz, before, to_class, from_classes, params, *,
                           writable=None, ground_class=None, low_class=None,
                           stage='auto', original=None,
                           check_cancel=lambda: False,
                           progress=lambda p, t: None):
    started = time.perf_counter()
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    original_arr = None if original is None else np.asarray(original)
    n_all = len(before)
    after = before.copy()
    writable = (np.ones(n_all, dtype=bool) if writable is None
                else np.asarray(writable, dtype=bool))
    to_class = int(to_class)
    from_list = (None if from_classes is None
                 else sorted(set(map(int, from_classes)) - {to_class}))
    finite = _finite_tags(xyz)
    excluded = {to_class}
    if low_class is not None:
        excluded.add(int(low_class))
    src_mask = finite & writable & (before != to_class)
    if from_list is not None:
        src_mask &= np.isin(before, from_list)
    if low_class is not None:
        src_mask &= (before != int(low_class))
    src_idx = np.flatnonzero(src_mask)

    stage = str(stage or 'auto').lower()
    use_ground = (stage in ('validate', 'auto') and ground_class is not None and
                  int(ground_class) != to_class)
    ground_idx = np.empty(0, dtype=np.intp)
    ref_xyz = np.empty((0, 3), dtype=float)
    ref_src = np.empty(0, dtype=np.int64)
    ref_mode = 'temporary_robust'
    dropped_ref = 0
    spacing = _sample_spacing(xyz[np.flatnonzero(finite)][:min(len(xyz), 50000), :2]) \
        if np.any(finite) else 1.0
    if use_ground and ground_class is not None:
        gm = finite & (before == int(ground_class))
        if low_class is not None and int(low_class) != int(ground_class):
            gm &= (before != int(low_class))
        ground_idx = np.flatnonzero(gm)
        if len(ground_idx) >= 3:
            try:
                from .core import _ground_reference_points
                ground_xyz = xyz[ground_idx]
                if len(ground_xyz) > 400_000:
                    rxyz = _ground_reference_points(ground_xyz, max_points=400_000)
                    # A reduced cell-averaged surface has no original index.
                    ref_xyz = np.asarray(rxyz, dtype=float)
                    ref_src = np.full(len(ref_xyz), -1, dtype=np.int64)
                else:
                    ref_xyz = ground_xyz.astype(float, copy=True)
                    ref_src = ground_idx.astype(np.int64)
                ref_mode = 'validated_ground'
            except Exception:
                ref_xyz = np.empty((0, 3))
    if len(ref_xyz) < 3:
        # Temporary robust terrain reference from reliable local surface
        # candidates: selected source classes plus existing ground, excluding
        # destination/low classes.
        ctx_mask = finite & writable & (before != to_class)
        if low_class is not None:
            ctx_mask &= (before != int(low_class))
        allowed_ctx = np.zeros(n_all, dtype=bool)
        if from_list is not None:
            allowed_ctx |= np.isin(before, from_list)
        if ground_class is not None:
            allowed_ctx |= (before == int(ground_class))
        if not np.any(allowed_ctx):
            allowed_ctx = np.ones(n_all, dtype=bool)
        ctx_mask &= allowed_ctx
        if len(np.flatnonzero(ctx_mask)) < 3 and from_list is not None:
            ctx_mask = finite & writable & (before != to_class) & \
                       np.isin(before, from_list)
        # choose cell scale adaptively from source spacing, bounded for large
        # clouds by a target reference point budget.
        ctx_pts = xyz[np.flatnonzero(ctx_mask)]
        src_spacing = _sample_spacing(ctx_pts[:, :2]) if len(ctx_pts) >= 2 else spacing
        spacing = min(spacing, src_spacing) if np.isfinite(src_spacing) else spacing
        cell_size = float(np.clip(2.5 * max(src_spacing, 1e-4), 0.5, 2.5))
        if len(ctx_pts):
            area = max(float(np.ptp(ctx_pts[:, 0])) * float(np.ptp(ctx_pts[:, 1])), 1.0)
            cell_size = max(cell_size, float(np.sqrt(area / 400_000.0)))
        ref_xyz, ref_src, dropped_ref, _mode = _build_temp_reference(
            xyz, before, ctx_mask, cell_size, max(src_spacing, 1e-4),
            check_cancel=check_cancel, max_ref_points=400_000)
        ref_mode = 'temporary_robust'
    cell_size_ref = max(1.0, float(np.sqrt(
        max(float(np.ptp(ref_xyz[:, 0])) * float(np.ptp(ref_xyz[:, 1])), 1.0) /
        max(len(ref_xyz), 1)))) if len(ref_xyz) >= 3 else 1.0
    ref_surface = _ReferenceSurface(ref_xyz, ref_src, cell_size_ref,
                                    max_ref_points=400_000)
    if ref_mode == "temporary_robust":
        ref_surface.support_radius = ref_surface.max_edge_m
    reference_points = int(len(ref_surface.ref_xyz))

    # Candidates for new classification plus, in the post-ground validation
    # stage, existing below-surface points to validate/restore.
    revalidate_idx = np.empty(0, dtype=np.intp)
    if stage == 'validate' and original_arr is not None:
        rv_mask = finite & writable & (before == to_class) & (original_arr != to_class)
        if from_list is not None:
            rv_mask &= np.isin(original_arr, from_list)
        if low_class is not None:
            rv_mask &= (original_arr != int(low_class))
        revalidate_idx = np.flatnonzero(rv_mask)
    all_eval_idx = np.concatenate([src_idx, revalidate_idx]).astype(np.intp)
    n_new = len(src_idx)
    n_eval = len(all_eval_idx)
    raw = {
        'stage': stage,
        'reference': ref_mode,
        'reference_points': reference_points,
        'reference_dropped_low_cells': int(dropped_ref),
        'reference_spacing_m': float(ref_surface.ref_spacing) if reference_points else 0.0,
        'reference_max_edge_m': float(ref_surface.max_edge_m) if reference_points else 0.0,
        'global_noise_m': float(ref_surface.global_noise),
        'candidates': int(n_new),
        'existing_validated': int(len(revalidate_idx)),
        'changed': 0,
        'detected': 0,
        'restored': 0,
        'restored_classes': [],
        'components_rejected': 0,
        'unsupported_skipped': 0,
        'ambiguous_refined': 0,
        'local_tin_refined': 0,
        'adaptive_threshold_median_m': 0.0,
        'min_reference_confidence': 0.25,
        'connectivity_m': 0.0,
        'max_group_size': 0,
        'surface_type': str(params.surface_type),
        'z_tolerance_m': float(params.z_tolerance_m),
        'limit_m': float(params.limit_m),
        'num_neighbors': int(params.num_neighbors),
        'elapsed_s': 0.0,
        'aborted': False,
    }
    if not n_eval or reference_points < 3:
        raw['elapsed_s'] = time.perf_counter() - started
        if n_new and reference_points < 3:
            raw['unsupported_skipped'] = int(n_new)
        return after, raw

    z_tol_user = max(0.0, float(params.z_tolerance_m))
    limit_mul = max(0.0, float(params.limit_m))
    prelim_factor = 1.20 if stage == 'preliminary' else 1.0
    # Connectivity / group guard for terrain discontinuity validation.
    connect_dist = max(1.5 * spacing, 1.5 * ref_surface.ref_spacing, 0.25)
    max_group = max(32, 4 * int(max(3, params.num_neighbors)))
    # Compact noise groups are accepted; long/wide connected anomalies are
    # genuine terrain features (trench/depression/embankment floor) and stay.
    extent_cap = max(3.0 * connect_dist, 6.0 * spacing, 4.0)
    raw['connectivity_m'] = float(connect_dist)
    raw['max_group_size'] = int(max_group)

    # Build context tree for selective local TIN refinement (source/ground
    # surface candidates, excluding destination/low classes).
    refine_ctx_mask = finite & writable & (before != to_class)
    if low_class is not None:
        refine_ctx_mask &= (before != int(low_class))
    if from_list is not None:
        refine_ctx_mask &= (np.isin(before, from_list) |
                            (before == int(ground_class) if ground_class is not None else False))
    elif ground_class is not None:
        refine_ctx_mask &= (before == int(ground_class))
    refine_ctx_idx = np.flatnonzero(refine_ctx_mask)
    context_tree = cKDTree(xyz[refine_ctx_idx, :2]) if len(refine_ctx_idx) >= 3 else None

    # Candidate evaluation in bounded chunks.  Store only compact results.
    eval_supported = np.zeros(n_eval, dtype=bool)
    eval_below = np.zeros(n_eval, dtype=bool)
    eval_refined = np.zeros(n_eval, dtype=bool)
    eval_thr = np.full(n_eval, np.nan, dtype=float)
    eval_conf = np.zeros(n_eval, dtype=float)
    eval_resid = np.full(n_eval, np.nan, dtype=float)
    ambiguous_total = 0
    local_refined_total = 0
    aborted = False
    chunk = 16384
    processed = 0
    context_xyz = xyz[refine_ctx_idx]
    if ref_surface.tin is not None:
        ref_surface.tin.transform  # built lazily; build before threads share it
    workers = _chunk_workers()
    kd_workers = 1
    stopped = threading.Event()

    def evaluate(start):
        # Writes only its own rows of the eval_* arrays.
        counts = [0, 0]
        stop = min(start + chunk, len(work))
        rows = work[start:stop]
        q_idx = all_eval_idx[rows]
        q_xyz = xyz[q_idx]
        q_xy = q_xyz[:, :2]
        # The temporary envelope samples one point per cell. A two-cell
        # radius supplies roughly pi * 2**2 observations on flat terrain.
        # Wider fits bridge ridges and contaminate the local MAD.
        k_fit = int(params.num_neighbors)
        if ref_mode == "temporary_robust":
            k_fit = min(k_fit, int(np.pi * 2**2))
        rq = ref_surface.query(q_idx, xyz, k_fit, q_xy,
                               check_cancel=stopped.is_set, workers=kd_workers)
        supported = rq['supported'] & np.isfinite(rq['ref_z'])
        z_ref = rq['ref_z'].copy()
        sigma = np.nan_to_num(rq['sigma'], nan=0.0)
        slope = np.nan_to_num(rq['slope'], nan=0.0)
        spacing_ref = np.nan_to_num(rq['spacing'], nan=ref_surface.ref_spacing)
        dmax = np.nan_to_num(rq['dmax'], nan=ref_surface.max_edge_m)
        n_ref = rq['n']
        # Adaptive robust threshold: user z tolerance, Limit * robust noise,
        # roughness tolerance, slope/spacing compensation, interpolation error
        # and global reference noise.
        gnoise = max(ref_surface.global_noise, 1e-6)
        sigma_eff = np.maximum(sigma, gnoise)
        slope_term = slope * np.maximum(spacing_ref, 0.5 * cell_size_ref) * 0.25
        interp_unc = 0.25 * sigma * np.sqrt(np.maximum(dmax / max(ref_surface.ref_spacing, 1e-6), 1.0))
        thr_base = np.maximum.reduce([
            np.full(len(rows), z_tol_user),
            limit_mul * sigma_eff,
            2.5 * sigma_eff,
            np.full(len(rows), 2.0 * gnoise),
            slope_term,
            interp_unc,
        ])
        thr = thr_base * prelim_factor
        resid = q_xyz[:, 2] - z_ref
        # Candidate ambiguous/complex regions only: near-threshold residual,
        # unusually rough reference support, very low confidence or edge at
        # the support limit.  Clear points and clearly-below points stay fast.
        near_thr = (resid < -0.50 * thr) & (resid > -1.75 * thr)
        complex_case = ((sigma > max(3.5 * gnoise, 3.5 * z_tol_user)) |
                        (dmax > 0.85 * ref_surface.max_edge_m) |
                        (rq['confidence'] < 0.30))
        # Refinement uses min(global, local), so it can only reduce a negative
        # residual.  Points already above -0.5*thr cannot become below and are
        # never sent through the expensive local TIN loop.
        ambiguous = supported & (resid < -0.50 * thr) & (near_thr | complex_case)
        if np.any(ambiguous) and context_tree is not None:
            apos = np.flatnonzero(ambiguous)
            counts[0] = int(len(apos))
            band_scale = 3.0
            zloc, refined = _local_tin_refine(
                q_idx[apos], q_xyz[apos], ref_surface, context_tree,
                context_xyz, refine_ctx_idx, z_ref[apos], thr[apos],
                band_scale, check_cancel=stopped.is_set)
            good_loc = np.isfinite(zloc)
            if np.any(good_loc):
                sel = apos[good_loc]
                # Requiring below both the global and local TIN is conservative.
                z_ref[sel] = np.minimum(z_ref[sel], zloc[good_loc])
                residual_new = q_xyz[sel, 2] - z_ref[sel]
                resid[sel] = residual_new
                counts[1] = int(good_loc.sum())
                eval_refined[rows[sel]] = True
        below = supported & np.isfinite(resid) & (resid <= -thr)
        eval_supported[rows] = supported
        eval_below[rows] = below
        eval_thr[rows] = thr
        eval_conf[rows] = rq['confidence']
        eval_resid[rows] = resid
        return stop, counts

    work, sample = _screen_below(
        ref_surface, xyz, all_eval_idx, n_new,
        prelim_factor * max(z_tol_user, max(limit_mul, 2.5) * max(ref_surface.global_noise, 1e-6)))
    raw['screened_candidates'] = int(len(work))
    starts = range(0, len(work), chunk)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = deque()
        upcoming = iter(starts)
        while True:
            if _check_stop(check_cancel):
                aborted = True
                break
            # A bounded window keeps memory flat and cancellation responsive.
            for start in itertools.islice(upcoming, 2 * workers - len(pending)):
                pending.append(pool.submit(evaluate, start))
            if not pending:
                break
            processed, counts = pending.popleft().result()
            ambiguous_total += counts[0]
            local_refined_total += counts[1]
            progress(5 + int(55 * processed / max(len(work), 1)),
                     f'Below Surface: evaluating {processed:,}/{len(work):,} points')
    finally:
        stopped.set()
        pool.shutdown(wait=True, cancel_futures=True)
    if processed < len(work):
        aborted = True
    raw['aborted'] = bool(aborted)
    # Estimated from the even sample (exact when every candidate is sampled).
    raw['unsupported_skipped'] = (int(round(float(np.mean(~eval_supported[sample])) * n_new))
                                  if len(sample) else 0)
    raw['ambiguous_refined'] = int(ambiguous_total)
    raw['local_tin_refined'] = int(local_refined_total)
    # Threshold statistics come from an even sample of all candidates, so the
    # screen does not bias them towards the points below the surface.
    sample_thr = eval_thr[sample][np.isfinite(eval_thr[sample])]
    finite_thr = eval_thr[sample][np.isfinite(eval_thr[sample]) & eval_supported[sample]]
    raw['adaptive_threshold_median_m'] = float(np.median(finite_thr)) if len(finite_thr) else 0.0

    # Connected-group validation for newly flagged candidates.  Connectivity
    # is evaluated over ALL anomalous source points (negative residual beyond
    # a fraction of threshold), so a narrow trench whose visible points are
    # separated by ground samples is still rejected as one extended feature.
    provisional = np.flatnonzero(
        eval_supported[:n_new] & np.isfinite(eval_resid[:n_new]) &
        np.isfinite(eval_thr[:n_new]) &
        (eval_resid[:n_new] <= -0.35 * eval_thr[:n_new]))
    terrain_like = np.zeros(n_new, dtype=bool)
    components_rejected = 0
    if len(provisional):
        med_thr = np.median(sample_thr) if len(sample_thr) else z_tol_user
        z_band = max(0.25, 2.0 * float(med_thr))
        tl, crej = _terrain_like_components(
            xyz[src_idx], provisional, connect_dist, z_band, max_group, extent_cap, ref_mode == "temporary_robust")
        terrain_like |= tl
        components_rejected += int(crej)
    new_flags = np.flatnonzero(eval_below[:n_new] & ~terrain_like) \
        if not aborted else np.empty(0, dtype=np.intp)
    accepted_new = np.ones(len(new_flags), dtype=bool)
    if len(new_flags):
        fxy = xyz[src_idx[new_flags], :2]
        labels = _connectivity(fxy, connect_dist)
        for sel in _groups(labels):
            reject = len(sel) > max_group
            if not reject and len(sel) > 1:
                span = np.hypot(np.ptp(fxy[sel, 0]), np.ptp(fxy[sel, 1]))
                reject = span > extent_cap
            if reject:
                components_rejected += 1
                accepted_new[sel] = False
    raw['components_rejected'] = int(components_rejected)
    progress(70, 'Below Surface: applying validated groups')

    applied = 0
    if len(new_flags) and not aborted:
        accepted_pos = new_flags[accepted_new]
        if len(accepted_pos):
            gidx = src_idx[accepted_pos]
            after[gidx] = to_class
            applied = int(len(gidx))

    # Validate/restore existing below-surface points (post-ground stage).
    restored = 0
    restored_classes = []
    if len(revalidate_idx) and not aborted:
        base = n_new
        rv_supported = eval_supported[base:base + len(revalidate_idx)]
        rv_below = eval_below[base:base + len(revalidate_idx)]
        rv_resid = eval_resid[base:base + len(revalidate_idx)]
        rv_thr = eval_thr[base:base + len(revalidate_idx)]
        # Restore only when the reference supports the point and it is not
        # clearly below surface; uncertain/unsupported points stay unchanged.
        restore_mask = rv_supported & (~rv_below)
        # Also restore if slightly below but within half threshold (ambiguous
        # near-threshold) only when original class is a source class.
        rest_pos = np.flatnonzero(restore_mask)
        if len(rest_pos):
            rv_global = revalidate_idx[rest_pos]
            classes = None
            if original_arr is not None:
                classes = original_arr[rv_global].astype(int)
            else:
                classes = None
            if classes is not None:
                for gi, cls in zip(rv_global, classes):
                    if int(cls) != to_class:
                        after[int(gi)] = int(cls)
                        restored += 1
                        restored_classes.append(int(cls))
            if restored == 0 and original_arr is None:
                # No original classes supplied: use local majority fallback.
                ctx_tree = context_tree
                inferred = _infer_classes(
                    xyz, before, rv_global,
                    from_list if from_list is not None else list(np.unique(before)),
                    ctx_tree, refine_ctx_idx, max(2.0 * spacing, 2.0),
                    default_class=None) if ctx_tree is not None else {}
                for gi, cls in inferred.items():
                    after[int(gi)] = int(cls)
                    restored += 1
                    restored_classes.append(int(cls))

    restored_classes = sorted(set(int(c) for c in restored_classes if int(c) != to_class))
    raw['detected'] = int(applied)
    raw['restored'] = int(restored)
    raw['restored_classes'] = restored_classes
    raw['changed'] = int((after != before).sum())
    raw['elapsed_s'] = float(time.perf_counter() - started)
    progress(95, 'Below Surface complete')
    return after, raw
