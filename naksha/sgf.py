"""Semi-Global Filtering (SGF) ground extraction.

Implements the algorithm of Hu, Ye, Pang and Shan, "Semi-Global Filtering of
Airborne LiDAR Data for Fast Extraction of Digital Terrain Models",
Remote Sensing 2015, 7, 10996-11015:

1. Points are reduced to a regular grid G (lowest point per cell).
2. Ground saliency gamma (start 1.0) is lowered by 1/8 for every sweep
   direction in which a segment has a height discontinuity (> 3*Da) to the
   next segment, so building / vegetation cells lose weight in the energy.
3. E(l) = gamma * E_data + (1 - gamma) * E_reg is minimised by semi-global
   aggregation of 1-D dynamic programming costs over 8 directions.
   E_data = 1 - exp(-(G - l)^2 / (2 sigma^2));  E_reg = |atan(dl / cell)|
   for small steps and pi/2 for large ones (scarps stay sharp).
4. Elevated-island filter (added): surface plateaus narrower than the max
   building size and higher than the opened surface are rejected.
5. Two passes: coarse unit height (5 m), then fine unit height (Da / 2)
   around the coarse labels.
6. Points within Da / 2 of the classification surface are ground.

Differences to the paper (documented in README): empty cells are filled from
the nearest filled cell and carry no data term; the surface is sampled with
bilinear interpolation and the acceptance band grows by half a cell of local
slope; existing Ground points are trusted seeds for the cell minimum; large
extents are tiled with a halo.
"""
import math
import time
import numpy as np
from scipy import ndimage
from . import threads

_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
_BIG = 6.0                     # cost of a label above the cell's lowest point
_MAX_TILE_CELLS = 360_000
_MAX_LABELS = 48
_AA_TERRAINS = ('automatic', 'flat', 'urban', 'rolling', 'mountainous', 'forest', 'mixed')
_AA_MODES = ('fast', 'balanced', 'high_accuracy')
_AA_SEED = 0x5A5F2026

# Terrain priors.  The measured slope, roughness, relief, density and point
# spacing refine every prior in auto_parameters(); these are the starting
# points, not fixed parameter sets.
_AA_PROFILES = {
    'flat':        dict(da=0.32, cell_mult=3.0, slope_floor=18.0, slope_margin=8.0,
                        island_floor=45.0, h_floor=1.5, coarse=4.0),
    'urban':       dict(da=0.35, cell_mult=2.0, slope_floor=30.0, slope_margin=10.0,
                        island_floor=60.0, h_floor=2.0, coarse=4.0),
    'rolling':     dict(da=0.42, cell_mult=2.0, slope_floor=35.0, slope_margin=10.0,
                        island_floor=45.0, h_floor=2.0, coarse=5.0),
    'mountainous': dict(da=0.50, cell_mult=1.5, slope_floor=50.0, slope_margin=12.0,
                        island_floor=40.0, h_floor=2.5, coarse=6.0),
    'forest':      dict(da=0.50, cell_mult=1.6, slope_floor=40.0, slope_margin=12.0,
                        island_floor=30.0, h_floor=1.8, coarse=6.0),
    'mixed':       dict(da=0.42, cell_mult=2.0, slope_floor=35.0, slope_margin=10.0,
                        island_floor=45.0, h_floor=2.0, coarse=5.0),
}

_AA_MODE_CFG = {
    'fast': dict(sample_points=48_000, da_scale=1.06, cell_scale=1.18,
                 block_cells=32, high_res_frac=0.12, slope_frac=0.88,
                 full_refine_frac=0.80, refine_dilate=0),
    'balanced': dict(sample_points=90_000, da_scale=1.0, cell_scale=1.0,
                     block_cells=16, high_res_frac=0.065, slope_frac=0.72,
                     full_refine_frac=0.65, refine_dilate=1),
    'high_accuracy': dict(sample_points=140_000, da_scale=0.88, cell_scale=0.82,
                          block_cells=8, high_res_frac=0.03, slope_frac=0.58,
                          full_refine_frac=0.55, refine_dilate=1),
}


def _row_steps(h, w, dx, dy):
    """Yield (y, xs, xp, has_pred) so that predecessors come first.

    Directions along x only are handled by the caller through transposition,
    so dy is always +1 or -1 here.
    """
    xs = np.arange(w)
    ys = range(h) if dy > 0 else range(h - 1, -1, -1)
    for y in ys:
        xp = xs - dx
        yp = y - dy
        if 0 <= yp < h:
            has = (xp >= 0) & (xp < w)
        else:
            has = np.zeros(w, dtype=bool)
        yield y, xs, np.clip(xp, 0, w - 1), has


def _oriented(dx, dy):
    """Return (transpose, dx', dy') so a sweep always runs along rows."""
    if dy == 0:
        return True, 0, dx
    return False, dx, dy


def ground_saliency(g, seg_thr, sub_thr):
    h, w = g.shape
    gamma = np.ones((h, w), dtype=np.float32)
    step = 1.0 / len(_DIRS)
    for dx, dy in _DIRS:
        tr, ox, oy = _oriented(dx, dy)
        gg = g.T if tr else g
        gm = gamma.T if tr else gamma
        hh, ww = gg.shape
        seg = np.zeros((hh, ww), dtype=np.int32)
        pred_y, pred_x = [], []
        for y, xs, xp, has in _row_steps(hh, ww, ox, oy):
            if not has.any():
                continue
            yp = y - oy
            diff = np.abs(gg[y] - gg[yp, xp])
            brk = has & (diff > seg_thr)
            seg[y] = np.where(has, seg[yp, xp], 0) + brk
            big = has & (diff > sub_thr)
            if big.any():
                pred_y.append(np.full(int(big.sum()), yp))
                pred_x.append(xp[big])
        if not pred_y:
            continue
        yy, xx = np.mgrid[0:hh, 0:ww]
        line = (xx - (ox * oy) * yy + hh).astype(np.int64)  # constant along the sweep line (oy = +-1)
        key = line * (int(seg.max()) + 2) + seg
        flagged = key[np.concatenate(pred_y), np.concatenate(pred_x)]
        gm -= step * np.isin(key, flagged)
    return np.clip(gamma, 0.0, 1.0)


BACKEND = {'gpu': False, 'threads': 1}


def _threads_count():
    return threads.count()

def _threads():
    return threads.count()

def _cuda():
    import os
    # The row-by-row sweep is launch-bound on a GPU (measured ~2x slower than the
    # threaded CPU path), so CUDA is opt-in: set NAKSHA_PLUGIN_SGF_GPU=1.
    if os.environ.get('NAKSHA_PLUGIN_SGF_GPU', '').strip().lower() not in ('1', 'true', 'yes', 'on'):
        return None
    if os.environ.get('NAKSHA_PLUGIN_NO_GPU', '').strip().lower() in ('1', 'true', 'yes', 'on'):
        return None
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return torch
    except Exception:
        pass
    return None


def _dir_cost(dcost, wreg, kbase, d, cell, kmax, dx, dy):
    """Path cost of one sweep direction. dcost: (h, w, L) float32."""
    h, w, nl = dcost.shape
    tr, ox, oy = _oriented(dx, dy)
    dc = dcost.transpose(1, 0, 2) if tr else dcost
    wr = wreg.T if tr else wreg
    kb = kbase.T if tr else kbase
    out = np.empty(dc.shape, dtype=np.float32)
    hh, ww = wr.shape
    idx_l = np.arange(nl, dtype=np.int32)[None, :]
    step_len = cell * (np.sqrt(2.0) if (dx and dy) else 1.0)
    o_vals = np.arange(-kmax, kmax + 1, dtype=np.int32)
    pen = np.array([float(np.arctan(abs(int(o)) * d / step_len)) for o in o_vals],
                   dtype=np.float32)
    prev = None
    for y, xs, xp, has in _row_steps(hh, ww, ox, oy):
        cur = dc[y].astype(np.float32, copy=True)
        if prev is not None and has.any():
            p = prev[xp]
            wv = wr[y][:, None]
            s = (kb[y] - kb[y - oy, xp])[:, None]
            best = p.min(axis=1, keepdims=True) + wv * (np.pi / 2)
            best = np.broadcast_to(best, p.shape).copy()
            # All label offsets in one vectorised gather.
            j = idx_l[:, :, None] + s[:, :, None] - o_vals[None, None, :]
            ok = (j >= 0) & (j < nl)
            jf = np.clip(j, 0, nl - 1).reshape(ww, nl * len(o_vals))
            cand = np.take_along_axis(p, jf, axis=1).reshape(ww, nl, len(o_vals))
            cand = cand + (wv * pen[None, :])[:, None, :]
            cand = np.where(ok, cand, np.inf)
            np.minimum(best, cand.min(axis=2), out=best)
            cur = cur + np.where(has[:, None], best, 0.0).astype(np.float32)
        cur -= cur.min(axis=1, keepdims=True)
        out[y] = cur
        prev = cur
    return out.transpose(1, 0, 2) if tr else out


_GPU_TABLES = {}


def _gpu_tables(h, w):
    """Precompute traversal index tables for all 8 directions on the GPU.

    Every direction is mapped to the same (Hmax, 8, Wmax) traversal table so a
    single batched tensor update advances all directions at the same time.
    Returns numpy arrays; the caller moves them to the device once.
    """
    key = (h, w)
    cached = _GPU_TABLES.get(key)
    if cached is not None:
        return cached
    Hmax, Wmax = max(h, w), max(h, w)
    D = len(_DIRS)
    idx = np.zeros((Hmax, D, Wmax), dtype=np.int64)
    valid = np.zeros((Hmax, D, Wmax), dtype=bool)
    prev_col = np.zeros((D, Wmax), dtype=np.int64)
    shift_valid = np.zeros((D, Wmax), dtype=bool)
    for di, (dx, dy) in enumerate(_DIRS):
        tr = dy == 0
        Hd = w if tr else h
        Wd = h if tr else w
        shift = 0 if tr else dx
        cs = np.arange(Wmax)
        cp = cs - shift
        shift_valid[di] = (cs < Wd) & (cp >= 0) & (cp < Wd)
        prev_col[di] = np.clip(cp, 0, Wmax - 1)
        rs = np.arange(Hd)
        if tr:
            x = rs if dx > 0 else (w - 1 - rs)
            base = np.repeat(x[:, None], Wd, axis=1)
            yy = np.broadcast_to(cs[None, :Wd], (Hd, Wd))
            idx[:Hd, di, :Wd] = yy * w + base
        else:
            yy = rs if dy > 0 else (h - 1 - rs)
            rows = np.repeat(yy[:, None] * w, Wd, axis=1)
            idx[:Hd, di, :Wd] = rows + cs[None, :Wd]
        valid[:Hd, di, :Wd] = True
    prev_valid = valid & shift_valid[None, :, :]
    prev_valid[0] = False
    # Keep the cache small (typically 1-2 grid shapes per run).
    _GPU_TABLES.clear()
    _GPU_TABLES[key] = (idx, valid, prev_col, prev_valid)
    return _GPU_TABLES[key]


def _aggregate_gpu(torch, dcost, wreg, kbase, d, cell, kmax):
    """Batched 8-direction semi-global aggregation on the CUDA device.

    All 8 sweep directions run together as one tensor batch.  Only the
    traversal steps (rows of the oriented grids) are sequential; every cell
    and every direction in a step is vectorised, and all label offsets are
    gathered in one operation.  This removes the per-direction-row Python loop
    and the per-offset kernel launches that made the earlier GPU path slower
    than the CPU.
    """
    dev = torch.device('cuda:0')
    h, w, nl = dcost.shape
    D = len(_DIRS)
    idx_np, valid_np, pcol_np, pvalid_np = _gpu_tables(h, w)
    idx_all = torch.from_numpy(idx_np.reshape(-1)).to(dev)
    valid_all = torch.from_numpy(valid_np).to(dev)
    pcol = torch.from_numpy(pcol_np).to(dev)
    pvalid_all = torch.from_numpy(pvalid_np).to(dev)
    dc_flat = torch.from_numpy(np.ascontiguousarray(dcost.reshape(-1, nl))).to(dev)
    wr_flat = torch.from_numpy(np.ascontiguousarray(wreg.reshape(-1))).to(dev)
    kb_flat = torch.from_numpy(np.ascontiguousarray(kbase.reshape(-1))).to(dev).long()
    total = torch.zeros((h * w, nl), dtype=torch.float32, device=dev)
    o_vals = torch.arange(-kmax, kmax + 1, dtype=torch.long, device=dev)
    step_lens = np.array([cell * (np.sqrt(2.0) if (dx and dy) else 1.0) for dx, dy in _DIRS],
                         dtype=np.float32)
    # Penalty uses the real step length, not the cell: compute per direction.
    pen_np = np.stack([
        [float(np.arctan(abs(int(o)) * d / sl)) for o in o_vals.cpu().numpy()]
        for sl in step_lens], axis=0).astype(np.float32)
    pen_dirs = torch.from_numpy(pen_np).to(dev)  # (D, O)
    l_idx = torch.arange(nl, device=dev)
    Hmax = idx_np.shape[0]
    Wmax = idx_np.shape[2]
    prev_dp = torch.zeros((D, Wmax, nl), dtype=torch.float32, device=dev)
    prev_kb = torch.zeros((D, Wmax), dtype=torch.long, device=dev)
    M = D * Wmax
    inf = float('inf')
    for s in range(Hmax):
        idx_s = idx_all[s * M:(s + 1) * M]
        valid_s = valid_all[s].reshape(M)
        pvalid_s = pvalid_all[s].reshape(M)
        vmask = valid_s.reshape(D, Wmax, 1)
        dc_cur = torch.index_select(dc_flat, 0, idx_s).reshape(D, Wmax, nl) * vmask
        kb_cur = torch.index_select(kb_flat, 0, idx_s).reshape(D, Wmax)
        w_cur = torch.index_select(wr_flat, 0, idx_s).reshape(D, Wmax) * valid_s.reshape(D, Wmax)
        # Shifted predecessor state (column shift differs per direction).
        col_exp = pcol.unsqueeze(-1).expand(D, Wmax, nl)
        p = torch.gather(prev_dp, 1, col_exp)
        kb_prev = torch.gather(prev_kb, 1, pcol)
        pv = pvalid_s.reshape(D, Wmax)
        shift = torch.where(pv, kb_cur - kb_prev, torch.zeros_like(kb_cur))
        # Best predecessor cost over all label offsets.
        pmin = p.min(dim=2, keepdim=True).values
        best = pmin + (w_cur * (np.pi / 2)).unsqueeze(-1)
        j = l_idx[None, None, :, None] + shift[:, :, None, None] - o_vals[None, None, None, :]
        ok = (j >= 0) & (j < nl) & pv[:, :, None, None]
        jf = j.clamp(0, nl - 1).reshape(M, nl * len(o_vals))
        p2 = p.reshape(M, nl)
        cand = p2.gather(1, jf).reshape(D, Wmax, nl, len(o_vals))
        cand = cand + pen_dirs[:, None, None, :] * w_cur[:, :, None, None]
        cand = torch.where(ok, cand, torch.full_like(cand, inf))
        best = torch.minimum(best, cand.min(dim=3).values)
        cur = dc_cur + torch.where(pv[:, :, None], best, torch.zeros_like(best))
        cur = cur - cur.min(dim=2, keepdim=True).values
        cur = torch.where(vmask, cur, torch.zeros_like(cur))
        total.index_add_(0, idx_s, cur.reshape(M, nl))
        prev_dp = cur
        prev_kb = torch.where(valid_s.reshape(D, Wmax), kb_cur, torch.zeros_like(kb_cur))
    return total.cpu().numpy().reshape(h, w, nl)


def _aggregate(dcost, wreg, kbase, d, cell, kmax):
    """Sum of the 8 directional minimum path costs (GPU if CUDA, else threads)."""
    torch = _cuda()
    if torch is not None and dcost.size >= 200_000:
        try:
            res = _aggregate_gpu(torch, dcost, wreg, kbase, d, cell, kmax)
            BACKEND['gpu'] = True
            return res
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    workers = max(1, min(_threads(), 8))
    BACKEND['threads'] = max(BACKEND['threads'], workers)
    if workers == 1:
        total = np.zeros_like(dcost)
        for dx, dy in _DIRS:
            total += _dir_cost(dcost, wreg, kbase, d, cell, kmax, dx, dy)
        return total
    from concurrent.futures import ThreadPoolExecutor
    total = np.zeros_like(dcost)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(lambda dd: _dir_cost(dcost, wreg, kbase, d, cell, kmax, dd[0], dd[1]), _DIRS):
            total += part
    return total


def _fill_empty(g, valid):
    if valid.all():
        return g
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return g[idx[0], idx[1]]


def _surface(g, valid, da, d1, cell, kmax_for, return_aux=False):
    """Run the coarse and fine passes; return the classification surface."""
    h, w = g.shape
    z0 = float(g.min())
    span = float(g.max()) - z0
    d1 = max(float(d1), span / (_MAX_LABELS - 1)) if span > 0 else float(d1)
    n1 = int(np.floor(span / d1)) + 1
    sal = ground_saliency(g, da, 3.0 * da)
    wreg = np.maximum(1.0 - sal, 0.04).astype(np.float32)
    wdat = np.where(valid, sal, 0.0).astype(np.float32)

    lab1 = z0 + np.arange(n1, dtype=np.float32) * d1
    diff = g[:, :, None] - lab1[None, None, :]
    dc = (1.0 - np.exp(-(diff ** 2) / (2.0 * d1 * d1))) * wdat[:, :, None]
    dc = np.where(diff < -1e-4, _BIG * np.maximum(wdat[:, :, None], 0.05), dc).astype(np.float32)
    del diff
    kb0 = np.zeros((h, w), dtype=np.int32)
    tot = _aggregate(dc, wreg, kb0, d1, cell, kmax_for(d1))
    k1 = tot.argmin(axis=2).astype(np.int32)
    del dc, tot
    c1 = z0 + k1 * d1

    d2 = da / 2.0
    m = int(np.ceil(d1 / d2))
    if m > 24:
        m = 24
        d2 = d1 / m
    nl2 = 2 * m + 1
    kstar = np.rint((c1 - z0) / d2).astype(np.int32)
    kb = (kstar - m).astype(np.int32)
    lab = z0 + (kb[:, :, None] + np.arange(nl2)[None, None, :]).astype(np.float32) * d2
    diff = g[:, :, None] - lab
    dc = (1.0 - np.exp(-(diff ** 2) / (2.0 * da * da))) * wdat[:, :, None]
    dc = np.where(diff < -1e-4, _BIG * np.maximum(wdat[:, :, None], 0.05), dc).astype(np.float32)
    del diff, lab
    tot = _aggregate(dc, wreg, kb, d2, cell, kmax_for(d2))
    k2 = tot.argmin(axis=2)
    surf = float(z0) + (kb + k2) * float(d2)
    info = dict(coarse_unit=d1, fine_unit=d2, labels=(n1, nl2),
                mean_saliency=float(sal.mean()))
    if return_aux:
        return surf.astype(np.float32), info, dict(sal=sal, g=g, valid=valid)
    return surf.astype(np.float32), info


def _classify_region_core(xyz, trusted, params, cell, origin, shape, trusted_only=False,
                         diagnostics=False):
    da = float(params.sgf_accuracy_m)
    h, w = shape
    x0, y0 = origin
    ix = np.clip(((xyz[:, 0] - x0) / cell).astype(np.int64), 0, w - 1)
    iy = np.clip(((xyz[:, 1] - y0) / cell).astype(np.int64), 0, h - 1)
    flat = iy * w + ix
    # Lowest point per cell; trusted (existing ground) points win in their cell.
    gmin = np.full(h * w, np.inf)
    np.minimum.at(gmin, flat, xyz[:, 2])
    tmin = np.full(h * w, np.inf)
    if trusted.any():
        np.minimum.at(tmin, flat[trusted], xyz[trusted, 2])
    if trusted_only:
        gcell = np.where(np.isfinite(tmin), tmin, np.inf).reshape(h, w)
    else:
        gcell = np.where(np.isfinite(tmin), tmin, gmin).reshape(h, w)
    valid = np.isfinite(gcell)
    if valid.sum() < 3:
        if diagnostics:
            return np.zeros(len(xyz), dtype=bool), {}, None
        return np.zeros(len(xyz), dtype=bool), {}
    g = _fill_empty(np.where(valid, gcell, 0.0), valid).astype(np.float32)
    slope_t = cell * np.tan(np.radians(params.sgf_max_slope_deg))

    def kmax_for(unit):
        return int(max(1, min(12, round(slope_t / unit))))

    surf, info, aux = _surface(g, valid, da, params.sgf_coarse_unit_m, cell, kmax_for,
                               return_aux=True)
    diag = None
    if diagnostics:
        gy0, gx0 = np.gradient(surf, cell)
        slope_deg = np.degrees(np.arctan(np.hypot(gx0, gy0)))
        resid = np.abs(g - surf)
        hres = max(1.0 * da, 0.35)
        diag = dict(sal=aux['sal'], valid=valid, slope_deg=slope_deg,
                    high_resid=valid & (resid > hres),
                    low_sal=valid & (aux['sal'] < 0.78),
                    origin=(x0, y0), shape=(h, w), cell=cell,
                    residual_p90=float(np.percentile(resid[valid], 90)),
                    slope_p90_deg=float(np.percentile(slope_deg[valid], 90)))
    island_cells = None
    island_h = float(getattr(params, 'sgf_island_height_m', 0.0))
    if island_h > 0:
        win = int(np.clip(round(float(params.sgf_island_size_m) / cell), 3, 101)) | 1
        opened = ndimage.maximum_filter(ndimage.minimum_filter(surf, size=win, mode='nearest'),
                                        size=win, mode='nearest')
        flagged = surf - opened > island_h
        # Only islands fully inside the extent count: a plateau that runs into
        # the data border cannot be shown to be surrounded by lower ground.
        lab, nlab = ndimage.label(flagged)
        if nlab:
            edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            flagged &= ~np.isin(lab, edge[edge > 0])
        island_cells = ndimage.binary_dilation(flagged, iterations=1)
        info['island_cells'] = int(island_cells.sum())
    # Sample the surface at the points (cell centres are the grid nodes).
    gy, gx = np.gradient(surf, cell)
    cy = (xyz[:, 1] - y0) / cell - 0.5
    cx = (xyz[:, 0] - x0) / cell - 0.5
    coords = np.vstack([cy, cx])
    cz = ndimage.map_coordinates(surf, coords, order=1, mode='nearest')
    slope = np.hypot(ndimage.map_coordinates(gx, coords, order=1, mode='nearest'),
                     ndimage.map_coordinates(gy, coords, order=1, mode='nearest'))
    tol = da / 2.0 + 0.5 * cell * slope
    dz = xyz[:, 2] - cz
    ground = (dz <= tol) & (dz >= -da / 2.0)
    if island_cells is not None:
        iy = np.clip(np.rint(cy).astype(np.int64), 0, h - 1)
        ix = np.clip(np.rint(cx).astype(np.int64), 0, w - 1)
        ground &= ~island_cells[iy, ix]
    ground |= trusted
    if diagnostics:
        return ground, info, diag
    return ground, info


def _classify_region(xyz, trusted, params, cell, origin, shape, trusted_only=False):
    ground, info = _classify_region_core(xyz, trusted, params, cell, origin, shape,
                                         trusted_only=trusted_only, diagnostics=False)
    return ground, info


def auto_cell_size(xyz):
    ext = xyz[:, :2].max(axis=0) - xyz[:, :2].min(axis=0)
    area = max(float(ext[0] * ext[1]), 1e-6)
    spacing = np.sqrt(area / max(len(xyz), 1))
    return float(np.clip(2.0 * spacing, 1.0, 5.0))


def _cell_quantile(flat, z, size, q):
    """Per-cell quantile of z without a Python cell loop."""
    counts = np.bincount(flat, minlength=size).astype(np.int64)
    active = counts > 0
    out = np.full(size, np.nan, dtype=np.float64)
    if not active.any():
        return out, counts
    order = np.lexsort((z, flat))
    sz = z[order]
    starts = np.zeros(size, dtype=np.int64)
    if size > 1:
        starts[1:] = np.cumsum(counts)[:-1]
    rank = starts[active] + np.floor(q * np.maximum(counts[active] - 1, 0)).astype(np.int64)
    out[active] = sz[rank]
    return out, counts


def auto_parameters(xyz, trusted, params, *, lo=None, hi=None, n_total=None):
    """Measure representative terrain properties and build the AA-SGF plan.

    The analysis uses a bounded deterministic random spatial sample (the
    caller's existing bounds are reused).  It never makes a full-dataset
    preprocessing or indexing pass.  Existing Ground points, when present,
    provide robust ground seeds; otherwise a low quantile per coarse cell is
    used.  No AI/ML model is involved.
    """
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    t_start = time.perf_counter()
    xyz = np.asarray(xyz, dtype=np.float64)
    trusted = np.asarray(trusted, dtype=bool)
    n = len(xyz)
    terrain_req = str(getattr(params, 'sgf_terrain', 'automatic') or 'automatic').lower()
    if terrain_req not in _AA_TERRAINS:
        terrain_req = 'automatic'
    mode = str(getattr(params, 'sgf_mode', 'balanced') or 'balanced').lower()
    if mode not in _AA_MODES:
        mode = 'balanced'
    cfg = _AA_MODE_CFG[mode]
    if lo is None or hi is None:
        lo = xyz[:, :2].min(axis=0)
        hi = xyz[:, :2].max(axis=0)
    if n_total is None:
        n_total = n
    extent = np.maximum(hi - lo, 1e-6)
    area = float(extent[0] * extent[1])
    density = float(n_total) / max(area, 1e-9)
    global_spacing = float(np.sqrt(area / max(n_total, 1)))

    target = min(int(cfg['sample_points']), n)
    if target < 4:
        idx = np.arange(n)
    elif target >= n:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(_AA_SEED)
        idx = rng.integers(0, n, target)
    sample = xyz[idx]
    ts = trusted[idx]
    ns = len(sample)
    xy = sample[:, :2]

    # Robust local point spacing from the sample, scaled back to full density.
    spacing = global_spacing
    try:
        if ns >= 8:
            tree = cKDTree(xy)
            dist, _ = tree.query(xy, k=min(4, ns), workers=threads.count())
            local = dist[:, 1]
            local = local[np.isfinite(local) & (local > 0)]
            if len(local):
                # Random sampling thins density by ns/n, so sample spacing is
                # larger by sqrt(n/ns).
                spacing = float(np.median(local) * math.sqrt(ns / max(n_total, 1)))
    except Exception:
        pass
    spacing = float(np.clip(spacing, 0.01, max(extent[0], extent[1])))
    # Nearest-neighbour distance is about half the regular-grid spacing; the
    # grid spacing is the SGF cell-size scale.
    grid_spacing = max(2.0 * spacing, 0.5 * global_spacing)

    # Coarse analysis grid over the sample (bounded to about 100x100 cells).
    big = float(max(extent[0], extent[1]))
    gcell = max(big / 96.0, 2.0 * spacing, 0.5)
    gnx = int(np.ceil(extent[0] / gcell)) + 1
    gny = int(np.ceil(extent[1] / gcell)) + 1
    gsize = gnx * gny
    gix = np.clip(((xy[:, 0] - lo[0]) / gcell).astype(np.int64), 0, gnx - 1)
    giy = np.clip(((xy[:, 1] - lo[1]) / gcell).astype(np.int64), 0, gny - 1)
    gflat = giy * gnx + gix
    low_grid, _ = _cell_quantile(gflat, sample[:, 2], gsize, 0.10)
    trusted_seed_cells = 0
    if ts.any():
        low_t, counts_t = _cell_quantile(gflat[ts], sample[ts, 2], gsize, 0.50)
        use = (counts_t > 0) & np.isfinite(low_t)
        low_grid[use] = low_t[use]
        trusted_seed_cells = int(use.sum())
    low_grid = low_grid.reshape(gny, gnx)
    valid = np.isfinite(low_grid)
    if valid.sum() < 4:
        low_grid = np.asarray([[float(np.median(sample[:, 2]))]], dtype=np.float64)
        valid = np.ones_like(low_grid, dtype=bool)
    valid_vals = low_grid[valid]
    filled = _fill_empty(np.where(valid, low_grid, 0.0), valid)
    gy_g, gx_g = np.gradient(filled, gcell)
    slope_grid = np.degrees(np.arctan(np.hypot(gx_g, gy_g)))
    slope_vals = slope_grid[valid]
    slope_p50 = float(np.percentile(slope_vals, 50))
    slope_p75 = float(np.percentile(slope_vals, 75))
    slope_p90 = float(np.percentile(slope_vals, 90))
    p10, p90 = np.percentile(valid_vals, [10, 90])
    relief = float(max(p90 - p10, 0.0))
    filtered = ndimage.median_filter(filled, size=3, mode='nearest')
    resid_grid = low_grid - filtered
    rv = resid_grid[valid]
    rough = float(1.4826 * np.median(np.abs(rv - np.median(rv)))) if len(rv) else 0.0
    rough = max(rough, 0.005)

    # Sample residuals against the robust low surface: elevated fraction and
    # connected elevated-cluster footprint give roof/terrace island size.
    cy = (sample[:, 1] - lo[1]) / gcell - 0.5
    cx = (sample[:, 0] - lo[0]) / gcell - 0.5
    low_surf = ndimage.map_coordinates(filled, np.vstack([cy, cx]), order=1, mode='nearest')
    zres = sample[:, 2] - low_surf
    elevated = (~ts) & (zres > 1.5)
    elevated_frac = float(elevated.mean()) if ns else 0.0
    footprint_w = 0.0
    elev_thr = max(1.2, 2.5 * rough + 0.35)
    cluster_pts = (~ts) & (zres > elev_thr)
    if cluster_pts.any():
        occ = np.zeros((gny, gnx), dtype=bool)
        occ[giy[cluster_pts], gix[cluster_pts]] = True
        lab, nlab = ndimage.label(occ)
        if nlab:
            widths = []
            for sl in ndimage.find_objects(lab):
                if sl is None:
                    continue
                hh = (sl[0].stop - sl[0].start) * gcell
                ww = (sl[1].stop - sl[1].start) * gcell
                width = max(hh, ww)
                if width >= max(3.0, 1.5 * gcell):
                    widths.append(width)
            if widths:
                footprint_w = float(np.percentile(widths, 90))

    # Resolve Automatic from measured slope, relief, roughness and clutter.
    if terrain_req == 'automatic':
        if slope_p75 < 6.0 and relief < 8.0 and rough < 0.5 and elevated_frac < 0.04:
            terrain = 'flat'
        elif elevated_frac > 0.30 and rough > 0.6:
            terrain = 'forest'
        elif slope_p75 > 20.0 or relief > 70.0:
            terrain = 'mountainous'
        elif elevated_frac > 0.08 and rough < 1.5 and slope_p75 < 10.0 and relief < 45.0:
            terrain = 'urban'
        elif slope_p75 > 7.0 or relief > 15.0 or rough > 0.4:
            terrain = 'rolling'
        else:
            terrain = 'mixed'
    else:
        terrain = terrain_req
    prof = _AA_PROFILES[terrain]

    # Auto-tuned SGF parameters from the measured terrain properties.  A
    # bounded safety floor keeps cells dense enough for stable ground seeds.
    cell = prof['cell_mult'] * cfg['cell_scale'] * grid_spacing
    cell = float(np.clip(cell, 1.0, 5.0))
    cell = max(cell, min(5.0, 1.25 * grid_spacing))
    da = prof['da'] + 0.35 * max(rough - 0.10, 0.0) \
        + 0.12 * max(slope_p75 - 10.0, 0.0) / 30.0 \
        + 0.10 * max(grid_spacing - 1.0, 0.0)
    da = float(np.clip(da * cfg['da_scale'], 0.20, 0.80))
    max_slope = float(np.clip(max(prof['slope_floor'], slope_p90 + prof['slope_margin']),
                              10.0, 75.0))
    cap_island = max(120.0, 2.5 * prof['island_floor'])
    island_size = float(np.clip(max(prof['island_floor'], 1.15 * footprint_w),
                                10.0, min(120.0, cap_island)))
    island_height = float(np.clip(max(prof['h_floor'], 3.5 * rough + 0.8),
                                  0.75, 4.0))
    coarse_unit = float(np.clip(max(prof['coarse'], relief / 15.0), 2.0, 8.0))

    # Optional per-parameter overrides from Advanced Settings.
    overrides = {}
    for key, field, default in (
            ('accuracy', 'sgf_accuracy_m', da),
            ('cell', 'sgf_cell_m', cell),
            ('coarse_unit', 'sgf_coarse_unit_m', coarse_unit),
            ('max_slope', 'sgf_max_slope_deg', max_slope),
            ('island_size', 'sgf_island_size_m', island_size),
            ('island_height', 'sgf_island_height_m', island_height)):
        if bool(getattr(params, 'sgf_override_' + key, False)):
            value = float(getattr(params, field))
            if key == 'cell' and value <= 0:
                value = cell
            overrides[key] = value
    eff = SimpleNamespace(**vars(params))
    eff.sgf_accuracy_m = float(overrides.get('accuracy', da))
    eff.sgf_cell_m = float(overrides.get('cell', cell))
    eff.sgf_coarse_unit_m = float(overrides.get('coarse_unit', coarse_unit))
    eff.sgf_max_slope_deg = float(overrides.get('max_slope', max_slope))
    eff.sgf_island_size_m = float(overrides.get('island_size', island_size))
    eff.sgf_island_height_m = float(overrides.get('island_height', island_height))
    plan = dict(
        terrain_requested=terrain_req, terrain=terrain, mode=mode,
        analysis_points=int(ns), analysis_s=float(time.perf_counter() - t_start),
        density_pts_m2=density, spacing_m=spacing, grid_spacing_m=grid_spacing,
        point_spacing_global_m=global_spacing,
        slope_p50_deg=slope_p50, slope_p75_deg=slope_p75, slope_p90_deg=slope_p90,
        roughness_m=rough,
        elevation_range_m=relief, elevated_fraction=elevated_frac,
        trusted_seed_cells=trusted_seed_cells, footprint_m=footprint_w,
        sgf_accuracy_m=eff.sgf_accuracy_m, sgf_cell_m=eff.sgf_cell_m,
        sgf_coarse_unit_m=eff.sgf_coarse_unit_m, sgf_max_slope_deg=eff.sgf_max_slope_deg,
        sgf_island_size_m=eff.sgf_island_size_m,
        sgf_island_height_m=eff.sgf_island_height_m,
        overrides=sorted(overrides), auto=True)
    return eff, plan


def _aligned_origin(origin, bounds_lo, cell):
    return (origin[0] + math.floor((bounds_lo[0] - origin[0]) / cell) * cell,
            origin[1] + math.floor((bounds_lo[1] - origin[1]) / cell) * cell)


def _classify_region_aligned(xyz, trusted, params, cell, grid_origin, bounds,
                             trusted_only=False, diagnostics=False):
    x0, y0, x1, y1 = bounds
    ox, oy = _aligned_origin(grid_origin, (x0, y0), cell)
    nx = int(np.ceil(max(x1 - ox, 0.0) / cell)) + 1
    ny = int(np.ceil(max(y1 - oy, 0.0) / cell)) + 1
    return _classify_region_core(xyz, trusted, params, cell, (ox, oy), (ny, nx),
                                 trusted_only=trusted_only, diagnostics=diagnostics)


def _adaptive_classify_region(xyz, trusted, params, base_cell, grid_origin, bounds,
                              plan, trusted_only=False):
    """Coarse cell for confident terrain, fine cell only for uncertain blocks.

    The coarse and fine grids share the global grid origin, so overlapping
    tiles and different resolutions evaluate the same coordinates with the
    same phase.  Uncertain blocks are grouped and refined in windows with a
    neighbourhood halo; the halo context matches the existing fixed SGF tiles.
    """
    cfg = _AA_MODE_CFG[plan['mode']]
    coarse_cell = base_cell * 2.0
    check = None
    coarse, cinfo, diag = _classify_region_aligned(
        xyz, trusted, params, coarse_cell, grid_origin, bounds,
        trusted_only=trusted_only, diagnostics=True)
    stats = dict(adaptive=True, adaptive_coarse_cell_m=coarse_cell,
                 adaptive_base_cell_m=base_cell, adaptive_blocks=0,
                 adaptive_refined_blocks=0, adaptive_refined=True,
                 adaptive_full_refine=False, adaptive_refined_fraction=0.0)
    if diag is None:
        stats.update(cinfo)
        return coarse, stats
    hc, wc = diag['shape']
    B = max(4, int(cfg['block_cells']))
    nby = int(np.ceil(hc / B))
    nbx = int(np.ceil(wc / B))
    ph, pw = nby * B, nbx * B

    def block_sum(mask):
        pad = np.zeros((ph, pw), dtype=np.int32)
        pad[:hc, :wc] = mask.astype(np.int32)
        return pad.reshape(nby, B, nbx, B).sum(axis=(1, 3))

    valid_b = block_sum(diag['valid'])
    res_b = block_sum(diag['high_resid'])
    denom = np.maximum(valid_b, 1)
    res_frac = res_b / denom
    # 90th percentile slope per block (invalid cells ignored).
    slope_pad = np.zeros((ph, pw), dtype=np.float32)
    slope_pad[:hc, :wc] = np.where(diag['valid'], diag['slope_deg'], 0.0)
    slope_b = np.percentile(slope_pad.reshape(nby, B, nbx, B), 90, axis=(1, 3))
    slope_limit = max(12.0, float(params.sgf_max_slope_deg) * float(cfg['slope_frac']))
    uncertain = (valid_b > 0) & ((res_frac > cfg['high_res_frac']) |
                                 (slope_b > slope_limit))
    stats['adaptive_blocks'] = int((valid_b > 0).sum())
    stats['adaptive_block_cells'] = int(B * B)
    stats['adaptive_block_res_frac'] = float(cfg['high_res_frac'])
    stats['adaptive_block_slope_frac'] = float(cfg['slope_frac'])
    stats['adaptive_coarse_slope_p90_deg'] = float(diag.get('slope_p90_deg', 0.0))
    nvalid = int((valid_b > 0).sum())
    nunc = int(uncertain.sum())
    if nunc == 0 or nvalid == 0:
        stats.update({k: v for k, v in cinfo.items() if k not in stats})
        stats['adaptive_refined'] = False
        return coarse, stats

    # Refine a one-block margin around uncertain blocks so resolution
    # transitions stay in simple terrain, away from objects/slopes.
    dil = int(cfg['refine_dilate'])
    if dil > 0:
        uncertain = ndimage.binary_dilation(uncertain, iterations=dil)
        uncertain &= (valid_b > 0)
    nunc = int(uncertain.sum())
    stats['adaptive_refined_blocks'] = nunc
    stats['adaptive_refined_fraction'] = float(nunc / max(nvalid, 1))
    if nunc / max(nvalid, 1) >= float(cfg['full_refine_frac']):
        bx0, by0 = _aligned_origin(grid_origin, (bounds[0], bounds[1]), base_cell)
        bnx = int(np.ceil(max(bounds[2] - bx0, 0.0) / base_cell)) + 1
        bny = int(np.ceil(max(bounds[3] - by0, 0.0) / base_cell)) + 1
        fine, finfo = _classify_region_core(
            xyz, trusted, params, base_cell, (bx0, by0), (bny, bnx),
            trusted_only=trusted_only, diagnostics=False)
        stats.update({k: v for k, v in finfo.items() if k not in stats})
        stats['adaptive_full_refine'] = True
        return fine, stats

    labels, nlab = ndimage.label(uncertain, structure=np.ones((3, 3), dtype=np.int32))
    origin_c = diag['origin']
    block_size = B * coarse_cell
    bx = np.clip(((xyz[:, 0] - origin_c[0]) / block_size).astype(np.int64), 0, nbx - 1)
    by = np.clip(((xyz[:, 1] - origin_c[1]) / block_size).astype(np.int64), 0, nby - 1)
    point_label = labels[by, bx]
    out = coarse.copy()
    halo_cells = 55
    halo_m = halo_cells * base_cell
    slices = ndimage.find_objects(labels)
    base_origin = _aligned_origin(grid_origin, (bounds[0], bounds[1]), base_cell)
    for lab_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        r0, r1 = sl[0].start, sl[0].stop
        c0, c1 = sl[1].start, sl[1].stop
        core_x0 = origin_c[0] + c0 * block_size
        core_x1 = origin_c[0] + c1 * block_size
        core_y0 = origin_c[1] + r0 * block_size
        core_y1 = origin_c[1] + r1 * block_size
        wx0 = max(bounds[0], core_x0 - halo_m)
        wx1 = min(bounds[2], core_x1 + halo_m)
        wy0 = max(bounds[1], core_y0 - halo_m)
        wy1 = min(bounds[3], core_y1 + halo_m)
        in_win = ((xyz[:, 0] >= wx0) & (xyz[:, 0] < wx1) &
                  (xyz[:, 1] >= wy0) & (xyz[:, 1] < wy1))
        target = (point_label == lab_id) & in_win
        if not target.any():
            continue
        sub_idx = np.flatnonzero(in_win)
        fx, fy = _aligned_origin(grid_origin, (wx0, wy0), base_cell)
        fnx = int(np.ceil(max(wx1 - fx, 0.0) / base_cell)) + 1
        fny = int(np.ceil(max(wy1 - fy, 0.0) / base_cell)) + 1
        fine_sub, _ = _classify_region_core(
            xyz[sub_idx], trusted[sub_idx], params, base_cell, (fx, fy), (fny, fnx),
            trusted_only=trusted_only, diagnostics=False)
        local_target = point_label[sub_idx] == lab_id
        assign_idx = sub_idx[local_target]
        out[assign_idx] = fine_sub[local_target]
    stats.update({k: v for k, v in cinfo.items() if k not in stats})
    return out, stats


def _use_v2():
    import os
    if os.environ.get('NAKSHA_PLUGIN_SGF_ENGINE', '').strip().lower() == 'legacy':
        return False
    try:
        from .sgf_engine import engine_available
        return engine_available()
    except Exception:
        return False


def _replace_params(params, changes):
    import dataclasses
    try:
        return dataclasses.replace(params, **changes)
    except TypeError:
        for k, v in changes.items():
            setattr(params, k, v)
        return params


def _apply_ground_limits(params, plan=None):
    """The ground fields keep their meaning with SGF: terrain angle caps the
    steepest ground slope; Max building size sets automatic island size unless explicitly overridden. Iteration angle/distance are applied by the engine."""
    import dataclasses
    changes = {}
    if getattr(params, 'adaptive_thresholds', False) and plan and plan.get('slope_p90_deg') is not None:
        # Auto - Adaptive preset: the host's own formula from the robust (P90) ground slope.
        p90 = float(plan['slope_p90_deg'])
        changes['terrain_angle_deg'] = float(np.clip(p90 + 12.0, 15.0, 88.0))
        changes['iteration_angle_deg'] = float(np.clip(4.0 + 10.0 * p90 / 45.0, 4.0, 14.0))
        changes['iteration_distance_m'] = float(np.clip(0.50 + 0.90 * p90 / 45.0, 0.50, 1.40))
        params = _replace_params(params, changes)
        changes = {}
    terrain = float(getattr(params, 'terrain_angle_deg', 90.0))
    if 0.0 < terrain < float(params.sgf_max_slope_deg):
        changes['sgf_max_slope_deg'] = terrain
    mb = float(getattr(params, 'max_building_size_m', 60.0))
    if getattr(params, 'sgf_auto', False) and not getattr(params, 'sgf_override_island_size', False):
        changes['sgf_island_size_m'] = mb
    if not changes:
        return params
    return _replace_params(params, changes)


def sgf_ground_mask(xyz, trusted, params, check_cancel=lambda: None, progress=lambda p, t: None,
                    trusted_only=False, return_surface=False):
    """Return (ground bool mask over xyz, stats). trusted marks existing Ground."""
    xyz = np.asarray(xyz, dtype=np.float64)
    trusted = np.asarray(trusted, dtype=bool)
    n = len(xyz)
    if n < 3:
        return np.zeros(n, dtype=bool), dict(sgf_cells=0)
    BACKEND['gpu'] = False
    BACKEND['threads'] = 1
    lo = xyz[:, :2].min(axis=0)
    hi = xyz[:, :2].max(axis=0)
    auto = bool(getattr(params, 'sgf_auto', False))
    plan = None
    if auto:
        check_cancel()
        progress(1, 'AA-SGF: analysing representative terrain sample')
        params, plan = auto_parameters(xyz, trusted, params, lo=lo, hi=hi, n_total=n)
    params = _apply_ground_limits(params, plan)
    cell = float(params.sgf_cell_m) or auto_cell_size(xyz)
    nx = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / cell)) + 1
    stats = dict(sgf_cell_m=cell, sgf_grid=(ny, nx), sgf_tiles=1)
    if plan is not None:
        stats.update(plan)
        stats['aa_sgf'] = True
    if _use_v2():
        # Engine v2: one global raster, native kernels, no resolution patchwork or
        # tile cuts (see sgf_engine.py). The legacy path stays for A/B comparison
        # (NAKSHA_PLUGIN_SGF_ENGINE=legacy) and for hosts without numba.
        from .sgf_engine import sgf_ground_v2
        ground, info = sgf_ground_v2(np.ascontiguousarray(xyz), trusted, params, cell,
                                     check_cancel, progress, return_surface=return_surface,
                                     trusted_only=trusted_only)
        stats.update(info)
        stats['sgf_tiles'] = int(info.get('blocks', 1))
        BACKEND['threads'] = _threads_count()
        return ground, stats
    stats['sgf_engine'] = 'legacy'  # no numba (or NAKSHA_PLUGIN_SGF_ENGINE=legacy): slower, weaker
    grid_origin = (float(lo[0]), float(lo[1]))
    full_bounds = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    if nx * ny <= _MAX_TILE_CELLS:
        progress(5, 'AA-SGF: aggregating costs' if auto else 'SGF: aggregating costs')
        check_cancel()
        if auto:
            ground, info = _adaptive_classify_region(
                xyz, trusted, params, cell, grid_origin, full_bounds, plan,
                trusted_only=trusted_only)
        else:
            ground, info = _classify_region(xyz, trusted, params, cell, grid_origin, (ny, nx),
                                            trusted_only=trusted_only)
        stats.update(info)
        progress(95, 'AA-SGF: surface classified' if auto else 'SGF: surface classified')
        return ground, stats

    # Tile with a halo; every tile only keeps the points of its core.
    halo = 55
    side = int(np.sqrt(_MAX_TILE_CELLS)) - 2 * halo
    if auto:
        # Align tile cores to the global adaptive block grid so a block is
        # never split between two tiles.
        B = max(4, int(_AA_MODE_CFG[plan['mode']]['block_cells']))
        unit = B * 2
        if side >= unit:
            side = (side // unit) * unit
    ntx, nty = -(-nx // side), -(-ny // side)
    ground = np.zeros(n, dtype=bool)
    tx = np.minimum(((xyz[:, 0] - lo[0]) / cell).astype(np.int64) // side, ntx - 1)
    ty = np.minimum(((xyz[:, 1] - lo[1]) / cell).astype(np.int64) // side, nty - 1)
    tid = ty * ntx + tx
    order = np.argsort(tid, kind='stable')
    bounds_idx = np.searchsorted(tid[order], np.arange(ntx * nty + 1))
    stats['sgf_tiles'] = ntx * nty
    halo_span = 1
    n_refined_tiles = 0
    for t in range(ntx * nty):
        check_cancel()
        label = 'AA-SGF' if auto else 'SGF'
        progress(5 + 90 * t / (ntx * nty), f'{label}: tile {t + 1}/{ntx * nty}')
        core = order[bounds_idx[t]:bounds_idx[t + 1]]
        if not len(core):
            continue
        tyy, txx = divmod(t, ntx)
        cx0 = lo[0] + (txx * side - halo) * cell
        cy0 = lo[1] + (tyy * side - halo) * cell
        cx1 = lo[0] + ((txx + 1) * side + halo) * cell
        cy1 = lo[1] + ((tyy + 1) * side + halo) * cell
        nb = []
        for ddy in range(-halo_span, halo_span + 1):
            for ddx in range(-halo_span, halo_span + 1):
                ux, uy = txx + ddx, tyy + ddy
                if 0 <= ux < ntx and 0 <= uy < nty:
                    u = uy * ntx + ux
                    nb.append(order[bounds_idx[u]:bounds_idx[u + 1]])
        cand = np.concatenate(nb)
        p = xyz[cand]
        keep = (p[:, 0] >= cx0) & (p[:, 0] < cx1) & (p[:, 1] >= cy0) & (p[:, 1] < cy1)
        cand = cand[keep]
        tile_bounds = (float(cx0), float(cy0), float(cx1), float(cy1))
        if auto:
            res, tinfo = _adaptive_classify_region(
                xyz[cand], trusted[cand], params, cell, grid_origin, tile_bounds, plan,
                trusted_only=trusted_only)
            if tinfo.get('adaptive_refined'):
                n_refined_tiles += 1
        else:
            res, tinfo = _classify_region_aligned(
                xyz[cand], trusted[cand], params, cell, grid_origin, tile_bounds,
                trusted_only=trusted_only)
        is_core = np.isin(cand, core)
        ground[cand[is_core]] = res[is_core]
    if auto:
        stats['aa_refined_tiles'] = int(n_refined_tiles)
    progress(95, 'AA-SGF: tiles merged' if auto else 'SGF: tiles merged')
    return ground, stats
