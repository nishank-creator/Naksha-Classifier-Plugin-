"""SGF ground engine v2: one global raster, native kernels, no resolution patchwork.

Root causes of the artifacts seen with the earlier engine (measured on a 47 M
point corridor, see README "SGF engine v2"):

* Contour banding: the fine pass snaps the surface to a Da/2 height lattice. On
  a slope this is a staircase, and the fixed acceptance band against a staircase
  alternately accepts and rejects stripes of real ground.
* Ground layer cut: the surface is the LOWER envelope (labels never exceed the
  lowest point of a cell) but real ground returns form a 0.3-0.5 m thick layer
  (noise + low vegetation). A band of Da/2 above the envelope only keeps its
  bottom, so cells lose most of their ground points (fragmented, uneven cover).
* Patchwork: "adaptive" re-solving of uncertain blocks on a different cell size,
  and point tiles with hard core cuts, give different quantisation phases and
  seams between neighbouring regions.

What this engine does instead (no AI/ML, no coordinate change, no new points):

1. One pass over the points builds the cell raster (lowest, second-lowest,
   count, lowest trusted point). Isolated single low points and isolated low
   cells (no similar neighbour -> not a channel) are ignored as seeds.
2. Ground saliency + 8-direction semi-global aggregation (coarse then fine),
   native multithreaded numba kernels. Rasters over one block are solved in
   overlapping blocks that are feather-blended, never cut.
3. Edge-preserving bilateral smoothing removes the staircase while steps larger
   than ~2*Da (scarps, kerbs, embankment toes) are kept.
4. Roof/terrace islands enclosed by lower ground are removed (global opening).
5. Points are tested against the bilinear surface with a slope-adaptive band.
6. Progressive densification: accepted ground gives a confidence-weighted local
   offset/roughness raster (window of 5 cells, >= 3 supporting points). Rejected
   points that fit that refined surface, stay within a bounded distance of the
   SGF surface and lie outside islands are recovered, so the whole ground layer
   is classified instead of its bottom edge.
"""
import math
import os
import warnings
import time
import numpy as np
from scipy import ndimage
from . import threads

if 'NUMBA_CACHE_DIR' not in os.environ:
    _base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    os.environ['NUMBA_CACHE_DIR'] = os.path.join(_base, 'Naksha', 'numba')
try:
    from numba import njit, prange
    HAVE_NUMBA = os.environ.get('NAKSHA_PLUGIN_NO_NUMBA', '').strip().lower() not in ('1', 'true', 'yes')
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
_BIG = 6.0
_MAX_BLOCK_CELLS = 900_000
_HALO = 48
_MAX_GLOBAL_CELLS = 40_000_000
_MAX_LABELS = 48
_CONF_SAL = 0.4        # saliency needed for a cell to count as confident ground seed
_ANCHOR_W = 0.15       # data weight of interpolated (non-confident) cells

if HAVE_NUMBA:
    @njit(cache=True)
    def _k_bin(xyz, trusted, x0, y0, inv, w, h, m1, m2, cnt, tmin):
        for i in range(xyz.shape[0]):
            cx = int((xyz[i, 0] - x0) * inv)
            cy = int((xyz[i, 1] - y0) * inv)
            if cx < 0:
                cx = 0
            elif cx >= w:
                cx = w - 1
            if cy < 0:
                cy = 0
            elif cy >= h:
                cy = h - 1
            c = cy * w + cx
            z = xyz[i, 2]
            cnt[c] += 1
            if z < m1[c]:
                m2[c] = m1[c]
                m1[c] = z
            elif z < m2[c]:
                m2[c] = z
            if trusted[i] and z < tmin[c]:
                tmin[c] = z

    @njit(parallel=True, cache=True)
    def _k_saliency(g, gamma, sx, sy, dx, dy, seg_thr, sub_thr, step, max_len):
        h, w = g.shape
        for k in prange(sx.shape[0]):
            buf = np.empty(max(h, w) + 2, np.int64)
            nbuf = 0
            x = sx[k]
            y = sy[k]
            px = 0
            py = 0
            while x >= 0 and x < w and y >= 0 and y < h:
                if nbuf > 0:
                    diff = abs(g[y, x] - g[py, px])
                    if diff > seg_thr:
                        if diff > sub_thr and nbuf <= max_len:
                            for q in range(nbuf):
                                gamma[buf[q] // w, buf[q] % w] -= step
                        nbuf = 0
                buf[nbuf] = y * w + x
                nbuf += 1
                px = x
                py = y
                x += dx
                y += dy

    @njit(parallel=True, cache=True)
    def _k_sweep(dc, wreg, kbase, total, sx, sy, dx, dy, pen, kmax):
        h, w, nl = dc.shape
        hpi = np.float32(np.pi / 2.0)
        for k in prange(sx.shape[0]):
            prev = np.empty(nl, np.float32)
            cur = np.empty(nl, np.float32)
            x = sx[k]
            y = sy[k]
            first = True
            px = 0
            py = 0
            while x >= 0 and x < w and y >= 0 and y < h:
                if first:
                    for i in range(nl):
                        cur[i] = dc[y, x, i]
                else:
                    s = kbase[y, x] - kbase[py, px]
                    wv = wreg[y, x]
                    pm = prev[0]
                    for i in range(1, nl):
                        if prev[i] < pm:
                            pm = prev[i]
                    far = pm + wv * hpi
                    for i in range(nl):
                        best = far
                        for o in range(-kmax, kmax + 1):
                            j = i + s - o
                            if j >= 0 and j < nl:
                                c = prev[j] + wv * pen[abs(o)]
                                if c < best:
                                    best = c
                        cur[i] = dc[y, x, i] + best
                m = cur[0]
                for i in range(1, nl):
                    if cur[i] < m:
                        m = cur[i]
                for i in range(nl):
                    cur[i] -= m
                    total[y, x, i] += cur[i]
                tmp = prev
                prev = cur
                cur = tmp
                first = False
                px = x
                py = y
                x += dx
                y += dy

    @njit(cache=True)
    def _bilinear(a, fx, fy, h, w):
        x0 = int(np.floor(fx))
        y0 = int(np.floor(fy))
        tx = fx - x0
        ty = fy - y0
        x1 = x0 + 1
        y1 = y0 + 1
        if x0 < 0:
            x0 = 0
        if x1 < 0:
            x1 = 0
        if x0 > w - 1:
            x0 = w - 1
        if x1 > w - 1:
            x1 = w - 1
        if y0 < 0:
            y0 = 0
        if y1 < 0:
            y1 = 0
        if y0 > h - 1:
            y0 = h - 1
        if y1 > h - 1:
            y1 = h - 1
        return ((a[y0, x0] * (1.0 - tx) + a[y0, x1] * tx) * (1.0 - ty)
                + (a[y1, x0] * (1.0 - tx) + a[y1, x1] * tx) * ty)

    @njit(parallel=True, cache=True)
    def _k_first_pass(xyz, x0, y0, inv, surf, tol, lowtol, h, w, ground):
        for i in prange(xyz.shape[0]):
            fx = (xyz[i, 0] - x0) * inv - 0.5
            fy = (xyz[i, 1] - y0) * inv - 0.5
            r = xyz[i, 2] - _bilinear(surf, fx, fy, h, w)
            ground[i] = (r <= _bilinear(tol, fx, fy, h, w)) and (r >= -lowtol)

    @njit(parallel=True, cache=True)
    def _k_iter_pass(xyz, ground, surf, dcell, x0, y0, inv, h, w, dist, tan_a, reduce_edge,
                     edge_len, floor, island_any, island, out):
        """iteration limits on top of the SGF surface: a point above the surface
        joins the ground when it is within the iteration distance AND the angle from its
        nearest ground to it stays below the iteration angle (reduced for short edges)."""
        for i in prange(xyz.shape[0]):
            if ground[i]:
                continue
            fx = (xyz[i, 0] - x0) * inv - 0.5
            fy = (xyz[i, 1] - y0) * inv - 0.5
            dz = xyz[i, 2] - _bilinear(surf, fx, fy, h, w)
            if dz <= floor or dz > dist:
                continue
            cx = int((xyz[i, 0] - x0) * inv)
            cy = int((xyz[i, 1] - y0) * inv)
            if cx < 0:
                cx = 0
            elif cx >= w:
                cx = w - 1
            if cy < 0:
                cy = 0
            elif cy >= h:
                cy = h - 1
            if island_any and island[cy, cx]:
                continue
            hd = dcell[cy, cx]
            if hd < 1.0 / inv:
                hd = 1.0 / inv
            t = tan_a
            if reduce_edge and hd < edge_len:
                t = tan_a * hd / edge_len
            if dz <= t * hd:
                out[i] = True

    @njit(parallel=True, cache=True)
    def _k_resid(xyz, x0, y0, inv, surf, h, w, out):
        for i in prange(xyz.shape[0]):
            fx = (xyz[i, 0] - x0) * inv - 0.5
            fy = (xyz[i, 1] - y0) * inv - 0.5
            out[i] = xyz[i, 2] - _bilinear(surf, fx, fy, h, w)

    @njit(cache=True)
    def _k_tri_grid(px, py, pz, simp, x0, y0, inv, h, w, emax, tan_lim):
        """Cell -> usable-triangle lists (CSR). A triangle is unusable when an edge is longer
        than emax (a gap, never bridged) or its plane is steeper than tan_lim."""
        m = simp.shape[0]
        usable = np.zeros(m, np.bool_)
        cnt = np.zeros(h * w + 1, np.int64)
        e2 = emax * emax
        for t in range(m):
            a = simp[t, 0]
            b = simp[t, 1]
            c = simp[t, 2]
            if ((px[a] - px[b]) ** 2 + (py[a] - py[b]) ** 2 > e2 or
                    (px[b] - px[c]) ** 2 + (py[b] - py[c]) ** 2 > e2 or
                    (px[c] - px[a]) ** 2 + (py[c] - py[a]) ** 2 > e2):
                continue
            ux = px[b] - px[a]
            uy = py[b] - py[a]
            uz = pz[b] - pz[a]
            vx = px[c] - px[a]
            vy = py[c] - py[a]
            vz = pz[c] - pz[a]
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            if abs(nz) < 1e-12 or math.sqrt(nx * nx + ny * ny) / abs(nz) > tan_lim:
                continue
            usable[t] = True
            xa = min(px[a], px[b], px[c])
            xb = max(px[a], px[b], px[c])
            ya = min(py[a], py[b], py[c])
            yb = max(py[a], py[b], py[c])
            c0 = max(int((xa - x0) * inv), 0)
            c1 = min(int((xb - x0) * inv), w - 1)
            r0 = max(int((ya - y0) * inv), 0)
            r1 = min(int((yb - y0) * inv), h - 1)
            for r in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    cnt[r * w + cc + 1] += 1
        for i in range(h * w):
            cnt[i + 1] += cnt[i]
        lst = np.empty(cnt[h * w], np.int64)
        pos = cnt[:-1].copy()
        for t in range(m):
            if not usable[t]:
                continue
            a = simp[t, 0]
            b = simp[t, 1]
            c = simp[t, 2]
            xa = min(px[a], px[b], px[c])
            xb = max(px[a], px[b], px[c])
            ya = min(py[a], py[b], py[c])
            yb = max(py[a], py[b], py[c])
            c0 = max(int((xa - x0) * inv), 0)
            c1 = min(int((xb - x0) * inv), w - 1)
            r0 = max(int((ya - y0) * inv), 0)
            r1 = min(int((yb - y0) * inv), h - 1)
            for r in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    lst[pos[r * w + cc]] = t
                    pos[r * w + cc] += 1
        return cnt, lst

    @njit(parallel=True, cache=True)
    def _k_tin_accept(q, off, lst, simp, px, py, pz, x0, y0, inv, h, w, tolb, wb, hb, upward, out):
        for i in prange(q.shape[0]):
            qx = q[i, 0]
            qy = q[i, 1]
            qz = q[i, 2]
            cx = min(max(int((qx - x0) * inv), 0), w - 1)
            cy = min(max(int((qy - y0) * inv), 0), h - 1)
            bx = min(max(int((qx - x0) * inv / 3.0), 0), wb - 1)
            by = min(max(int((qy - y0) * inv / 3.0), 0), hb - 1)
            tol = tolb[by * wb + bx]
            for k in range(off[cy * w + cx], off[cy * w + cx + 1]):
                t = lst[k]
                a = simp[t, 0]
                b = simp[t, 1]
                c = simp[t, 2]
                den = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
                if abs(den) < 1e-12:
                    continue
                l1 = ((py[b] - py[c]) * (qx - px[c]) + (px[c] - px[b]) * (qy - py[c])) / den
                l2 = ((py[c] - py[a]) * (qx - px[c]) + (px[a] - px[c]) * (qy - py[c])) / den
                l3 = 1.0 - l1 - l2
                if l1 < -1e-9 or l2 < -1e-9 or l3 < -1e-9:
                    continue
                d = qz - (l1 * pz[a] + l2 * pz[b] + l3 * pz[c])
                if d <= tol and d >= (0.0 if upward else -tol):
                    out[i] = True
                break

    @njit(cache=True)
    def _k_cell_stats(xyz, ground, x0, y0, inv, surf, h, w, cnt, s1, s2):
        for i in range(xyz.shape[0]):
            if not ground[i]:
                continue
            cx = int((xyz[i, 0] - x0) * inv)
            cy = int((xyz[i, 1] - y0) * inv)
            if cx < 0:
                cx = 0
            elif cx >= w:
                cx = w - 1
            if cy < 0:
                cy = 0
            elif cy >= h:
                cy = h - 1
            fx = (xyz[i, 0] - x0) * inv - 0.5
            fy = (xyz[i, 1] - y0) * inv - 0.5
            r = xyz[i, 2] - _bilinear(surf, fx, fy, h, w)
            c = cy * w + cx
            cnt[c] += 1.0
            s1[c] += r
            s2[c] += r * r

    @njit(parallel=True, cache=True)
    def _k_densify(xyz, x0, y0, inv, surf, resid, tol2, rmax, support, island, h, w,
                   ground, hi_cap, lo_cap):
        for i in prange(xyz.shape[0]):
            if ground[i]:
                continue
            fx = (xyz[i, 0] - x0) * inv - 0.5
            fy = (xyz[i, 1] - y0) * inv - 0.5
            r0 = xyz[i, 2] - _bilinear(surf, fx, fy, h, w)
            if r0 > hi_cap or r0 < -lo_cap:
                continue
            cx = int(round(fx))
            cy = int(round(fy))
            if cx < 0:
                cx = 0
            elif cx >= w:
                cx = w - 1
            if cy < 0:
                cy = 0
            elif cy >= h:
                cy = h - 1
            if island[cy, cx] or support[cy, cx] < 3.0:
                continue
            rr = _bilinear(resid, fx, fy, h, w)
            if rr > rmax:
                rr = rmax
            elif rr < -rmax:
                rr = -rmax
            t2 = _bilinear(tol2, fx, fy, h, w)
            d = r0 - rr
            if d <= t2 and d >= -t2:
                ground[i] = True


_TIN_MAX_POINTS = 3_000_000
_TIN_CANDIDATE_CHUNK = 200_000


def _tin_refine(xyz, ground, surf, slope_r, island, x0, y0, cell, da, slope, upward, stats,
                check_cancel=lambda: None, params=None):
    """Selective local TIN refinement (uncertain cells only).

    Uncertain = cells where points just outside the SGF acceptance band make up a large
    share of the cell (incomplete ground patch) or where the surface is steep. A Delaunay
    TIN is built ONLY from the accepted ground points in and around those cells (thinned to
    their per-sub-cell median), and a rejected candidate joins the ground when it lies on
    its triangle plane within a tolerance from the local robust (MAD) roughness. Triangles
    with long edges or an over-steep plane never accept anything, so no gap is bridged
    and no point is created or moved.
    """
    from scipy.spatial import Delaunay
    t0 = time.perf_counter()
    h, w = surf.shape
    n = len(xyz)
    inv = 1.0 / cell
    r0 = np.empty(n, dtype=np.float32)
    _k_resid(xyz, x0, y0, inv, surf, h, w, r0)
    sl = np.minimum(slope_r, np.tan(np.radians(slope)))
    hi_r = (3.0 * da + 0.5 * cell * sl).ravel()
    lo = 0.0 if upward else 1.5 * da
    cand = np.flatnonzero((~ground) & (r0 > -lo) & (r0 < float(hi_r.max())))
    if not len(cand):
        return 0
    cix = np.clip(((xyz[cand, 0] - x0) * inv).astype(np.int64), 0, w - 1)
    ciy = np.clip(((xyz[cand, 1] - y0) * inv).astype(np.int64), 0, h - 1)
    cc = ciy * w + cix
    keep = (r0[cand] < hi_r[cc]) & ~island.ravel()[cc]
    cand, cc = cand[keep], cc[keep]
    if not len(cand):
        return 0
    check_cancel()
    gidx = np.flatnonzero(ground)
    gix = np.clip(((xyz[gidx, 0] - x0) * inv).astype(np.int64), 0, w - 1)
    giy = np.clip(((xyz[gidx, 1] - y0) * inv).astype(np.int64), 0, h - 1)
    gc = giy * w + gix
    del gix, giy
    nc = np.bincount(cc, minlength=h * w).reshape(h, w).astype(np.float64)
    ng = np.bincount(gc, minlength=h * w).reshape(h, w).astype(np.float64)
    frac = nc / np.maximum(nc + ng, 1.0)
    uncertain = (nc >= 3) & ((frac > 0.2) | (sl > np.tan(np.radians(0.5 * slope))))
    stats['sgf_tin_uncertain_cells'] = int(uncertain.sum())
    if not uncertain.any():
        return 0
    uncertain = ndimage.binary_dilation(uncertain, iterations=1)
    near = ndimage.binary_dilation(uncertain, iterations=3)
    sel = uncertain.ravel()[cc]
    cand, cc = cand[sel], cc[sel]
    gsel = near.ravel()[gc]
    gp = gidx[gsel]
    del gidx, gc
    stats['sgf_tin_candidates'] = int(len(cand))
    if len(gp) < 3 or not len(cand):
        return 0
    # thin the TIN vertices to the median point of each third-of-a-cell
    sub = cell / 3.0
    wk = int((xyz[:, 0].max() - x0) / sub) + 3
    key = ((xyz[gp, 1] - y0) / sub).astype(np.int64) * wk + ((xyz[gp, 0] - x0) / sub).astype(np.int64)
    o = np.lexsort((xyz[gp, 2], key))
    ks = key[o]
    st = np.flatnonzero(np.concatenate(([True], ks[1:] != ks[:-1])))
    en = np.concatenate((st[1:], [len(o)]))
    tp = gp[o[(st + en) // 2]]
    if len(tp) < 3 or len(tp) > _TIN_MAX_POINTS:
        stats['sgf_tin_skipped'] = int(len(tp))
        return 0
    # robust roughness (MAD of ground-minus-surface) per 3x3 block of cells
    rg = r0[tp].astype(np.float64)
    bx = np.clip(((xyz[tp, 0] - x0) * inv / 3.0).astype(np.int64), 0, (w + 2) // 3)
    by = np.clip(((xyz[tp, 1] - y0) * inv / 3.0).astype(np.int64), 0, (h + 2) // 3)
    wb, hb = (w + 2) // 3 + 1, (h + 2) // 3 + 1
    bk = by * wb + bx
    ob = np.lexsort((rg, bk))
    bks = bk[ob]
    s0 = np.flatnonzero(np.concatenate(([True], bks[1:] != bks[:-1])))
    e0 = np.concatenate((s0[1:], [len(ob)]))
    sig = np.full(hb * wb, da / 2.0)
    # The first lexsort already orders residuals within each block.
    mid = (s0 + e0 - 1) // 2
    median = (rg[ob[mid]] + rg[ob[(s0 + e0) // 2]]) * 0.5
    deviations = np.abs(rg[ob] - np.repeat(median, e0 - s0))
    ranks = np.lexsort((deviations, bks))
    mad = (deviations[ranks[mid]] + deviations[ranks[(s0 + e0) // 2]]) * 0.5
    enough = e0 - s0 >= 5
    sig[bks[s0[enough]]] = 1.4826 * mad[enough]
    del deviations, ranks, median, mad
    tol_b = np.clip(2.5 * sig, da / 2.0, 1.5 * da)
    t1 = time.perf_counter()
    stats['sgf_tin_prep_s'] = round(t1 - t0, 2)
    tri = Delaunay(xyz[tp, :2])
    stats['sgf_tin_delaunay_s'] = round(time.perf_counter() - t1, 2)
    check_cancel()
    emax = 4.0 * cell
    tan_lim = float(np.tan(np.radians(min(slope + 5.0, 85.0))))
    simp = np.ascontiguousarray(tri.simplices, dtype=np.int64)
    px_, py_, pz_ = (np.ascontiguousarray(xyz[tp, j]) for j in range(3))
    goff, glst = _k_tri_grid(px_, py_, pz_, simp, x0, y0, inv, h, w, emax, tan_lim)
    q = np.ascontiguousarray(xyz[cand])
    acc = np.zeros(len(cand), dtype=bool)
    _k_tin_accept(q, goff, glst, simp, px_, py_, pz_, x0, y0, inv, h, w, tol_b, wb, hb,
                  bool(upward), acc)
    # Enforce the same triangle constraints as progressive ground before
    # committing local roughness matches. Keep the SGF first pass independent.
    if params is not None and acc.any():
        from .core import _eval_ground_candidates
        hits = np.flatnonzero(acc)
        kept = _eval_ground_candidates(xyz, cand[hits], tri, tp, params, one_best=False)
        acc[hits] = np.isin(cand[hits], kept)
        stats['sgf_tin_limit_rejected'] = int(len(hits) - len(kept))
    added = int(acc.sum())
    if added:
        ground[cand[acc]] = True
    stats['sgf_tin_vertices'] = int(len(tp))
    stats['sgf_tin_added'] = added
    stats['sgf_tin_seconds'] = round(time.perf_counter() - t0, 2)
    return added


def _line_starts(h, w, dx, dy):
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs - dx, ys - dy
    m = (px < 0) | (px >= w) | (py < 0) | (py >= h)
    return xs[m].astype(np.int64), ys[m].astype(np.int64)


_STARTS = {}


def _starts(h, w, dx, dy):
    key = (h, w, dx, dy)
    if key not in _STARTS:
        if len(_STARTS) > 64:
            _STARTS.clear()
        _STARTS[key] = _line_starts(h, w, dx, dy)
    return _STARTS[key]


def _fill_empty(g, valid):
    if valid.all():
        return g
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return g[idx[0], idx[1]]


def _saliency(g, seg_thr, sub_thr, max_len=1 << 30):
    h, w = g.shape
    gamma = np.ones((h, w), dtype=np.float32)
    for dx, dy in _DIRS:
        sx, sy = _starts(h, w, dx, dy)
        _k_saliency(g, gamma, sx, sy, dx, dy, float(seg_thr), float(sub_thr), np.float32(1.0 / len(_DIRS)), int(max_len))
    return np.clip(gamma, 0.0, 1.0)


def _aggregate(dcost, wreg, kbase, d, cell, kmax):
    h, w, nl = dcost.shape
    total = np.zeros_like(dcost)
    wreg = np.ascontiguousarray(wreg, dtype=np.float32)
    kbase = np.ascontiguousarray(kbase, dtype=np.int32)
    for dx, dy in _DIRS:
        step_len = cell * (np.sqrt(2.0) if (dx and dy) else 1.0)
        pen = np.array([np.arctan(o * d / step_len) for o in range(kmax + 1)], dtype=np.float32)
        sx, sy = _starts(h, w, dx, dy)
        _k_sweep(dcost, wreg, kbase, total, sx, sy, dx, dy, pen, kmax)
    return total


def _solve_block(g, valid, da, d1, cell, kmax_for, max_len):
    h, w = g.shape
    g = np.ascontiguousarray(g, dtype=np.float64)
    z0 = float(g.min())
    span = float(g.max()) - z0
    d1_in = d1
    sal = _saliency(g, da, 3.0 * da, max_len)
    wreg = np.maximum(1.0 - sal, 0.04).astype(np.float32)
    # Confidence-aware seeds: cells whose saliency says "object-like" (roof, canopy
    # with no ground return) must not attract the surface, but must not leave it
    # unanchored either (zero data cost => label ties => dips/bumps). They get an
    # interpolated ground estimate from the confident cells and a small constant weight.
    conf = valid & (sal >= _CONF_SAL)
    if conf.sum() >= 16 and not conf.all():
        sig = 6.0
        num = ndimage.gaussian_filter(np.where(conf, g, 0.0), sig, mode='nearest', truncate=3.0)
        den = ndimage.gaussian_filter(conf.astype(np.float64), sig, mode='nearest', truncate=3.0)
        near = _fill_empty(np.where(conf, g, 0.0), conf)
        gi = np.where(den > 1e-3, num / np.maximum(den, 1e-12), near)
        g = np.where(conf, g, gi)
        wdat = np.where(conf, sal, _ANCHOR_W).astype(np.float32)
        z0 = float(g.min())
        span = float(g.max()) - z0
    else:
        wdat = np.where(valid, np.maximum(sal, _ANCHOR_W), 0.0).astype(np.float32)
    d1 = max(float(d1_in), span / (_MAX_LABELS - 1)) if span > 0 else float(d1_in)
    n1 = int(np.floor(span / d1)) + 1
    big_w = (_BIG * np.maximum(wdat, 0.05))[:, :, None]
    g32 = g.astype(np.float32)

    lab1 = z0 + np.arange(n1, dtype=np.float32) * d1
    diff = g32[:, :, None] - lab1[None, None, :]
    dc = (1.0 - np.exp(-(diff ** 2) / (2.0 * d1 * d1))) * wdat[:, :, None]
    dc = np.ascontiguousarray(np.where(diff < -1e-4, big_w, dc), dtype=np.float32)
    del diff
    tot = _aggregate(dc, wreg, np.zeros((h, w), np.int32), d1, cell, kmax_for(d1))
    k1 = tot.argmin(axis=2).astype(np.int32)
    del dc, tot
    c1 = z0 + k1 * d1

    d2 = da / 2.0
    m = int(np.ceil(d1 / d2))
    if m > 24:
        m = 24
        d2 = d1 / m
    nl2 = 2 * m + 1
    kb = (np.rint((c1 - z0) / d2).astype(np.int32) - m).astype(np.int32)
    lab = z0 + (kb[:, :, None] + np.arange(nl2)[None, None, :]).astype(np.float32) * d2
    diff = g32[:, :, None] - lab
    dc = (1.0 - np.exp(-(diff ** 2) / (2.0 * da * da))) * wdat[:, :, None]
    dc = np.ascontiguousarray(np.where(diff < -1e-4, big_w, dc), dtype=np.float32)
    del diff, lab
    tot = _aggregate(dc, wreg, kb, d2, cell, kmax_for(d2))
    surf = z0 + (kb + tot.argmin(axis=2)) * d2
    return surf.astype(np.float64), dict(coarse_unit=d1, fine_unit=d2, labels=(n1, nl2),
                                         mean_saliency=float(sal.mean()))


def _ramp(n, halo, lo_free, hi_free):
    wgt = np.ones(n, dtype=np.float64)
    ramp = (np.arange(halo, dtype=np.float64) + 0.5) / halo
    if not lo_free:
        wgt[:halo] = np.minimum(wgt[:halo], ramp)
    if not hi_free:
        wgt[-halo:] = np.minimum(wgt[-halo:], ramp[::-1])
    return wgt


def _solve_raster(g, valid, da, d1, cell, kmax_for, max_len, check_cancel, progress):
    h, w = g.shape
    if h * w <= _MAX_BLOCK_CELLS:
        surf, info = _solve_block(g, valid, da, d1, cell, kmax_for, max_len)
        info['blocks'] = 1
        return surf, info
    side = int(np.sqrt(_MAX_BLOCK_CELLS)) - 2 * _HALO
    ny, nx = -(-h // side), -(-w // side)
    acc = np.zeros((h, w))
    wacc = np.zeros((h, w))
    info = dict(blocks=ny * nx)
    done = 0
    for by in range(ny):
        for bx in range(nx):
            check_cancel()
            progress(8 + 50 * done / (ny * nx), f'SGF: block {done + 1}/{ny * nx}')
            done += 1
            y0, y1 = max(by * side - _HALO, 0), min((by + 1) * side + _HALO, h)
            x0, x1 = max(bx * side - _HALO, 0), min((bx + 1) * side + _HALO, w)
            vb = valid[y0:y1, x0:x1]
            if not vb.any():
                continue
            sb, ib = _solve_block(g[y0:y1, x0:x1], vb, da, d1, cell, kmax_for, max_len)
            wm = (_ramp(y1 - y0, _HALO, y0 == 0, y1 == h)[:, None]
                  * _ramp(x1 - x0, _HALO, x0 == 0, x1 == w)[None, :])
            acc[y0:y1, x0:x1] += sb * wm
            wacc[y0:y1, x0:x1] += wm
            info.update({k: v for k, v in ib.items() if k != 'mean_saliency'})
    return np.where(wacc > 0, acc / np.maximum(wacc, 1e-12), g), info


def _bilateral(surf, sigma, iters=2):
    s = surf.astype(np.float64)
    hh, ww = s.shape
    for _ in range(iters):
        p = np.pad(s, 1, mode='edge')
        num = np.zeros_like(s)
        den = np.zeros_like(s)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nbv = p[1 + dy:1 + dy + hh, 1 + dx:1 + dx + ww]
                wgt = np.ones_like(s) if (dx == 0 and dy == 0) else np.exp(-((nbv - s) ** 2) / (2.0 * sigma ** 2))
                num += wgt * nbv
                den += wgt
        s = num / den
    return s


def _box(a, size):
    return ndimage.uniform_filter(a, size=size, mode='constant') * (size * size)


def _robust_seed_raster(m1, m2, cnt, tmin, da, cell, slope_deg):
    """Lowest value per cell; an isolated low seed is replaced by the second-lowest
    point only when that agrees with the neighbourhood, otherwise the cell is
    ignored. Cells with a similar low neighbour (channels, ditches) are kept."""
    have = cnt > 0
    g = np.where(have, m1, np.nan)
    trusted = np.isfinite(tmin)
    g = np.where(trusted, tmin, g)
    valid = np.isfinite(g)
    h, w = g.shape
    p = np.pad(g, 1, mode='edge')
    nbs = np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx or dy)])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(nbs, axis=0)
        similar = (np.abs(nbs - g[None]) < 2.0 * da).sum(axis=0)
        allow = 3.0 * da + cell * np.tan(np.radians(slope_deg))
        low = valid & ~trusted & np.isfinite(med) & (g < med - allow) & (similar < 2)
        fix = low & (cnt >= 3) & np.isfinite(m2) & (np.abs(m2 - med) <= allow)
    g = np.where(fix, m2, g)
    valid &= ~(low & ~fix)
    g = np.where(valid, g, 0.0)
    return _fill_empty(g, valid), valid, int(fix.sum()), int((low & ~fix).sum())


def engine_available():
    return HAVE_NUMBA


def sgf_ground_v2(xyz, trusted, params, cell, check_cancel=lambda: None,
                  progress=lambda p, t: None, return_surface=False, trusted_only=False):
    """xyz float64 (n,3) C-contiguous; params = effective SGF parameters."""
    threads.limit_numba()
    n = len(xyz)
    da = float(params.sgf_accuracy_m)
    slope = float(params.sgf_max_slope_deg)
    lo = xyz[:, :2].min(axis=0)
    hi = xyz[:, :2].max(axis=0)
    while True:
        w = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
        h = int(np.ceil((hi[1] - lo[1]) / cell)) + 1
        if w * h <= _MAX_GLOBAL_CELLS:
            break
        cell *= 1.5
    progress(3, 'SGF: gridding points')
    check_cancel()
    x0, y0 = float(lo[0]), float(lo[1])
    m1 = np.full(h * w, np.inf)
    m2 = np.full(h * w, np.inf)
    cnt = np.zeros(h * w, dtype=np.int32)
    tmin = np.full(h * w, np.inf)
    _k_bin(xyz, trusted, x0, y0, 1.0 / cell, w, h, m1, m2, cnt, tmin)
    m1, m2, cnt, tmin = (a.reshape(h, w) for a in (m1, m2, cnt, tmin))
    if trusted_only:  # seeds only from existing Ground points
        m1, m2 = tmin.copy(), np.full((h, w), np.inf)
        cnt = np.isfinite(tmin).astype(np.int32)
    g, valid, n_spike, n_low = _robust_seed_raster(m1, m2, cnt, tmin, da, cell, slope)
    stats = dict(sgf_engine='v2', sgf_cell_m=cell, sgf_grid=(h, w), sgf_filled=float(valid.mean()),
                 sgf_spike_cells=n_spike, sgf_low_cells=n_low)
    if valid.sum() < 3:
        return np.zeros(n, dtype=bool), stats
    slope_t = cell * np.tan(np.radians(slope))

    def kmax_for(unit):
        return int(max(1, min(12, round(slope_t / unit))))

    progress(8, 'SGF: semi-global optimisation')
    max_len = max(3, int(round(float(params.sgf_island_size_m) / cell)))
    surf, info = _solve_raster(g, valid, da, float(params.sgf_coarse_unit_m), cell, kmax_for,
                               max_len, check_cancel, progress)
    stats.update(info)
    progress(60, 'SGF: surface smoothing')
    surf = _bilateral(surf, da)

    island = np.zeros((h, w), dtype=bool)
    if float(params.sgf_island_height_m) > 0:
        win = int(np.clip(round(float(params.sgf_island_size_m) / cell), 3, 101)) | 1
        opened = ndimage.maximum_filter(ndimage.minimum_filter(surf, size=win, mode='nearest'),
                                        size=win, mode='nearest')
        flagged = surf - opened > float(params.sgf_island_height_m)
        lab, nlab = ndimage.label(flagged)
        if nlab:
            # Only islands fully inside the extent count (a plateau running into the data
            # border cannot be shown to be surrounded by lower ground) AND whose rim is
            # steeper than any terrain (walls). A hill rises gently and stays ground.
            edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            gy0, gx0 = np.gradient(surf, cell)
            gmag = np.hypot(gx0, gy0)
            rim = flagged & ~ndimage.binary_erosion(flagged, border_value=1)
            ids = np.arange(1, nlab + 1)
            rim_med = np.asarray(ndimage.median(gmag, labels=np.where(rim, lab, 0), index=ids))
            steep = max(np.tan(np.radians(min(slope + 10.0, 80.0))), 0.8)
            keep = (rim_med >= steep) & ~np.isin(ids, edge)
            flagged = np.isin(lab, ids[keep])
            stats['island_components'] = int(nlab)
            stats['island_kept_components'] = int(keep.sum())
        island = ndimage.binary_dilation(flagged, iterations=1)
        stats['island_cells'] = int(island.sum())

    gy, gx = np.gradient(surf, cell)
    slope_r = np.hypot(gx, gy)
    tol = da / 2.0 + 0.5 * cell * slope_r
    progress(70, 'SGF: classifying points')
    check_cancel()
    ground = np.zeros(n, dtype=bool)
    inv = 1.0 / cell
    low_lim = 0.0 if bool(getattr(params, 'add_only_upward', False)) else da / 2.0
    _k_first_pass(xyz, x0, y0, inv, surf, tol, low_lim, h, w, ground)
    if island.any():
        ix = np.clip(np.rint((xyz[:, 0] - x0) * inv - 0.5).astype(np.int64), 0, w - 1)
        iy = np.clip(np.rint((xyz[:, 1] - y0) * inv - 0.5).astype(np.int64), 0, h - 1)
        ground &= ~island[iy, ix]
        del ix, iy
    stats['sgf_first_pass'] = int(ground.sum())

    progress(80, 'SGF: densifying ground')
    check_cancel()
    # Bound the residual from the locally corrected surface during recovery,
    # before those points become anchors for subsequent passes.
    it_dist = float(params.iteration_distance_m)
    recovered = 0
    hi_cap = 2.0 * da + 0.5 * cell * float(np.tan(np.radians(slope)))
    for _ in range(2):
        cr = np.zeros(h * w)
        s1 = np.zeros(h * w)
        s2 = np.zeros(h * w)
        _k_cell_stats(xyz, ground, x0, y0, inv, surf, h, w, cr, s1, s2)
        cc, c1, c2 = (_box(a.reshape(h, w), 5) for a in (cr, s1, s2))
        resid = np.where(cc >= 3, c1 / np.maximum(cc, 1e-9), 0.0)
        sigma = np.sqrt(np.maximum(np.where(cc >= 3, c2 / np.maximum(cc, 1e-9) - resid ** 2, 0.0), 0.0))
        tol2 = np.clip(2.5 * sigma, da / 2.0, 1.5 * da) + 0.5 * cell * slope_r
        np.minimum(tol2, it_dist, out=tol2)
        before = int(ground.sum())
        from . import native_kernels
        args = (xyz, x0, y0, inv, surf, resid, tol2, da / 2.0, cc, island, h, w,
                ground, hi_cap, 0.0 if low_lim == 0.0 else da)
        stats['native_recovery'] = native_kernels.sgf_recover(*args)
        if not stats['native_recovery']:
            _k_densify(*args)
        added = int(ground.sum()) - before
        recovered += added
        if added < max(50, 0.0005 * n):
            break
    # The gap fill recovers what TIN refinement adds, far faster, so skip it then.
    if (float(getattr(params, 'gap_fill_m', 0.0)) <= 0
            and os.environ.get('NAKSHA_PLUGIN_SGF_TIN', '1') != '0'):
        _tin_refine(xyz, ground, surf, slope_r, island, x0, y0, cell, da, slope,
                    bool(getattr(params, 'add_only_upward', False)), stats, check_cancel, params=params)
    # iteration distance / angle (and reduce-angle-on-short-edges) limits
    it_ang = float(getattr(params, 'iteration_angle_deg', 0.0))
    if it_dist > 0 and it_ang > 0:
        ix = np.clip(((xyz[ground, 0] - x0) * inv).astype(np.int64), 0, w - 1)
        iy = np.clip(((xyz[ground, 1] - y0) * inv).astype(np.int64), 0, h - 1)
        occ = np.zeros((h, w), dtype=bool)
        occ[iy, ix] = True
        del ix, iy
        dcell = ndimage.distance_transform_edt(~occ) * cell
        add = np.zeros(n, dtype=bool)
        _k_iter_pass(xyz, ground, surf, dcell, x0, y0, inv, h, w, it_dist,
                     float(np.tan(np.radians(min(it_ang, 89.0)))),
                     bool(getattr(params, 'reduce_angle_edge', False)),
                     float(getattr(params, 'edge_length_m', 5.0)), da / 2.0,
                     bool(island.any()), island, add)
        stats['sgf_iteration_added'] = int(add.sum())
        ground |= add
    ground |= trusted
    stats['sgf_recovered'] = recovered
    progress(95, 'SGF: finished')
    if return_surface:
        stats['_surface'] = (surf, x0, y0, cell)
    return ground, stats
