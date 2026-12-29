"""Automatic post-classification refinement of building points.

Runs after the unchanged building pass, with no user parameters:

 1. Sparse occupancy grid: building points -> occupied XY cells (cell size from
    the measured point spacing), 8-connected groups, morphological closing of
    1-cell gaps and small holes, opening to expose exterior protrusions, boundary
    cells with sub-cell boundary samples (outermost point along the outward
    normal).
 2. Robust line fitting: local-window RANSAC on the ordered boundary samples,
    then total-least-squares refinement, inlier runs become structural segments.
 3. Dominant-orientation regularisation: length-weighted 4-theta circular mean;
    segments are snapped to the dominant axes / to each other only when they are
    within a small angle (parallelism, perpendicularity, collinearity). Segments
    that are not supported stay as fitted (non-orthogonal, curved, rotated
    shapes survive). Corners are line intersections.
 4. 3-D boundary validation of the ORIGINAL points: polygon containment, signed
    boundary distance, roof-plane residual, local normal consistency and
    spatial connectivity. Points of this run that are clearly outside and not on
    a roof plane are restored to their previous class; unclassified source points
    inside the outline that lie on a roof plane of the same building are added.
    Everything uncertain is left as it was.

Only points whose class this pass assigned can be removed; coordinates and point
order are never touched. Heavy loops are multithreaded numba kernels (native
machine code, no GIL); buildings are processed in parallel.
"""
import math
import os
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

_MIN_GROUP_CELLS = 12
EPS_C = 1.0      # outline tolerance = max(EPS_C * cell, EPS_MIN)
EPS_MIN = 0.35
R_FAR = 1.0      # plane-residual multiple (x tol) required to remove a far point
FAR_OR = False   # far points go only when BOTH plane residual and normal disagree
R_NEAR = 2.0     # same, for points just outside the outline


def enabled():
    return HAVE_NUMBA and os.environ.get('NAKSHA_PLUGIN_BUILDING_REFINE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _threads():
    return threads.count()

if HAVE_NUMBA:
    @njit(cache=True)
    def _k_group_points(inv, ncell):
        off = np.zeros(ncell + 1, np.int64)
        for i in range(inv.shape[0]):
            off[inv[i] + 1] += 1
        for c in range(ncell):
            off[c + 1] += off[c]
        pos = off[:-1].copy()
        order = np.empty(inv.shape[0], np.int64)
        for i in range(inv.shape[0]):
            c = inv[i]
            order[pos[c]] = i
            pos[c] += 1
        return off, order

    @njit(cache=True)
    def _find(parent, a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    @njit(cache=True)
    def _k_components(keys, W):
        n = keys.shape[0]
        parent = np.arange(n)
        offs = np.array([1, W - 1, W, W + 1], dtype=np.int64)
        for i in range(n):
            for o in offs:
                t = keys[i] + o
                j = np.searchsorted(keys, t)
                if j < n and keys[j] == t:
                    a = _find(parent, i)
                    b = _find(parent, j)
                    if a != b:
                        parent[a] = b
        lab = np.empty(n, np.int64)
        for i in range(n):
            lab[i] = _find(parent, i)
        return lab

    @njit(parallel=True, cache=True)
    def _k_cell_normals(off, order, px, py, pz, normals, rms):
        ncell = off.shape[0] - 1
        for c in prange(ncell):
            a = off[c]
            b = off[c + 1]
            n = b - a
            if n < 4:
                continue
            mx = 0.0
            my = 0.0
            mz = 0.0
            for k in range(a, b):
                i = order[k]
                mx += px[i]
                my += py[i]
                mz += pz[i]
            mx /= n
            my /= n
            mz /= n
            cov = np.zeros((3, 3))
            for k in range(a, b):
                i = order[k]
                dx = px[i] - mx
                dy = py[i] - my
                dz = pz[i] - mz
                cov[0, 0] += dx * dx
                cov[0, 1] += dx * dy
                cov[0, 2] += dx * dz
                cov[1, 1] += dy * dy
                cov[1, 2] += dy * dz
                cov[2, 2] += dz * dz
            cov[1, 0] = cov[0, 1]
            cov[2, 0] = cov[0, 2]
            cov[2, 1] = cov[1, 2]
            w, v = np.linalg.eigh(cov / n)
            nz = v[2, 0]
            sgn = 1.0 if nz >= 0 else -1.0
            normals[c, 0] = v[0, 0] * sgn
            normals[c, 1] = v[1, 0] * sgn
            normals[c, 2] = nz * sgn
            rms[c] = math.sqrt(max(w[0], 0.0))

    @njit(parallel=True, cache=True)
    def _k_extreme(cells, nxs, nys, ccx, ccy, off, order, px, py, hasidx, outx, outy, half):
        for t in prange(cells.shape[0]):
            c = cells[t]
            bx = ccx[t] + nxs[t] * half
            by = ccy[t] + nys[t] * half
            if hasidx[t]:
                best = -1e30
                for k in range(off[c], off[c + 1]):
                    i = order[k]
                    d = (px[i] - ccx[t]) * nxs[t] + (py[i] - ccy[t]) * nys[t]
                    if d > best:
                        best = d
                        bx = px[i]
                        by = py[i]
            outx[t] = bx
            outy[t] = by

    @njit(cache=True)
    def _k_trace(grid):
        """Moore-neighbour trace of the outer boundary; returns (y, x) per step."""
        h, w = grid.shape
        sy = -1
        sx = -1
        for y in range(h):
            for x in range(w):
                if grid[y, x]:
                    sy = y
                    sx = x
                    break
            if sy >= 0:
                break
        out = np.empty((8 * h * w + 8, 2), np.int64)
        if sy < 0:
            return out[:0]
        dxs = np.array([1, 1, 0, -1, -1, -1, 0, 1])
        dys = np.array([0, 1, 1, 1, 0, -1, -1, -1])
        cy = sy
        cx = sx
        bdir = 4  # backtrack: the cell to the west of the start is empty
        n = 0
        first_dir = -1
        limit = out.shape[0] - 2
        while n < limit:
            out[n, 0] = cy
            out[n, 1] = cx
            n += 1
            found = False
            for k in range(1, 9):
                d = (bdir + k) % 8
                ny = cy + dys[d]
                nx = cx + dxs[d]
                if ny >= 0 and ny < h and nx >= 0 and nx < w and grid[ny, nx]:
                    prev = (d + 4) % 8
                    # new backtrack direction: the neighbour visited just before
                    bdir = (prev + 1) % 8
                    # step back around until an empty cell (Moore tracing)
                    for q in range(8):
                        bd = (prev + q) % 8
                        by_ = ny + dys[bd]
                        bx_ = nx + dxs[bd]
                        if by_ < 0 or by_ >= h or bx_ < 0 or bx_ >= w or not grid[by_, bx_]:
                            bdir = bd
                            break
                    cy = ny
                    cx = nx
                    found = True
                    if first_dir < 0:
                        first_dir = d
                    break
            if not found:
                break
            if cy == sy and cx == sx and n > 2:
                break
        return out[:n]

    @njit(cache=True)
    def _fit_tls(px, py, mask, res):
        n = 0
        mx = 0.0
        my = 0.0
        for i in range(px.shape[0]):
            if mask[i]:
                mx += px[i]
                my += py[i]
                n += 1
        if n < 2:
            return False
        mx /= n
        my /= n
        sxx = 0.0
        sxy = 0.0
        syy = 0.0
        for i in range(px.shape[0]):
            if mask[i]:
                dx = px[i] - mx
                dy = py[i] - my
                sxx += dx * dx
                sxy += dx * dy
                syy += dy * dy
        th = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
        res[0] = mx
        res[1] = my
        res[2] = math.cos(th)
        res[3] = math.sin(th)
        return True

    @njit(cache=True)
    def _k_extract_lines(px, py, tau, min_samples, min_len, max_lines, seed, win):
        """Sequential local-window RANSAC + TLS on ordered closed-loop samples.

        Returns (nseg, seg[nseg, 11]): cx, cy, dx, dy, start, end, length, rms,
        x0, y0, x1, y1 (segment end points = extreme inlier projections).
        """
        m = px.shape[0]
        seg = np.zeros((max_lines * 4, 12))
        nseg = 0
        free = np.ones(m, np.bool_)
        state = np.uint64(seed) | np.uint64(1)
        line = np.zeros(4)
        best = np.zeros(4)
        inl = np.zeros(m, np.bool_)
        bestmask = np.zeros(m, np.bool_)
        nfree = m
        tries = 0
        while nfree >= min_samples and tries < max_lines * 3 and nseg < max_lines * 4 - 8:
            tries += 1
            # compact index of free samples
            idx = np.empty(nfree, np.int64)
            q = 0
            for i in range(m):
                if free[i]:
                    idx[q] = i
                    q += 1
            best_cnt = 0
            iters = min(400, 20 * nfree)
            for it in range(iters):
                state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                a = int((state >> np.uint64(33)) % np.uint64(nfree))
                state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                b = a + 2 + int((state >> np.uint64(33)) % np.uint64(win))
                b = b % nfree
                if a == b:
                    continue
                ia = idx[a]
                ib = idx[b]
                dx = px[ib] - px[ia]
                dy = py[ib] - py[ia]
                L = math.sqrt(dx * dx + dy * dy)
                if L < 3.0 * tau:
                    continue
                nx = -dy / L
                ny = dx / L
                cnt = 0
                for k in range(nfree):
                    j = idx[k]
                    if abs((px[j] - px[ia]) * nx + (py[j] - py[ia]) * ny) <= tau:
                        cnt += 1
                if cnt > best_cnt:
                    best_cnt = cnt
                    best[0] = px[ia]
                    best[1] = py[ia]
                    best[2] = dx / L
                    best[3] = dy / L
            if best_cnt < min_samples:
                break
            # TLS refinement (two passes) on the free samples near the line
            for i in range(4):
                line[i] = best[i]
            ok = True
            for rep in range(3):
                for k in range(nfree):
                    j = idx[k]
                    inl[j] = abs(-(px[j] - line[0]) * line[3] + (py[j] - line[1]) * line[2]) <= tau
                for i in range(m):
                    if not free[i]:
                        inl[i] = False
                res = np.zeros(4)
                if not _fit_tls(px, py, inl, res):
                    ok = False
                    break
                for i in range(4):
                    line[i] = res[i]
            if not ok:
                break
            for i in range(m):
                inl[i] = free[i] and abs(-(px[i] - line[0]) * line[3] + (py[i] - line[1]) * line[2]) <= tau
            # split the inliers into runs along the loop (gap <= 2 samples tolerated)
            # rotate so the scan starts right after a non-inlier
            s0 = 0
            anyfree = False
            for i in range(m):
                if not inl[i]:
                    s0 = i
                    anyfree = True
                    break
            made = 0
            run_start = -1
            last_in = -1
            gap = 0
            runs = np.zeros((m + 1, 2), np.int64)
            nr = 0
            for t in range(1, m + 1):
                i = (s0 + t) % m
                if inl[i]:
                    if run_start < 0:
                        run_start = t
                    last_in = t
                    gap = 0
                else:
                    if run_start >= 0:
                        gap += 1
                        if gap > 2:
                            runs[nr, 0] = run_start
                            runs[nr, 1] = last_in
                            nr += 1
                            run_start = -1
                            gap = 0
            if run_start >= 0:
                runs[nr, 0] = run_start
                runs[nr, 1] = last_in
                nr += 1
            for r in range(nr):
                a0 = runs[r, 0]
                a1 = runs[r, 1]
                cnt = 0
                tmin = 1e30
                tmax = -1e30
                for t in range(a0, a1 + 1):
                    i = (s0 + t) % m
                    if inl[i]:
                        cnt += 1
                        tt = (px[i] - line[0]) * line[2] + (py[i] - line[1]) * line[3]
                        if tt < tmin:
                            tmin = tt
                        if tt > tmax:
                            tmax = tt
                length = tmax - tmin
                if cnt >= min_samples and length >= min_len and nseg < max_lines * 4 - 1:
                    # per-run TLS for this run only
                    runmask = np.zeros(m, np.bool_)
                    for t in range(a0, a1 + 1):
                        i = (s0 + t) % m
                        if inl[i]:
                            runmask[i] = True
                    res2 = np.zeros(4)
                    if not _fit_tls(px, py, runmask, res2):
                        continue
                    ssq = 0.0
                    tmin = 1e30
                    tmax = -1e30
                    for i in range(m):
                        if runmask[i]:
                            d = -(px[i] - res2[0]) * res2[3] + (py[i] - res2[1]) * res2[2]
                            ssq += d * d
                            tt = (px[i] - res2[0]) * res2[2] + (py[i] - res2[1]) * res2[3]
                            if tt < tmin:
                                tmin = tt
                            if tt > tmax:
                                tmax = tt
                    seg[nseg, 0] = res2[0]
                    seg[nseg, 1] = res2[1]
                    seg[nseg, 2] = res2[2]
                    seg[nseg, 3] = res2[3]
                    seg[nseg, 4] = (s0 + a0) % m
                    seg[nseg, 5] = (s0 + a1) % m
                    seg[nseg, 6] = tmax - tmin
                    seg[nseg, 7] = math.sqrt(ssq / cnt)
                    seg[nseg, 8] = res2[0] + res2[2] * tmin
                    seg[nseg, 9] = res2[1] + res2[3] * tmin
                    seg[nseg, 10] = res2[0] + res2[2] * tmax
                    seg[nseg, 11] = res2[1] + res2[3] * tmax
                    nseg += 1
                    made += 1
                    for t in range(a0, a1 + 1):
                        i = (s0 + t) % m
                        if inl[i]:
                            free[i] = False
            if made == 0:
                # drop the unusable inliers so the search can continue
                for i in range(m):
                    if inl[i]:
                        free[i] = False
            nfree = 0
            for i in range(m):
                if free[i]:
                    nfree += 1
        return nseg, seg[:nseg]

    @njit(cache=True, inline='always')
    def _poly_sd(x, y, vx, vy, v0, v1):
        inside = False
        dmin = 1e30
        j = v1 - 1
        for i in range(v0, v1):
            xi = vx[i]
            yi = vy[i]
            xj = vx[j]
            yj = vy[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            ex = xi - xj
            ey = yi - yj
            l2 = ex * ex + ey * ey
            if l2 > 1e-12:
                t = ((x - xj) * ex + (y - yj) * ey) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            else:
                t = 0.0
            dx = x - (xj + t * ex)
            dy = y - (yj + t * ey)
            d = dx * dx + dy * dy
            if d < dmin:
                dmin = d
            j = i
        dmin = math.sqrt(dmin)
        return -dmin if inside else dmin

    @njit(cache=True, inline='always')
    def _plane_res(x, y, z, g, pmean, pnorm, poff):
        best = 1e30
        bi = -1
        for k in range(poff[g], poff[g + 1]):
            r = abs((x - pmean[k, 0]) * pnorm[k, 0] + (y - pmean[k, 1]) * pnorm[k, 1]
                    + (z - pmean[k, 2]) * pnorm[k, 2])
            if r < best:
                best = r
                bi = k
        return best, bi

    @njit(parallel=True, cache=True)
    def _k_validate(px, py, pz, grp, pcell, cnorm, crms, vx, vy, voff, pmean, pnorm, poff,
                    tol, eps, cosn, rfar, rnear, far_or, remove):
        for i in prange(px.shape[0]):
            g = grp[i]
            if g < 0 or voff[g + 1] - voff[g] < 3:
                continue
            sd = _poly_sd(px[i], py[i], vx, vy, voff[g], voff[g + 1])
            if sd <= eps:
                continue                      # inside / on the outline: keep
            r, bi = _plane_res(px[i], py[i], pz[i], g, pmean, pnorm, poff)
            normal_ok = False
            c = pcell[i]
            if bi >= 0 and (cnorm[c, 0] != 0.0 or cnorm[c, 1] != 0.0 or cnorm[c, 2] != 0.0):
                dot = abs(cnorm[c, 0] * pnorm[bi, 0] + cnorm[c, 1] * pnorm[bi, 1] + cnorm[c, 2] * pnorm[bi, 2])
                normal_ok = dot >= cosn and crms[c] <= 3.0 * tol
            if sd > 2.0 * eps:
                if (r > rfar * tol or not normal_ok) if far_or else (r > rfar * tol and not normal_ok):
                    remove[i] = True
            else:
                if r > rnear * tol and not normal_ok:
                    remove[i] = True

    @njit(parallel=True, cache=True)
    def _k_candidates(px, py, pz, dkeys, dgrp, x0, y0, inv, W, vx, vy, voff, pmean, pnorm,
                      poff, tol, eps, add):
        n = dkeys.shape[0]
        for i in prange(px.shape[0]):
            cx = int(math.floor((px[i] - x0) * inv))
            cy = int(math.floor((py[i] - y0) * inv))
            if cx < 0 or cy < 0:
                continue
            key = cy * W + cx
            j = np.searchsorted(dkeys, key)
            if j >= n or dkeys[j] != key:
                continue
            g = dgrp[j]
            if voff[g + 1] - voff[g] < 3:
                continue
            sd = _poly_sd(px[i], py[i], vx, vy, voff[g], voff[g + 1])
            if sd > 0.25 * eps:
                continue
            r, bi = _plane_res(px[i], py[i], pz[i], g, pmean, pnorm, poff)
            if bi >= 0 and r <= tol:
                add[i] = True


_S3 = np.ones((3, 3), dtype=bool)


def _estimate_cell(bx, by):
    """Cell size from the measured point spacing (2.5 x spacing, 0.25 .. 1.0 m)."""
    x0 = float(bx.min())
    y0 = float(by.min())
    c0 = 0.5
    ix = ((bx - x0) / c0).astype(np.int64)
    iy = ((by - y0) / c0).astype(np.int64)
    key = iy * (int(ix.max()) + 3) + ix
    n_occ = len(np.unique(key[:: max(1, len(key) // 400_000)]))
    n_s = len(key[:: max(1, len(key) // 400_000)])
    ppc = max(n_s / max(n_occ, 1), 1.0)
    spacing = c0 / math.sqrt(ppc)
    return float(np.clip(2.5 * spacing, 0.25, 1.0)), spacing


def _regularise(seg, tau, cell):
    """Dominant-orientation regularisation of fitted segments. Returns (lines, info).

    lines: list of (cx, cy, dx, dy) in contour order with the original end points.
    """
    n = len(seg)
    info = dict(snapped=0, parallel=0, perpendicular=0, collinear=0, rectilinear=False)
    cx, cy = seg[:, 0].copy(), seg[:, 1].copy()
    th = np.arctan2(seg[:, 3], seg[:, 2]) % math.pi
    L = seg[:, 6]
    if n == 0:
        return cx, cy, th, info
    z = np.sum(L * np.exp(4j * th))
    strength = abs(z) / max(L.sum(), 1e-9)
    th_new = th.copy()
    # segment centre = middle of its end points (rotation pivot)
    mx = 0.5 * (seg[:, 8] + seg[:, 10])
    my = 0.5 * (seg[:, 9] + seg[:, 11])
    tol_snap = math.radians(8.0)
    if strength >= 0.55 and L.sum() > 6.0:
        td = (np.angle(z) / 4.0) % (math.pi / 2)
        info['rectilinear'] = True
        for i in range(n):
            # nearest of the two axes td, td + 90 deg (angles are mod 180)
            cand = np.array([td, td + math.pi / 2, td + math.pi]) % math.pi
            d = np.abs(((th[i] - cand) + math.pi / 2) % math.pi - math.pi / 2)
            k = int(np.argmin(d))
            if d[k] <= tol_snap:
                th_new[i] = cand[k]
                info['snapped'] += 1
    # parallel clusters among segments that were not snapped to an axis
    free = [i for i in range(n) if abs(th_new[i] - th[i]) < 1e-12]
    order = sorted(free, key=lambda i: th_new[i])
    tol_par = math.radians(3.0)
    clusters = []
    for i in order:
        if clusters and abs(th_new[i] - th_new[clusters[-1][-1]]) <= tol_par:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    if len(clusters) > 1 and abs(th_new[clusters[0][0]] - th_new[clusters[-1][-1]] + math.pi) <= tol_par:
        clusters[0] = clusters[-1] + clusters[0]
        clusters.pop()
    cl_ang = []
    for cl in clusters:
        w = L[cl]
        v = np.sum(w * np.exp(2j * th_new[cl]))
        a = (np.angle(v) / 2.0) % math.pi
        if len(cl) >= 2:
            for i in cl:
                th_new[i] = a
            info['parallel'] += len(cl)
        cl_ang.append((a, float(w.sum()), cl))
    # perpendicular constraint between the (non-snapped) clusters
    cl_ang.sort(key=lambda t: -t[1])
    done = set()
    for ia in range(len(cl_ang)):
        for ib in range(ia + 1, len(cl_ang)):
            if ib in done:
                continue
            d = abs(((cl_ang[ib][0] - cl_ang[ia][0]) % math.pi) - math.pi / 2)
            if 1e-9 < d <= tol_par and cl_ang[ib][1] < cl_ang[ia][1] and len(cl_ang[ib][2]) >= 1:
                target = (cl_ang[ia][0] + math.pi / 2) % math.pi
                for i in cl_ang[ib][2]:
                    th_new[i] = target
                done.add(ib)
                info['perpendicular'] += len(cl_ang[ib][2])
    # rotate each line about its segment centre; collinear lines share one offset
    lx, ly = mx.copy(), my.copy()
    dxn, dyn = np.cos(th_new), np.sin(th_new)
    off = -lx * dyn + ly * dxn          # signed distance of the line to the origin
    tol_col = max(0.6 * cell, 0.15, 2.0 * tau * 0.5)
    for i in range(n):
        grp = [j for j in range(n) if abs(th_new[j] - th_new[i]) < math.radians(0.01)
               and abs(off[j] - off[i]) <= tol_col]
        if len(grp) >= 2:
            w = L[grp]
            o = float(np.sum(w * off[grp]) / w.sum())
            for j in grp:
                if abs(off[j] - o) > 1e-9:
                    info['collinear'] += 1
                off[j] = o
    # line point nearest to the segment centre after the offset change
    lx = mx - (mx * (-dyn) + my * dxn - off) * (-dyn)
    ly = my - (mx * (-dyn) + my * dxn - off) * dxn
    return lx, ly, th_new, info


def _polygon_from_lines(seg, lx, ly, th, cell):
    """Corners = intersections of consecutive lines; bridge when unsupported."""
    n = len(seg)
    dxn, dyn = np.cos(th), np.sin(th)
    # project the original end points onto the regularised lines
    def proj(px, py, i):
        t = (px - lx[i]) * dxn[i] + (py - ly[i]) * dyn[i]
        return lx[i] + t * dxn[i], ly[i] + t * dyn[i]

    verts = []
    for i in range(n):
        j = (i + 1) % n
        e = proj(seg[i, 10], seg[i, 11], i)
        s = proj(seg[j, 8], seg[j, 9], j)
        cross = dxn[i] * dyn[j] - dyn[i] * dxn[j]
        bridged = True
        if abs(cross) >= 0.2:
            t = ((lx[j] - lx[i]) * dyn[j] - (ly[j] - ly[i]) * dxn[j]) / cross
            px_, py_ = lx[i] + t * dxn[i], ly[i] + t * dyn[i]
            reach = max(3.0, 0.6 * min(seg[i, 6], seg[j, 6]), 4.0 * cell)
            if math.hypot(px_ - e[0], py_ - e[1]) <= reach and math.hypot(px_ - s[0], py_ - s[1]) <= reach:
                verts.append((px_, py_))
                bridged = False
        if bridged:
            verts.append(e)
            if math.hypot(e[0] - s[0], e[1] - s[1]) > 1e-6:
                verts.append(s)
    return np.asarray(verts, dtype=float)


def _poly_area(v):
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


WHY = {}


def _why(k):
    WHY[k] = WHY.get(k, 0) + 1
    return None


def _group_geometry(job):
    """Outline of one building group. Returns dict or None (leave the building unchanged)."""
    (g, gx, gy, W, x0, y0, c, tau, cellidx, off, order, px, py, nsegmax) = job
    ix0, iy0 = int(gx.min()) - 5, int(gy.min()) - 5
    h = int(gy.max()) - iy0 + 6
    w = int(gx.max()) - ix0 + 6
    grid = np.zeros((h, w), dtype=bool)
    lidx = np.full((h, w), -1, dtype=np.int64)
    ly_, lx_ = gy - iy0, gx - ix0
    grid[ly_, lx_] = True
    lidx[ly_, lx_] = cellidx
    closed = ndimage.binary_closing(grid, structure=_S3, border_value=0)
    filled = ndimage.binary_fill_holes(closed)
    holes = filled & ~closed
    if holes.any():
        hl, nh = ndimage.label(holes)
        area_lim = max(4.0 / (c * c), 6)
        sizes = ndimage.sum(holes, hl, index=np.arange(1, nh + 1))
        small = np.isin(hl, 1 + np.flatnonzero(np.asarray(sizes) <= area_lim))
        closed = closed | small
    opened = ndimage.binary_opening(closed, structure=_S3)
    region = opened if opened.sum() >= 6 else closed
    lab, nl = ndimage.label(region, structure=_S3)
    if nl > 1:
        sz = ndimage.sum(region, lab, index=np.arange(1, nl + 1))
        region = lab == (1 + int(np.argmax(sz)))
    if region.sum() < 6:
        return _why(1)
    # outward normals of the boundary cells from a smoothed occupancy gradient
    sm = ndimage.uniform_filter(region.astype(np.float64), size=5, mode='constant')
    gyy, gxx = np.gradient(sm)
    path = _k_trace(np.ascontiguousarray(region))
    if len(path) < 8:
        return _why(2)
    # remove consecutive duplicates
    keep = np.ones(len(path), dtype=bool)
    keep[1:] = np.any(path[1:] != path[:-1], axis=1)
    path = path[keep]
    if len(path) > 2 and np.all(path[0] == path[-1]):
        path = path[:-1]
    py_, px_ = path[:, 0], path[:, 1]
    nx = -gxx[py_, px_]
    ny = -gyy[py_, px_]
    nn = np.hypot(nx, ny)
    bad = nn < 1e-9
    nx = np.where(bad, 0.0, nx / np.maximum(nn, 1e-12))
    ny = np.where(bad, 0.0, ny / np.maximum(nn, 1e-12))
    cells_g = lidx[py_, px_]
    has = cells_g >= 0
    ccx = x0 + (ix0 + px_ + 0.5) * c
    ccy = y0 + (iy0 + py_ + 0.5) * c
    sx = np.empty(len(path))
    sy = np.empty(len(path))
    _k_extreme(np.where(has, cells_g, 0).astype(np.int64), nx, ny, ccx, ccy, off, order, px, py,
               has, sx, sy, 0.5 * c)
    # a boundary sample per path step, dropping near-duplicates
    min_samples = 4
    min_len = max(1.5, 4.0 * c)
    nseg, seg = _k_extract_lines(sx, sy, tau, min_samples, min_len, nsegmax, 12345 + g, 14)
    if nseg < 3:
        return _why(3)
    # orient every segment along the contour, then order the segments around it
    ia = seg[:, 4].astype(np.int64)
    ib = seg[:, 5].astype(np.int64)
    ta = (sx[ia] - seg[:, 0]) * seg[:, 2] + (sy[ia] - seg[:, 1]) * seg[:, 3]
    tb = (sx[ib] - seg[:, 0]) * seg[:, 2] + (sy[ib] - seg[:, 1]) * seg[:, 3]
    flip = tb < ta
    if flip.any():
        seg[flip, 2] *= -1.0
        seg[flip, 3] *= -1.0
        a8 = seg[flip][:, [10, 11, 8, 9]]
        seg[np.ix_(np.flatnonzero(flip), [8, 9, 10, 11])] = a8
    seg = seg[np.argsort(seg[:, 4], kind='stable')]
    lx, ly, th, info = _regularise(seg, tau, c)
    verts = _polygon_from_lines(seg, lx, ly, th, c)
    if len(verts) < 3:
        return _why(4)
    area = _poly_area(verts)
    occ_area = float(region.sum()) * c * c
    if abs(area) < 0.5 * occ_area or abs(area) > 1.6 * occ_area:
        return _why(5)
    if area < 0:
        verts = verts[::-1]
    # dilated membership cells (global keys) for the candidate search
    dil = ndimage.binary_dilation(region, structure=_S3, iterations=2)
    yy, xx = np.nonzero(dil)
    keys = (yy + iy0).astype(np.int64) * W + (xx + ix0)
    return dict(verts=verts, keys=keys, nseg=int(nseg), info=info, area=abs(area),
                occ_area=occ_area)


def refine_buildings(xyz, before, after, building, cand_idx, planes, tol,
                     check_cancel=lambda: None, progress=lambda p, t: None):
    """Return (after2, stats). `after` already holds this run's building class."""
    threads.limit_numba()
    t_all = time.perf_counter()
    stats = dict(refine_applied=False)
    if not HAVE_NUMBA:
        stats['refine_skipped'] = 'numba unavailable'
        return after, stats
    building = int(building)
    is_b = after == building
    editable = is_b & (before != building)
    bidx = np.flatnonzero(is_b)
    if len(bidx) < 50 or not editable.any():
        stats['refine_skipped'] = 'too few building points'
        return after, stats
    px = np.ascontiguousarray(xyz[bidx, 0])
    py = np.ascontiguousarray(xyz[bidx, 1])
    pz = np.ascontiguousarray(xyz[bidx, 2])
    c, spacing = _estimate_cell(px, py)
    x0, y0 = float(px.min()), float(py.min())
    inv = 1.0 / c
    ix = ((px - x0) * inv).astype(np.int64)
    iy = ((py - y0) * inv).astype(np.int64)
    W = int(ix.max()) + 8
    key = iy * W + ix
    ukeys, pcell = np.unique(key, return_inverse=True)
    pcell = np.ascontiguousarray(pcell.reshape(-1), dtype=np.int64)
    ncell = len(ukeys)
    off, order = _k_group_points(pcell, ncell)
    progress(0, 'Building refinement: grouping')
    check_cancel()
    comp = _k_components(ukeys, W)
    _, glab = np.unique(comp, return_inverse=True)
    glab = np.asarray(glab, dtype=np.int64).reshape(-1)
    ngrp = int(glab.max()) + 1
    gsize = np.bincount(glab, minlength=ngrp)
    valid_group = gsize >= _MIN_GROUP_CELLS
    stats.update(refine_cell_m=c, refine_spacing_m=spacing, refine_groups=int(valid_group.sum()))
    # per-cell normals / roughness
    cnorm = np.zeros((ncell, 3))
    crms = np.zeros(ncell)
    _k_cell_normals(off, order, px, py, pz, cnorm, crms)

    # group -> its cells
    corder = np.argsort(glab, kind='stable')
    goff = np.searchsorted(glab[corder], np.arange(ngrp + 1))
    cx_all = (ukeys % W).astype(np.int64)
    cy_all = (ukeys // W).astype(np.int64)
    tau = max(0.5 * c, 2.0 * spacing, 0.12)
    jobs = []
    gids = np.flatnonzero(valid_group)
    for g in gids:
        cs = corder[goff[g]:goff[g + 1]]
        jobs.append((int(g), cx_all[cs], cy_all[cs], W, x0, y0, c, tau, cs.astype(np.int64),
                     off, order, px, py, 24))
    progress(10, 'Building refinement: outlines')
    results = {}
    from concurrent.futures import ThreadPoolExecutor

    def run(job):
        try:
            return job[0], _group_geometry(job)
        except Exception:  # a failing building is simply left unchanged
            return job[0], None
    workers = _threads()
    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for g, r in pool.map(run, jobs, chunksize=max(1, len(jobs) // (workers * 4))):
                results[g] = r
    else:
        for job in jobs:
            g, r = run(job)
            results[g] = r
    check_cancel()
    ok_groups = [g for g in gids if results.get(int(g)) is not None]
    stats.update(refine_outlines=len(ok_groups), refine_outline_fallback=int(len(gids) - len(ok_groups)),
                 refine_segments=int(sum(results[g]['nseg'] for g in ok_groups)),
                 refine_snapped=int(sum(results[g]['info']['snapped'] for g in ok_groups)),
                 refine_parallel=int(sum(results[g]['info']['parallel'] for g in ok_groups)),
                 refine_perpendicular=int(sum(results[g]['info']['perpendicular'] for g in ok_groups)),
                 refine_collinear=int(sum(results[g]['info']['collinear'] for g in ok_groups)),
                 refine_rectilinear=int(sum(1 for g in ok_groups if results[g]['info']['rectilinear'])))
    if not ok_groups:
        stats['refine_seconds'] = time.perf_counter() - t_all
        return after, stats

    # polygons and planes in compact per-group arrays
    gindex = {int(g): k for k, g in enumerate(ok_groups)}
    vx = np.concatenate([results[g]['verts'][:, 0] for g in ok_groups])
    vy = np.concatenate([results[g]['verts'][:, 1] for g in ok_groups])
    voff = np.zeros(len(ok_groups) + 1, dtype=np.int64)
    voff[1:] = np.cumsum([len(results[g]['verts']) for g in ok_groups])
    # plane -> group by the majority group of its inlier points
    cell_group = np.full(ncell, -1, dtype=np.int64)
    kmap = np.full(ngrp, -1, dtype=np.int64)
    for g, k in gindex.items():
        kmap[g] = k
    cell_group = kmap[glab]
    pt_group_cell = cell_group[pcell]                 # per building point
    pos_in_b = np.full(len(xyz), -1, dtype=np.int64)
    pos_in_b[bidx] = np.arange(len(bidx))
    pm, pn, pg = [], [], []
    for p in planes:
        gi = p['global_idx']
        bi = pos_in_b[gi]
        bi = bi[bi >= 0]
        if not len(bi):
            continue
        gg = pt_group_cell[bi]
        gg = gg[gg >= 0]
        if not len(gg):
            continue
        pm.append(p['mean'])
        pn.append(p['normal'])
        pg.append(int(np.bincount(gg).argmax()))
    stats['refine_planes_used'] = len(pg)
    if not pg:
        stats['refine_seconds'] = time.perf_counter() - t_all
        return after, stats
    pg = np.asarray(pg)
    po = np.argsort(pg, kind='stable')
    pmean = np.ascontiguousarray(np.asarray(pm)[po])
    pnorm = np.ascontiguousarray(np.asarray(pn)[po])
    poff = np.searchsorted(pg[po], np.arange(len(ok_groups) + 1)).astype(np.int64)

    # --- 3-D validation of the original points of this run
    progress(55, 'Building refinement: validating boundary points')
    eps = max(EPS_C * c, EPS_MIN)
    cosn = math.cos(math.radians(30.0))
    tol_r = max(float(tol), 0.05)
    ed_b = np.flatnonzero(editable[bidx] & (pt_group_cell >= 0))
    remove = np.zeros(len(ed_b), dtype=bool)
    _k_validate(np.ascontiguousarray(px[ed_b]), np.ascontiguousarray(py[ed_b]), np.ascontiguousarray(pz[ed_b]),
                np.ascontiguousarray(pt_group_cell[ed_b]), np.ascontiguousarray(pcell[ed_b]),
                cnorm, crms, vx, vy, voff, pmean, pnorm, poff, tol_r, eps, cosn, R_FAR, R_NEAR, FAR_OR, remove)
    check_cancel()
    rm_global = bidx[ed_b[remove]]

    # --- connectivity: fragments cut off by the removals (cells of the surviving points)
    after2 = after.copy()
    n_frag = 0
    if len(rm_global):
        after2[rm_global] = before[rm_global]
        lost = np.unique(pt_group_cell[ed_b[remove]])
        porder = np.argsort(pt_group_cell, kind='stable')
        poff_g = np.searchsorted(pt_group_cell[porder], np.arange(len(ok_groups) + 1))
        alive = after2[bidx] == building
        for gk in lost:
            members = porder[poff_g[gk]:poff_g[gk + 1]]
            members = members[alive[members]]
            if len(members) < 4:
                continue
            gx_, gy_ = ix[members], iy[members]
            lx0, ly0 = int(gx_.min()), int(gy_.min())
            grid = np.zeros((int(gy_.max()) - ly0 + 3, int(gx_.max()) - lx0 + 3), dtype=bool)
            grid[gy_ - ly0 + 1, gx_ - lx0 + 1] = True
            lab, nl = ndimage.label(grid, structure=_S3)
            if nl < 2:
                continue
            sz = np.asarray(ndimage.sum(grid, lab, index=np.arange(1, nl + 1)))
            main = 1 + int(np.argmax(sz))
            small = (lab != main) & (lab > 0)
            small_ids = np.flatnonzero(sz < 6) + 1
            small = np.isin(lab, small_ids) & (lab != main)
            frag = small[gy_ - ly0 + 1, gx_ - lx0 + 1] & editable[bidx[members]]
            if frag.any():
                fi = bidx[members[frag]]
                after2[fi] = before[fi]
                n_frag += int(len(fi))
    rm_total = int(len(rm_global)) + n_frag
    # candidates: unclassified source points inside an outline and on a roof plane
    progress(70, 'Building refinement: recovering roof points')
    dk_list, dg_list = [], []
    for g in ok_groups:
        k = results[g]['keys']
        dk_list.append(k)
        dg_list.append(np.full(len(k), gindex[int(g)], dtype=np.int64))
    dk = np.concatenate(dk_list)
    dg = np.concatenate(dg_list)
    so = np.argsort(dk, kind='stable')
    dk, dg = dk[so], dg[so]
    first = np.ones(len(dk), dtype=bool)
    first[1:] = dk[1:] != dk[:-1]
    dk, dg = np.ascontiguousarray(dk[first]), np.ascontiguousarray(dg[first])
    cidx = cand_idx[after2[cand_idx] != building]
    cx = np.ascontiguousarray(xyz[cidx, 0])
    cy = np.ascontiguousarray(xyz[cidx, 1])
    cz = np.ascontiguousarray(xyz[cidx, 2])
    add = np.zeros(len(cidx), dtype=bool)
    _k_candidates(cx, cy, cz, dk, dg, x0, y0, inv, W, vx, vy, voff, pmean, pnorm, poff, tol_r, eps, add)
    added = cidx[add]
    if len(added):
        after2[added] = building
    stats.update(refine_applied=True, refine_removed=rm_total, refine_removed_fragments=n_frag, refine_recovered=int(len(added)),
                 refine_eval_points=int(len(ed_b)), refine_candidates=int(len(cidx)),
                 refine_seconds=time.perf_counter() - t_all)
    progress(95, 'Building refinement: done')
    return after2, stats
