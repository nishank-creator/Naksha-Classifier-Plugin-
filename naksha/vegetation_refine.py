"""Roof / planar-structure rejection for the height-above-ground vegetation pass.

The vegetation algorithm (height bands) is unchanged. Afterwards, with no
user parameters, vegetation points that this run assigned are checked:

 1. Candidates: points the pass just assigned to a vegetation class (plus nearby elevated
    source points as geometric context). Nothing else can ever be changed.
 2. Multi-scale PCA: three radii derived from the measured point spacing; at every point
    the scale with minimum eigenentropy is used (Weinmann optimal neighbourhood).
    Eigenvalue features: linearity, planarity, scattering, surface variation,
    anisotropy, omnivariance, eigenentropy; roughness = sqrt(smallest eigenvalue).
 3. Normal consistency: mean |n_i . n_j| over the neighbourhood.
 4. Seeds: strict planar points (surface variation, roughness and consistency under
    thresholds computed from the measured noise and the neighbourhood radius).
 5. RANSAC (+ TLS refit) multi-plane extraction on each connected seed component.
 6. A plane is a building surface only if it is elevated, wide, large and not too steep
    (or touches an existing building class at relaxed limits). Flat lawns, embankments,
    hedges and rough canopy never qualify. Validated planes grow, through spatial
    connectivity and plane residual, over the whole roof (all candidates on the plane).
 7. Vegetation points on validated surfaces are restored to their previous class.
    Points off the plane (overhanging branches, adjacent trees) stay vegetation.

Heavy loops are multithreaded numba kernels (native machine code, nogil); the neighbour
search is a counting-sort grid over the candidate set only (one grid, no KD-tree builds).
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

MIN_HEIGHT_M = 1.8         # a roof plane sits at least this far above the ground TIN
MIN_AREA_M2 = 10.0         # footprint of a validated plane
MIN_WIDTH_M = 2.2          # narrowest footprint extent (hedges are narrower)
MAX_TILT_DEG = 75.0
SIGMA_PCT = 15.0          # percentile of cell roughness taken as the measurement-noise floor
SIGMA_MAX = 0.06
AMB_K = 4.0               # a cell is a planar candidate when its residual <= max(AMB_K*sigma, AMB_MIN)
AMB_MIN = 0.06
CONTEXT_HEIGHT_M = 0.5     # non-vegetation source points above this join as geometry context


def enabled():
    return HAVE_NUMBA and os.environ.get('NAKSHA_PLUGIN_VEGETATION_REFINE', '1').strip().lower() not in (
        '0', 'false', 'no', 'off')


if HAVE_NUMBA:
    @njit(cache=True)
    def _csr(cell, ncell):
        off = np.zeros(ncell + 1, np.int64)
        for i in range(cell.shape[0]):
            off[cell[i] + 1] += 1
        for c in range(ncell):
            off[c + 1] += off[c]
        pos = off[:-1].copy()
        order = np.empty(cell.shape[0], np.int64)
        for i in range(cell.shape[0]):
            order[pos[cell[i]]] = i
            pos[cell[i]] += 1
        return off, order

    @njit(parallel=True, cache=True)
    def _k_cells(P, off, order, ncell, cn, crms):
        for c in prange(ncell):
            a = off[c]
            b = off[c + 1]
            n = b - a
            cn[c] = n
            if n < 8:
                continue
            mx = 0.0
            my = 0.0
            mz = 0.0
            for k in range(a, b):
                i = order[k]
                mx += P[i, 0]
                my += P[i, 1]
                mz += P[i, 2]
            mx /= n
            my /= n
            mz /= n
            cov = np.zeros((3, 3))
            for k in range(a, b):
                i = order[k]
                dx = P[i, 0] - mx
                dy = P[i, 1] - my
                dz = P[i, 2] - mz
                cov[0, 0] += dx * dx
                cov[0, 1] += dx * dy
                cov[0, 2] += dx * dz
                cov[1, 1] += dy * dy
                cov[1, 2] += dy * dz
                cov[2, 2] += dz * dz
            cov[1, 0] = cov[0, 1]
            cov[2, 0] = cov[0, 2]
            cov[2, 1] = cov[1, 2]
            w = np.linalg.eigvalsh(cov / n)
            crms[c] = math.sqrt(max(w[0], 0.0))

    @njit(parallel=True, cache=True)
    def _k_features(P, W, off, order, nx, ny, x0, y0, inv, radii, minn, F, N, BR):
        """Multi-scale PCA per working point. F columns: linearity, planarity, scattering,
        surface variation, anisotropy, omnivariance, eigenentropy, roughness."""
        for wi in prange(W.shape[0]):
            i = W[wi]
            x = P[i, 0]
            y = P[i, 1]
            z = P[i, 2]
            cx = min(max(int((x - x0) * inv), 0), nx - 1)
            cy = min(max(int((y - y0) * inv), 0), ny - 1)
            best = 1e30
            for s in range(radii.shape[0]):
                r2 = radii[s] * radii[s]
                n = 0
                sx = 0.0
                sy = 0.0
                sz = 0.0
                sxx = 0.0
                sxy = 0.0
                sxz = 0.0
                syy = 0.0
                syz = 0.0
                szz = 0.0
                for yy in range(max(cy - 1, 0), min(cy + 2, ny)):
                    for xx in range(max(cx - 1, 0), min(cx + 2, nx)):
                        c = yy * nx + xx
                        for k in range(off[c], off[c + 1]):
                            j = order[k]
                            dx = P[j, 0] - x
                            dy = P[j, 1] - y
                            dz = P[j, 2] - z
                            if dx * dx + dy * dy + dz * dz <= r2:
                                n += 1
                                sx += dx
                                sy += dy
                                sz += dz
                                sxx += dx * dx
                                sxy += dx * dy
                                sxz += dx * dz
                                syy += dy * dy
                                syz += dy * dz
                                szz += dz * dz
                if n < minn:
                    continue
                mx = sx / n
                my = sy / n
                mz = sz / n
                cov = np.empty((3, 3))
                cov[0, 0] = sxx / n - mx * mx
                cov[0, 1] = sxy / n - mx * my
                cov[0, 2] = sxz / n - mx * mz
                cov[1, 1] = syy / n - my * my
                cov[1, 2] = syz / n - my * mz
                cov[2, 2] = szz / n - mz * mz
                cov[1, 0] = cov[0, 1]
                cov[2, 0] = cov[0, 2]
                cov[2, 1] = cov[1, 2]
                w, v = np.linalg.eigh(cov)
                l3 = max(w[0], 0.0)
                l2 = max(w[1], 0.0)
                l1 = max(w[2], 0.0)
                tot = l1 + l2 + l3
                if tot < 1e-18 or l1 < 1e-18:
                    continue
                ent = 0.0
                for e in (l1 / tot, l2 / tot, l3 / tot):
                    if e > 1e-12:
                        ent -= e * math.log(e)
                if ent < best:
                    best = ent
                    F[wi, 0] = (l1 - l2) / l1
                    F[wi, 1] = (l2 - l3) / l1
                    F[wi, 2] = l3 / l1
                    F[wi, 3] = l3 / tot
                    F[wi, 4] = (l1 - l3) / l1
                    F[wi, 5] = (math.sqrt(l1) * math.sqrt(l2) * math.sqrt(l3)) ** (1.0 / 3.0)
                    F[wi, 6] = ent
                    F[wi, 7] = math.sqrt(l3)
                    sg = 1.0 if v[2, 0] >= 0 else -1.0
                    N[wi, 0] = v[0, 0] * sg
                    N[wi, 1] = v[1, 0] * sg
                    N[wi, 2] = v[2, 0] * sg
                    BR[wi] = radii[s]

    @njit(parallel=True, cache=True)
    def _k_consistency(P, W, slot, N, off, order, nx, ny, x0, y0, inv, r, out):
        r2 = r * r
        for wi in prange(W.shape[0]):
            if N[wi, 0] == 0.0 and N[wi, 1] == 0.0 and N[wi, 2] == 0.0:
                continue
            i = W[wi]
            x = P[i, 0]
            y = P[i, 1]
            z = P[i, 2]
            cx = min(max(int((x - x0) * inv), 0), nx - 1)
            cy = min(max(int((y - y0) * inv), 0), ny - 1)
            tot = 0.0
            cnt = 0
            for yy in range(max(cy - 1, 0), min(cy + 2, ny)):
                for xx in range(max(cx - 1, 0), min(cx + 2, nx)):
                    c = yy * nx + xx
                    for k in range(off[c], off[c + 1]):
                        j = order[k]
                        sj = slot[j]
                        if sj < 0 or sj == wi:
                            continue
                        dx = P[j, 0] - x
                        dy = P[j, 1] - y
                        dz = P[j, 2] - z
                        if dx * dx + dy * dy + dz * dz > r2:
                            continue
                        if N[sj, 0] == 0.0 and N[sj, 1] == 0.0 and N[sj, 2] == 0.0:
                            continue
                        tot += abs(N[wi, 0] * N[sj, 0] + N[wi, 1] * N[sj, 1] + N[wi, 2] * N[sj, 2])
                        cnt += 1
            if cnt >= 4:
                out[wi] = tot / cnt

    @njit(cache=True)
    def _find(parent, a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    @njit(cache=True)
    def _k_components(P, seedpts, seedid, off, order, nx, ny, x0, y0, inv, r):
        """Union seeds that are neighbours (spatial connectivity of planar points)."""
        ns = seedpts.shape[0]
        parent = np.arange(ns)
        r2 = r * r
        for a in range(ns):
            i = seedpts[a]
            x = P[i, 0]
            y = P[i, 1]
            z = P[i, 2]
            cx = min(max(int((x - x0) * inv), 0), nx - 1)
            cy = min(max(int((y - y0) * inv), 0), ny - 1)
            for yy in range(max(cy - 1, 0), min(cy + 2, ny)):
                for xx in range(max(cx - 1, 0), min(cx + 2, nx)):
                    c = yy * nx + xx
                    for k in range(off[c], off[c + 1]):
                        j = order[k]
                        b = seedid[j]
                        if b < 0 or b <= a:
                            continue
                        dx = P[j, 0] - x
                        dy = P[j, 1] - y
                        dz = P[j, 2] - z
                        if dx * dx + dy * dy + dz * dz <= r2:
                            ra = _find(parent, a)
                            rb = _find(parent, b)
                            if ra != rb:
                                parent[ra] = rb
        lab = np.empty(ns, np.int64)
        for a in range(ns):
            lab[a] = _find(parent, a)
        return lab

    @njit(cache=True)
    def _k_ransac(Q, tol, iters, seed, min_nz, sample_n):
        n = Q.shape[0]
        state = np.uint64(seed) | np.uint64(1)
        step = 1
        m = n
        if n > sample_n:
            step = n // sample_n
            m = n // step
        best = -1
        plane = np.zeros(4)
        for it in range(iters):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            a = int((state >> np.uint64(33)) % np.uint64(n))
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            b = int((state >> np.uint64(33)) % np.uint64(n))
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            c = int((state >> np.uint64(33)) % np.uint64(n))
            if a == b or b == c or a == c:
                continue
            ux = Q[b, 0] - Q[a, 0]
            uy = Q[b, 1] - Q[a, 1]
            uz = Q[b, 2] - Q[a, 2]
            vx = Q[c, 0] - Q[a, 0]
            vy = Q[c, 1] - Q[a, 1]
            vz = Q[c, 2] - Q[a, 2]
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln < 1e-9:
                continue
            nx /= ln
            ny /= ln
            nz /= ln
            if nz < 0:
                nx = -nx
                ny = -ny
                nz = -nz
            if nz < min_nz:
                continue
            d = -(nx * Q[a, 0] + ny * Q[a, 1] + nz * Q[a, 2])
            cnt = 0
            for k in range(m):
                q = k * step
                if abs(nx * Q[q, 0] + ny * Q[q, 1] + nz * Q[q, 2] + d) <= tol:
                    cnt += 1
            if cnt > best:
                best = cnt
                plane[0] = nx
                plane[1] = ny
                plane[2] = nz
                plane[3] = d
        return best, plane

    @njit(cache=True)
    def _k_grow(P, lab, plane, off, order, nx, ny, x0, y0, inv, r, tol):
        """Spread validated plane labels to connected candidates lying on the plane."""
        n = P.shape[0]
        queue = np.empty(n, np.int64)
        head = 0
        tail = 0
        for i in range(n):
            if lab[i] >= 0:
                queue[tail] = i
                tail += 1
        r2 = r * r
        while head < tail:
            i = queue[head]
            head += 1
            q = lab[i]
            x = P[i, 0]
            y = P[i, 1]
            z = P[i, 2]
            cx = min(max(int((x - x0) * inv), 0), nx - 1)
            cy = min(max(int((y - y0) * inv), 0), ny - 1)
            for yy in range(max(cy - 1, 0), min(cy + 2, ny)):
                for xx in range(max(cx - 1, 0), min(cx + 2, nx)):
                    c = yy * nx + xx
                    for k in range(off[c], off[c + 1]):
                        j = order[k]
                        if lab[j] >= 0:
                            continue
                        dx = P[j, 0] - x
                        dy = P[j, 1] - y
                        dz = P[j, 2] - z
                        if dx * dx + dy * dy + dz * dz > r2:
                            continue
                        dist = (plane[q, 0] * P[j, 0] + plane[q, 1] * P[j, 1]
                                + plane[q, 2] * P[j, 2] + plane[q, 3])
                        if abs(dist) <= tol:
                            lab[j] = q
                            queue[tail] = j
                            tail += 1
        return tail


def _estimate_spacing(x, y):
    c0 = 0.5
    sub = max(1, len(x) // 400_000)
    xs, ys = x[::sub], y[::sub]
    ix = ((xs - xs.min()) / c0).astype(np.int64)
    iy = ((ys - ys.min()) / c0).astype(np.int64)
    key = iy * (int(ix.max()) + 3) + ix
    ppc = max(len(key) / max(len(np.unique(key)), 1), 1.0) * sub
    return float(c0 / math.sqrt(ppc))


def _tls_plane(pts):
    mean = pts.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((pts - mean).T))
    nrm = v[:, 0]
    if nrm[2] < 0:
        nrm = -nrm
    return nrm, -float(nrm @ mean)


def refine_vegetation(xyz, before, after, cand_idx, dz, destinations, building=None,
                      check_cancel=lambda: None, progress=lambda p, t: None):
    """Return (after2, stats). `after` holds this run's vegetation; `before` is the state
    the pass started from (restored for rejected points)."""
    threads.limit_numba()
    t_all = time.perf_counter()
    stats = dict(veg_refine_applied=False)
    tm = {}
    tl = [t_all]

    def lap(name):
        now = time.perf_counter()
        tm[name] = round(now - tl[0], 2)
        tl[0] = now

    if not HAVE_NUMBA:
        stats['veg_refine_skipped'] = 'numba unavailable'
        return after, stats
    dest = np.array(sorted(int(d) for d in destinations))
    cur = after[cand_idx]
    isveg = np.isin(cur, dest) & ~np.isin(before[cand_idx], dest)
    if isveg.sum() < 200:
        stats['veg_refine_skipped'] = 'too few vegetation points'
        return after, stats
    finite_dz = np.isfinite(dz)
    keep = isveg | (finite_dz & (dz >= CONTEXT_HEIGHT_M))
    U = cand_idx[keep]
    isveg_u = isveg[keep]
    dz_u = dz[keep].astype(np.float32)
    origin = xyz[U].min(axis=0)
    P = np.ascontiguousarray((xyz[U] - origin).astype(np.float32))
    m = len(U)
    spacing = _estimate_spacing(P[:, 0], P[:, 1])
    g = float(np.clip(8.0 * spacing, 1.0, 3.0))
    radii = np.array([0.45 * g, 0.70 * g, 1.0 * g])
    extent = P[:, :2].max(axis=0)
    while (int(extent[0] / g) + 2) * (int(extent[1] / g) + 2) > 60_000_000:
        g *= 1.5
        radii = np.array([0.45 * g, 0.70 * g, 1.0 * g])
    nx, ny = int(extent[0] / g) + 2, int(extent[1] / g) + 2
    inv = 1.0 / g
    cell = (np.floor(P[:, 1] * inv).astype(np.int64) * nx + np.floor(P[:, 0] * inv).astype(np.int64))
    off, order = _csr(cell, nx * ny)
    lap('grid')
    cn = np.zeros(nx * ny, np.int64)
    crms = np.zeros(nx * ny)
    progress(0, 'Vegetation refinement: surface analysis')
    check_cancel()
    _k_cells(P, off, order, nx * ny, cn, crms)
    lap('cells')
    ok_cells = cn >= 12
    if ok_cells.sum() < 10:
        stats['veg_refine_skipped'] = 'too few dense cells'
        return after, stats
    # measured noise: smoothest cells are planar surfaces, their residual is the noise floor
    sigma = float(np.clip(np.percentile(crms[ok_cells], SIGMA_PCT), 0.008, SIGMA_MAX))
    amb = (cn >= 8) & (crms <= max(AMB_K * sigma, AMB_MIN))
    working = ndimage.binary_dilation(amb.reshape(ny, nx), iterations=1).ravel()
    wmask = working[cell]
    W = np.ascontiguousarray(np.flatnonzero(wmask).astype(np.int64))
    stats.update(veg_refine_points=int(m), veg_refine_spacing_m=spacing, veg_refine_cell_m=g,
                 veg_refine_noise_m=sigma, veg_refine_working=int(len(W)))
    if len(W) < 50:
        stats['veg_refine_skipped'] = 'no planar candidates'
        stats['veg_refine_seconds'] = time.perf_counter() - t_all
        return after, stats
    nw = len(W)
    F = np.zeros((nw, 8), np.float32)
    N = np.zeros((nw, 3), np.float32)
    BR = np.zeros(nw, np.float32)
    progress(15, 'Vegetation refinement: multi-scale PCA')
    _k_features(P, W, off, order, nx, ny, 0.0, 0.0, inv, radii, 8, F, N, BR)
    lap('features')
    check_cancel()
    slot = np.full(m, -1, np.int64)
    slot[W] = np.arange(nw)
    cons = np.zeros(nw, np.float32)
    _k_consistency(P, W, slot, N, off, order, nx, ny, 0.0, 0.0, inv, float(radii[1]), cons)
    lap('consistency')
    progress(40, 'Vegetation refinement: planar seeds')
    sv, rough = F[:, 3], F[:, 7]
    r_best = np.where(BR > 0, BR, radii[1])
    tau_sv = np.clip(4.0 * (sigma / r_best) ** 2, 0.004, 0.05)
    tau_r = float(np.clip(3.0 * sigma, 0.03, 0.15))
    nz_min = math.cos(math.radians(MAX_TILT_DEG))
    seed_w = ((BR > 0) & (sv <= tau_sv) & (rough <= tau_r) & (cons >= 0.9) & (N[:, 2] >= nz_min))
    seed_pts = np.ascontiguousarray(W[seed_w])
    stats['veg_refine_seed_points'] = int(len(seed_pts))
    if len(seed_pts) < 50:
        stats['veg_refine_seconds'] = time.perf_counter() - t_all
        stats['veg_refine_applied'] = True
        stats['veg_refine_removed'] = 0
        return after, stats
    seedid = np.full(m, -1, np.int64)
    seedid[seed_pts] = np.arange(len(seed_pts))
    comp = _k_components(P, seed_pts, seedid, off, order, nx, ny, 0.0, 0.0, inv, float(radii[0]))
    lap('components')
    _, comp_id = np.unique(comp, return_inverse=True)
    comp_id = comp_id.reshape(-1)
    order_c = np.argsort(comp_id, kind='stable')
    bounds = np.searchsorted(comp_id[order_c], np.arange(comp_id.max() + 2))
    min_pts = int(max(30, 0.3 * MIN_AREA_M2 / (spacing * spacing)))
    tol = float(np.clip(3.0 * sigma, 0.04, 0.15))
    # existing building class raster (touching a known building relaxes the limits)
    if building is not None:
        bsel = np.flatnonzero(before_or_after_building(after, building))
        bcells = np.zeros(nx * ny, dtype=bool)
        if len(bsel):
            bb = xyz[bsel] - origin
            ok = (bb[:, 0] >= 0) & (bb[:, 1] >= 0) & (bb[:, 0] < nx * g) & (bb[:, 1] < ny * g)
            bcells[(np.floor(bb[ok, 1] * inv).astype(np.int64) * nx + np.floor(bb[ok, 0] * inv).astype(np.int64))] = True
        bcells = ndimage.binary_dilation(bcells.reshape(ny, nx), iterations=2).ravel()
    else:
        bcells = np.zeros(nx * ny, dtype=bool)
    progress(50, 'Vegetation refinement: RANSAC plane validation')
    planes = []
    lab = np.full(m, -1, np.int64)
    n_comp = int(comp_id.max()) + 1
    stats['veg_refine_components'] = n_comp
    rng_seed = 20240601
    n_ransac = 0
    for ci in range(n_comp):
        members = order_c[bounds[ci]:bounds[ci + 1]]
        if len(members) < min_pts:
            continue
        pts_idx = seed_pts[members]
        Q0 = P[pts_idx].astype(np.float64)
        centre = Q0.mean(axis=0)
        remaining = np.arange(len(pts_idx))
        for _ in range(8):
            if len(remaining) < min_pts:
                break
            Q = Q0[remaining] - centre
            best, pl = _k_ransac(Q, tol, 200, rng_seed + ci * 7 + _, nz_min, 6000)
            n_ransac += 1
            if best < 0:
                break
            res = np.abs(Q @ pl[:3] + pl[3])
            inl = res <= tol
            if inl.sum() < min_pts:
                break
            nrm, d = _tls_plane(Q[inl])                       # TLS refit on inliers
            res = np.abs(Q @ nrm + d)
            inl = res <= tol
            if inl.sum() < min_pts or nrm[2] < nz_min:
                break
            sel = remaining[inl]
            pi = pts_idx[sel]
            # building-surface validation
            xy = Q0[sel, :2]
            cells05 = np.unique(np.floor(xy * 2.0).astype(np.int64), axis=0)
            area = 0.25 * len(cells05)
            ev = np.linalg.eigvalsh(np.cov((xy - xy.mean(axis=0)).T))
            width = math.sqrt(12.0 * max(ev[0], 0.0))
            mean_dz = float(np.nanmean(dz_u[pi])) if np.isfinite(dz_u[pi]).any() else float('nan')
            tilt = math.degrees(math.acos(min(abs(nrm[2]), 1.0)))
            touches = bool(bcells[cell[pi]].any())
            strict = (np.isfinite(mean_dz) and mean_dz >= MIN_HEIGHT_M and area >= MIN_AREA_M2
                      and width >= MIN_WIDTH_M)
            relaxed = (touches and np.isfinite(mean_dz) and mean_dz >= 0.75 * MIN_HEIGHT_M
                       and area >= MIN_AREA_M2 / 3.0 and width >= 0.6 * MIN_WIDTH_M)
            if tilt <= MAX_TILT_DEG and (strict or relaxed):
                # plane in absolute P coordinates: n.(x - centre) + d = 0
                dP = d - float(nrm @ centre)
                planes.append((nrm[0], nrm[1], nrm[2], dP))
                lab[pi] = len(planes) - 1
            remaining = remaining[~inl]
    lap('ransac')
    stats['veg_refine_ransac_runs'] = n_ransac
    stats['veg_refine_planes'] = len(planes)
    if not planes:
        stats.update(veg_refine_applied=True, veg_refine_removed=0,
                     veg_refine_seconds=time.perf_counter() - t_all)
        return after, stats
    progress(75, 'Vegetation refinement: connected roof growth')
    pl = np.ascontiguousarray(np.asarray(planes, dtype=np.float64))
    _k_grow(P, lab, pl, off, order, nx, ny, 0.0, 0.0, inv, float(radii[0]), 1.25 * tol)
    lap('grow')
    check_cancel()
    restore = (lab >= 0) & isveg_u
    ridx = U[restore]
    after2 = after.copy()
    after2[ridx] = before[ridx]
    stats.update(veg_refine_applied=True, veg_refine_removed=int(len(ridx)),
                 veg_refine_roof_points=int((lab >= 0).sum()),
                 veg_refine_seconds=time.perf_counter() - t_all, veg_refine_stage_s=tm)
    progress(95, 'Vegetation refinement: done')
    return after2, stats


def before_or_after_building(arr, building):
    return arr == int(building)
