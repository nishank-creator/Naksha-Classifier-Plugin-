"""Conductor-guided utility pole recovery.

Runs after the existing pole passes, which it does not replace. The geometric
pass groups tall columns and skips a whole group once a pole touches
vegetation; this stage instead looks for a near-vertical axis inside the
clutter, one seed column at a time:

1. Vertical projection density: columns occupied over several height slices,
   searched near conductors and independently elsewhere.
2. RANSAC near-vertical 3D axis, scored by occupied slices (not point count, so
   a dense crown cannot outvote a thin shaft), then Total Least Squares.
3. Vertical slice profile: continuity from near the ground and a clear ring
   around the shaft.
4. Independent evidence. A conductor ending at or passing the top relaxes the
   profile limits; without one the shaft must be clear almost everywhere.

Only points on an accepted shaft change class. Coordinates are not touched.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
from scipy.spatial import cKDTree

from .pole_shapes import cross_section, shaft_width
from .tower_refine import _height_above_ground
from . import threads

CELL_M = 0.3
SLICE_M = 0.5
SEARCH_M = 1.4          # neighbourhood searched around a seed column
MIN_HEIGHT_M = 5.0
CLEAR_SLICES = 4        # half-metre slices that must stand clear of clutter
MAX_TILT = 0.27         # horizontal drift per metre of height (15 degrees)


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_POLE_REFINE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


class _Grid:
    """Point indices by plan cell, for repeated radius gathers without a tree."""

    def __init__(self, xy, size=SEARCH_M):
        self.size = size
        key = self._key(np.floor(xy / size).astype(np.int64))
        self.order = np.argsort(key, kind='stable')
        self.keys, self.start = np.unique(key[self.order], return_index=True)
        self.start = np.r_[self.start, len(key)]

    @staticmethod
    def _key(ij):
        return (ij[..., 0] << 32) + ij[..., 1]

    def gather(self, centre, reach):
        ring = int(np.ceil(reach / self.size))
        base = np.floor(centre / self.size).astype(np.int64)
        steps = np.arange(-ring, ring + 1)
        cells = base + np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        key = self._key(cells)
        at = np.searchsorted(self.keys, key)
        inside = at < len(self.keys)
        at, key = at[inside], key[inside]
        at = at[self.keys[at] == key]
        if not len(at):
            return np.empty(0, np.int64)
        return np.concatenate([self.order[self.start[i]:self.start[i + 1]] for i in at])


def _seeds(local, hag, wire_tree):
    """Columns occupied in many height slices, strongest first, 1 m apart."""
    ij = np.floor(local[:, :2] / CELL_M).astype(np.int64)
    key = (ij[:, 0] << 32) + ij[:, 1]
    level = np.floor(hag / SLICE_M).astype(np.int64)
    # One integer per (column, slice): far faster than unique over two columns.
    # One spatial sort counts occupied slices in each column.
    order = np.lexsort((level, key))
    key, level = key[order], level[order]
    changed = key[1:] != key[:-1]
    starts = np.flatnonzero(np.r_[True, changed])
    cells = key[starts]
    count = np.add.reduceat(np.r_[True, changed | (level[1:] != level[:-1])], starts)
    centre = (np.column_stack([cells >> 32, cells & 0xffffffff]) + 0.5) * CELL_M
    near_wire = np.zeros(len(cells), bool)
    if wire_tree is not None:
        near_wire = wire_tree.query(centre, k=1, workers=threads.count(), distance_upper_bound=2.5)[0] <= 2.5
    keep = (count >= 8) | (near_wire & (count >= 5))
    cells, count, centre, near_wire = cells[keep], count[keep], centre[keep], near_wire[keep]
    if not len(cells):
        return centre
    order = np.lexsort((cells, -count, ~near_wire))
    tree = cKDTree(centre)
    taken = np.zeros(len(cells), bool)
    seeds = []
    for i in order:
        if taken[i]:
            continue
        seeds.append(centre[i])
        taken[tree.query_ball_point(centre[i], 0.9)] = True
    return np.asarray(seeds)


def _standing_clear(local, hag, seeds, check_cancel):
    """Seeds with some height where their surroundings are thin, all at once.

    A shaft needs a clear ring along part of its length; a column inside foliage
    has none, and fitting it one at a time was almost all of the stage's time.
    """
    levels = max(90, int(hag.max() / SLICE_M) + 1)
    stride = 512 if levels > 128 else 128
    ij = np.floor(local[:, :2] / CELL_M).astype(np.int64)
    level = np.clip((hag / SLICE_M).astype(np.int64), 0, levels - 1)
    table, count = np.unique(((ij[:, 0] << 32) + ij[:, 1]) * stride + level, return_counts=True)
    home = np.floor(seeds / CELL_M).astype(np.int64)
    from . import native_kernels
    check_cancel()
    native = native_kernels.standing_clear(table, count, home, levels)
    if native is not None:
        return seeds[native >= CLEAR_SLICES]
    clear = np.zeros(len(seeds), np.int32)
    def screen(start):
        check_cancel()
        part = home[start:start + 4000]
        core = np.zeros((len(part), levels), np.int64)
        around = np.zeros((len(part), levels), np.int64)
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                away = max(abs(dx), abs(dy))
                if away == 2:                       # leave a band for wide shafts
                    continue
                cell = ((part[:, 0] + dx) << 32) + (part[:, 1] + dy)
                key = (cell * stride)[:, None] + np.arange(levels)
                at = np.minimum(np.searchsorted(table, key), len(table) - 1)
                found = np.where(table[at] == key, count[at], 0)
                if away < 2:
                    core += found
                else:
                    around += found
        clear[start:start + len(part)] = ((core >= 2) & (around <= core)).sum(axis=1)

    starts = range(0, len(seeds), 4000)
    with ThreadPoolExecutor(max_workers=threads.count()) as pool:
        list(pool.map(screen, starts))  # each batch writes its own slice
    return seeds[clear >= CLEAR_SLICES]


def _axis(points, hag, seed_xy, rng):
    """Best near-vertical line: (base_xy, slope_xy) scored by occupied slices."""
    if len(points) > 1500:
        pick = rng.choice(len(points), 1500, replace=False)
        points, hag = points[pick], hag[pick]
    core = np.flatnonzero(np.linalg.norm(points[:, :2] - seed_xy, axis=1) <= 0.6)
    if len(core) < 8:
        return None
    a = points[rng.choice(core, 160)]
    b = points[rng.choice(core, 160)]
    rise = b[:, 2] - a[:, 2]
    good = np.abs(rise) >= 2.0
    a, b, rise = a[good], b[good], rise[good]
    slope = (b[:, :2] - a[:, :2]) / rise[:, None]
    good = np.linalg.norm(slope, axis=1) <= MAX_TILT
    a, slope = a[good][:60], slope[good][:60]
    if not len(a):
        return None
    dz = points[:, 2][:, None] - a[:, 2][None, :]
    dx = points[:, 0][:, None] - (a[:, 0][None, :] + slope[:, 0][None, :] * dz)
    dy = points[:, 1][:, None] - (a[:, 1][None, :] + slope[:, 1][None, :] * dz)
    hit = dx * dx + dy * dy <= 0.3 ** 2
    level = (hag / SLICE_M).astype(np.int64)
    occupied = np.zeros((int(level.max()) + 1, len(a)), bool)
    rows, cols = np.nonzero(hit)
    occupied[level[rows], cols] = True
    # Among equally tall lines prefer the one with the least clutter around it.
    ring = ((dx * dx + dy * dy <= 0.8 ** 2) & ~hit).sum(axis=0)
    score = occupied.sum(axis=0) - 0.5 * ring / np.maximum(hit.sum(axis=0) + ring, 1) * occupied.sum(axis=0)
    best = int(np.argmax(score))
    inlier = points[hit[:, best]]
    if len(inlier) < 8:
        return None
    zc = inlier[:, 2] - inlier[:, 2].mean()
    var = float(zc @ zc)
    if var <= 0:
        return None
    s = (zc @ (inlier[:, :2] - inlier[:, :2].mean(axis=0))) / var
    if np.linalg.norm(s) > MAX_TILT:
        s = slope[best]
    return inlier[:, :2].mean(axis=0), float(inlier[:, 2].mean()), s


def _radial(points, axis):
    xy, z, slope = axis
    off = points[:, :2] - (xy + slope * (points[:, 2] - z)[:, None])
    return np.hypot(off[:, 0], off[:, 1])


def _recentre(points, hag, axis, width):
    """Axis through the middle of each slice, not through whichever face a line hit."""
    for _ in range(2):
        offset = _radial_frame(points, axis)
        inside = np.flatnonzero((np.hypot(offset[:, 0], offset[:, 1]) <= width + 0.05) & (hag >= 1.0))
        level = (hag[inside] / SLICE_M).astype(np.int64)
        z, centre = [], []
        for value in np.unique(level):
            part = inside[level == value]
            if len(part) < 4:
                continue
            low, high = np.percentile(offset[part], [3, 97], axis=0)
            z.append(points[part, 2].mean())
            centre.append((low + high) / 2.0 + axis[0] + axis[2] * (z[-1] - axis[1]))
        if len(z) < 4:
            return axis
        z, centre = np.asarray(z), np.asarray(centre)
        # Median of pairwise slopes: crossarm and clutter slices do not tilt it.
        i, j = np.triu_indices(len(z), 1)
        keep = np.abs(z[j] - z[i]) >= 1.5
        if not keep.any():
            return axis
        slope = np.median((centre[j[keep]] - centre[i[keep]]) / (z[j[keep]] - z[i[keep]])[:, None], axis=0)
        if np.linalg.norm(slope) > MAX_TILT:
            return axis
        middle = float(z.mean())
        axis = (np.median(centre - slope * (z - middle)[:, None], axis=0), middle, slope)
    return axis


def _under_slab(cover, grid, xy, top):
    """True when the shaft ends in a sheet that surrounds it: a column, not a pole."""
    near = grid.gather(xy, 2.0)
    if not len(near):
        return False
    delta = cover[near] - np.array([xy[0], xy[1], top])
    reach = np.hypot(delta[:, 0], delta[:, 1])
    ring = (reach > 0.7) & (reach <= 2.0) & (np.abs(delta[:, 2]) <= 0.8)
    if ring.sum() < 40:
        return False
    sector = ((np.arctan2(delta[ring, 1], delta[ring, 0]) + np.pi) / (np.pi / 4)).astype(int) % 8
    return bool(np.count_nonzero(np.bincount(sector, minlength=8) >= 5) >= 6)


def _radial_frame(points, axis):
    """Offsets from the axis in the plane across it, for cross-section fitting."""
    xy, z, slope = axis
    return points[:, :2] - (xy + slope * (points[:, 2] - z)[:, None])


def refine_poles(xyz, before, after, *, pole_class, eligible_classes, writable=None,
                 ground_class, conductor_class=None, building_class=None,
                 check_cancel=lambda: None,
                 progress=lambda p, t: None):
    """Return (classes, report). Adds `pole_class` along validated shafts."""
    started = time.perf_counter()
    report = dict(seeds=0, poles=0, connected=0, changed=0, items=[],
                  coordinates_modified=False)
    xyz = np.asarray(xyz, dtype=float)
    after = np.asarray(after)
    writable = np.ones(len(before), bool) if writable is None else np.asarray(writable, bool)
    finite = np.isfinite(xyz).all(axis=1)
    eligible = np.isin(after, list(eligible_classes)) | (after == pole_class)
    eligible &= finite & (after != ground_class) & (before != ground_class)
    rows = np.flatnonzero(eligible)
    if len(rows) < 50:
        return after, report
    progress(3, 'Poles: height above ground')
    ground_rows = np.flatnonzero(finite & ((after == ground_class) | (before == ground_class)))
    hag = _height_above_ground(xyz, rows, ground_rows, cell=2.0)
    keep = (hag >= 0.4) & (hag <= 150.0)
    rows, hag = rows[keep], hag[keep]
    if len(rows) < 50:
        return after, report
    origin = xyz[rows].min(axis=0)
    local = xyz[rows] - origin

    wires = np.empty((0, 3))
    if conductor_class is not None:
        wires = xyz[finite & (after == conductor_class)] - origin
    wire_tree = cKDTree(wires[:, :2]) if len(wires) else None
    progress(10, 'Poles: vertical columns')
    seeds = _seeds(local, hag, wire_tree)
    report['seeds'] = int(len(seeds))
    if len(seeds):
        progress(13, f'Poles: screening {len(seeds):,} columns')
        seeds = _standing_clear(local, hag, seeds, check_cancel)
    report['screened'] = int(len(seeds))
    if not len(seeds):
        return after, report
    grid = _Grid(local[:, :2])
    # Roof points (not eligible themselves) still show what a column carries.
    cover = local
    if building_class is not None:
        cover = np.vstack([local, xyz[finite & (after == building_class)] - origin])
    cover_grid = _Grid(cover[:, :2]) if len(cover) != len(local) else grid
    rng = np.random.default_rng(5821)
    taken = np.zeros(len(rows), bool)
    accepted = np.empty((0, 2))

    highest = float(hag.max())
    for number, seed in enumerate(seeds):
        if number % 200 == 0:
            check_cancel()
            progress(15 + int(80 * number / len(seeds)), 'Poles: validating shafts')
        if len(accepted) and np.min(np.linalg.norm(accepted - seed, axis=1)) < 1.5:
            continue
        near = grid.gather(seed, SEARCH_M)
        near = near[np.linalg.norm(local[near, :2] - seed, axis=1) <= SEARCH_M]
        if len(near) < 20 or np.ptp(hag[near]) < MIN_HEIGHT_M - 1.0:
            continue
        axis = _axis(local[near], hag[near], seed, rng)
        if axis is None:
            continue
        r = _radial(local[near], axis)
        if np.count_nonzero(r <= 0.35) < 16:
            continue
        # Centre the axis on the shaft cross-section: a polygon or H pole seen
        # from one side is not centred on the returns a line picks up.
        width = shaft_width(r, hag[near])
        # Cheap test first: most seeds are foliage with no tall run at all.
        filled = np.unique((hag[near][r <= width] / SLICE_M).astype(np.int64))
        if len(filled) < 0.6 * MIN_HEIGHT_M / SLICE_M:
            continue
        axis = _recentre(local[near], hag[near], axis, width)
        # The original seed cylinder clips leaning shafts. Follow the fitted
        # axis through overlapping grid windows, retaining the clutter ring.
        tilt = np.linalg.norm(axis[2])
        if (highest > 12 and tilt * highest > SEARCH_M * .5
                and np.any(r <= width) and np.ptp(hag[near][r <= width]) >= 4.0):
            base = float(np.median(local[near, 2] - hag[near]))
            steps = int(np.ceil(highest * tilt / SEARCH_M))
            parts = [near]
            for z in np.linspace(base, base + highest, steps + 1):
                centre = axis[0] + axis[2] * (z - axis[1])
                parts.append(grid.gather(centre, SEARCH_M * 1.5))
            expanded = np.unique(np.concatenate(parts))
            near = expanded[_radial(local[expanded], axis) <= SEARCH_M]
            if len(near) < 20:
                continue
            axis = _recentre(local[near], hag[near], axis, width)
        r = _radial(local[near], axis)
        width = shaft_width(r, hag[near])
        radius = float(np.median(r[r <= width])) if np.any(r <= width) else width
        inner = r <= width
        ring = (r > width + 0.12) & (r <= 1.0)
        level = (hag[near] / SLICE_M).astype(np.int64)
        size = int(level.max()) + 1
        n_inner = np.bincount(level[inner], minlength=size)
        n_ring = np.bincount(level[ring], minlength=size)
        present = np.flatnonzero(n_inner >= 2)
        if not len(present) or present[0] * SLICE_M > 2.5:
            continue
        # Contiguous run from the base; gaps up to 2 m are occlusion.
        breaks = np.flatnonzero(np.diff(present) > 4)
        run = present[:breaks[0] + 1] if len(breaks) else present
        first, last = int(run[0]), int(run[-1])
        height = (last + 1) * SLICE_M
        if height < MIN_HEIGHT_M:
            continue
        fill = len(run) / (last - first + 1)
        clean = n_ring[run] <= 0.35 * n_inner[run]
        lower = clean[run <= first + 0.7 * (last - first)]
        top_z = None
        connected = False
        if wire_tree is not None:
            top_point = near[inner & (level >= last - 1) & (level <= last)]
            if len(top_point):
                top_z = float(local[top_point, 2].mean())
                top_xy = axis[0] + axis[2] * (top_z - axis[1])
                close = np.asarray(wire_tree.query_ball_point(top_xy, 1.8), dtype=np.int64)
                connected = bool(np.count_nonzero((wires[close, 2] >= top_z - 3.0)
                                                  & (wires[close, 2] <= top_z + 1.5)) >= 5)
        if connected:
            ok = fill >= 0.6 and lower.mean() >= 0.55 and clean.mean() >= 0.45
        else:
            ok = (fill >= 0.8 and height >= 6.0 and radius <= 0.45 and clean.mean() >= 0.85
                  and lower.mean() >= 0.85)
        if not ok:
            continue
        base_z = float(np.median(local[near, 2] - hag[near]))
        top = base_z + height
        if _under_slab(cover, cover_grid, axis[0] + axis[2] * (top - axis[1]), top):
            continue
        shaft = near[inner & (hag[near] <= height + 0.3) & ~taken[near]]
        if len(shaft) < 16:
            continue
        taken[shaft] = True
        accepted = np.vstack([accepted, seed])
        report['poles'] += 1
        report['connected'] += int(connected)
        section = cross_section(local[shaft], _radial_frame(local[shaft], axis))
        report['items'].append(dict(
            shape=section['shape'], section_m=section['size_m'],
            x=float(seed[0] + origin[0]), y=float(seed[1] + origin[1]), height_m=height,
            radius_m=radius, fill=float(fill), clean=float(clean.mean()), connected=connected,
            points=int(len(shaft))))

    index = rows[np.flatnonzero(taken)]
    index = index[writable[index] & (after[index] != pole_class)]
    result = after.copy()
    result[index] = pole_class
    report.update(changed=int(len(index)), seconds=time.perf_counter() - started)
    progress(100, f'Poles: {report["poles"]} shafts, {len(index):,} points')
    return result, report
