"""Ground protection and building eligibility, shared by every building stage.

One function decides what may keep a building label. core.py calls it between
the building stages and once after the last of them, so a stage added later
cannot bypass it. It only ever takes labels back.

A new building point is refused when
* it lies on the terrain (height above the local ground TIN within an
  uncertainty that grows with slope and noise), or
* it is below the lowest height a building point can have, or
* its whole surface carries on into the neighbouring terrain without a drop.

The terrain reference is the lowest ground point per cell. Raised patches that
a drop separates from the surrounding ground (a roof the ground pass took) are
removed from it, so they cannot hide a building or distort heights.
"""
import os
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from . import threads

CELL_M = 1.0
ISLAND_M2 = 600.0      # largest raised patch treated as a mislabelled roof
STEP_M = 1.0           # drop that separates an island from the terrain
FLOOR_M = 1.0          # nothing lower than this above ground is a building
TILE_M = 400.0


def enabled():
    return os.environ.get('NAKSHA_PLUGIN_GROUND_GUARD', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _lowest_per_cell(xyz, rows, origin, size):
    ij = np.floor((xyz[rows, :2] - origin) / size).astype(np.int64)
    key = (ij[:, 0] << 32) + ij[:, 1]
    order = np.lexsort((xyz[rows, 2], key))
    first = order[np.r_[True, key[order][1:] != key[order][:-1]]]
    return rows[first], ij[first]


class Terrain:
    """Ground height and its uncertainty, built once from the current ground."""

    def __init__(self, xyz, ground_rows, surface_z, check_cancel=lambda: None):
        self.surface_z = surface_z          # core's TIN interpolation
        self.check_cancel = check_cancel
        origin = xyz[ground_rows, :2].min(axis=0)
        low, ij = _lowest_per_cell(xyz, ground_rows, origin, CELL_M)
        keep = self._without_islands(xyz[low, 2], ij)
        self.points = xyz[low[keep]]
        self.removed_cells = int(len(low) - keep.sum())
        self.tree = cKDTree(self.points[:, :2])
        # Slope from the neighbouring cell lows, noise from their scatter about it.
        k = min(9, len(self.points))
        _d, idx = self.tree.query(self.points[:, :2], k=k, workers=threads.count())
        near = self.points[idx.reshape(len(self.points), -1)]
        centred = near - near.mean(axis=1, keepdims=True)
        cov = np.einsum('nki,nkj->nij', centred, centred) / k
        values, vectors = np.linalg.eigh(cov)
        normal = vectors[:, :, 0]
        self.slope = np.clip(np.hypot(normal[:, 0], normal[:, 1])
                             / np.maximum(np.abs(normal[:, 2]), 0.2), 0.0, 3.0)
        self.noise = float(np.clip(np.median(np.sqrt(np.maximum(values[:, 0], 0.0))), 0.01, 0.15))

    @staticmethod
    def _without_islands(z, ij):
        shape = tuple(ij.max(axis=0) + 1)
        if shape[0] * shape[1] > 60_000_000:     # huge sparse extent: trust the lows
            return np.ones(len(z), bool)
        grid = np.full(shape, np.nan)
        grid[ij[:, 0], ij[:, 1]] = z
        index = np.full(shape, -1)
        index[ij[:, 0], ij[:, 1]] = np.arange(len(z))
        # Join neighbouring cells whose heights differ by less than a step.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        links = []
        for axis in (0, 1):
            for gap in (1, 2):
                a = index[:-gap, :] if axis == 0 else index[:, :-gap]
                b = index[gap:, :] if axis == 0 else index[:, gap:]
                both = (a >= 0) & (b >= 0)
                a, b = a[both], b[both]
                smooth = np.abs(z[a] - z[b]) < STEP_M * gap
                links.append(np.column_stack([a[smooth], b[smooth]]))
        links = np.vstack(links)
        graph = coo_matrix((np.ones(len(links), np.int8), (links[:, 0], links[:, 1])),
                           shape=(len(z),) * 2)
        count, label = connected_components(graph, directed=False)
        size = np.bincount(label, minlength=count)
        small = size * CELL_M * CELL_M <= ISLAND_M2
        if not small.any():
            return np.ones(len(z), bool)
        keep = ~small[label]
        if not keep.any():
            return np.ones(len(z), bool)
        # A small patch is an island only when it stands above the ground around it.
        big = np.flatnonzero(keep)
        near = cKDTree(ij[big]).query(ij, k=1, workers=threads.count())[1]
        raised = z - z[big[near]] > STEP_M
        return keep | ~raised

    def height(self, points):
        """(height above ground, tolerance) for each point."""
        ground = np.empty(len(points))
        for start in range(0, len(points), 1_000_000):
            self.check_cancel()
            part = points[start:start + 1_000_000]
            ground[start:start + len(part)] = self.surface_z(self.points, part[:, :2])
        distance, at = self.tree.query(points[:, :2], k=1, workers=threads.count())
        ground = np.where(np.isfinite(ground), ground, self.points[at, 2])
        tolerance = np.clip(3.0 * self.noise + 0.05 + 0.35 * self.slope[at]
                            + 0.02 * np.minimum(distance, 10.0), 0.15, 0.8)
        return points[:, 2] - ground, tolerance


def _terrain_connected(xyz, rows, candidate, cell=0.5):
    """Mask of candidate rows whose surface runs on into its surroundings."""
    refused = np.zeros(len(candidate), bool)
    if len(candidate) == 0:
        return refused
    origin = xyz[candidate, :2].min(axis=0) - 4.0
    plan = xyz[candidate, :2] - origin
    tile = np.floor(plan / TILE_M).astype(np.int64)
    everything = xyz[rows, :2] - origin
    for key in np.unique(tile, axis=0):
        mine = np.flatnonzero((tile == key).all(axis=1))
        low_corner = key * TILE_M - 3.0
        around = np.flatnonzero(((everything >= low_corner)
                                 & (everything < low_corner + TILE_M + 6.0)).all(axis=1))
        shape = (int((TILE_M + 6.0) / cell) + 2,) * 2
        ij = np.floor((everything[around] - low_corner) / cell).astype(np.int64)
        lowest = np.full(shape, np.inf)
        np.minimum.at(lowest, (ij[:, 0], ij[:, 1]), xyz[rows[around], 2])
        at = np.floor((plan[mine] - low_corner) / cell).astype(np.int64)
        roof = np.full(shape, np.inf)
        np.minimum.at(roof, (at[:, 0], at[:, 1]), xyz[candidate[mine], 2])
        label, count = ndimage.label(np.isfinite(roof), structure=np.ones((3, 3)))
        if not count:
            continue
        edge_total = np.zeros(count + 1)
        edge_joined = np.zeros(count + 1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):       # adjacent cells only
            other_label = np.roll(label, (dx, dy), axis=(0, 1))
            other_height = np.roll(roof, (dx, dy), axis=(0, 1))
            # Cells outside every candidate surface that sit next to one.
            outside = (label == 0) & (other_label > 0) & np.isfinite(lowest)
            owner = other_label[outside]
            joined = lowest[outside] >= other_height[outside] - 0.45
            edge_total += np.bincount(owner, minlength=count + 1)
            edge_joined += np.bincount(owner[joined], minlength=count + 1)
        terrain = edge_joined >= 0.5 * np.maximum(edge_total, 1)
        terrain[0] = False
        refused[mine] = terrain[label[at[:, 0], at[:, 1]]]
    return refused


def apply(xyz, before, after, *, building, ground_class, terrain, writable,
          correct_existing=False):
    """Return (classes, counts). Takes back building labels that are terrain.

    With `correct_existing`, points that were already building before this run
    and lie on the terrain become ground again.
    """
    started = time.perf_counter()
    counts = dict(refused_on_terrain=0, refused_low=0, refused_connected=0, corrected=0)
    new = np.flatnonzero((after == building) & (before != building))
    result = after
    if len(new):
        height, tolerance = terrain.height(xyz[new])
        on_ground = height <= tolerance
        too_low = ~on_ground & (height < FLOOR_M)
        rest = ~(on_ground | too_low)
        joined = np.zeros(len(new), bool)
        finite = np.flatnonzero(np.isfinite(xyz).all(axis=1))
        joined[rest] = _terrain_connected(xyz, finite, new[rest])
        refused = on_ground | too_low | joined
        if refused.any():
            result = after.copy()
            result[new[refused]] = before[new[refused]]
        counts.update(refused_on_terrain=int(on_ground.sum()), refused_low=int(too_low.sum()),
                      refused_connected=int(joined.sum()))
    if correct_existing:
        old = np.flatnonzero((before == building) & (result == building) & writable)
        if len(old):
            height, tolerance = terrain.height(xyz[old])
            back = old[np.abs(height) <= np.minimum(tolerance, 0.35)]
            if len(back):
                result = result.copy()
                result[back] = ground_class
                counts['corrected'] = int(len(back))
    counts['seconds'] = time.perf_counter() - started
    return result, counts
