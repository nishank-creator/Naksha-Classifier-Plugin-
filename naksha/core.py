"""Naksha vegetation and building classification.

The vegetation pass builds a ground surface TIN from the existing Ground class
points with a maximum triangle edge, then assigns source points whose height
above the ground TIN is inside the inclusive Min height .. Max height range.

The building pass takes candidate points from the selected From classes above
the ground TIN, fits local planar patches and applies footprint minimum area,
Z tolerance, the five Accept using thresholds (100/90/80/75/70) and optional
echo information.
"""
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import time
import numpy as np
from scipy.spatial import cKDTree, Delaunay, ConvexHull, QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .sgf import sgf_ground_mask
from .wires_poles import (WiresParams, PolesParams, classify_wires_pass,
                          classify_poles_pass)
from .refinement import refine_classification
from . import tower_refine
from . import ascr
from . import building_complete
from . import abfr
from . import lrgr
from . import ground_guard
from . import pole_refine
from . import threads


RULE_THRESHOLDS = {1: 100, 2: 90, 3: 80, 4: 75, 5: 70}
RULE_NAMES = {
    1: 'Very strict rules',
    2: 'Strict rules',
    3: 'Normal rules',
    4: 'Relaxed rules',
    5: 'Very relaxed rules',
}


_GPU_STATE = {'checked': False, 'device': None, 'used': False}


def _worker_count():
    """Number of CPU worker threads (80% of the machine by default)."""
    return threads.count()

def _gpu_device():
    """Return a CUDA torch device when PyTorch GPU is available, else None."""
    if os.environ.get('NAKSHA_PLUGIN_NO_GPU', '').strip().lower() in ('1', 'true', 'yes', 'on'):
        return None
    if not _GPU_STATE['checked']:
        _GPU_STATE['checked'] = True
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                _GPU_STATE['device'] = torch.device('cuda:0')
        except Exception:
            _GPU_STATE['device'] = None
    return _GPU_STATE['device']


def acceleration_label():
    """Short description of the used CPU/GPU backend for the status line."""
    workers = _worker_count()
    try:
        from .sgf import BACKEND as _sgf_backend
        if _sgf_backend.get('gpu'):
            return f'GPU CUDA (SGF) + {workers} CPU threads'
    except Exception:
        pass
    if _GPU_STATE.get('used'):
        return f'GPU CUDA + {workers} CPU threads'
    return f'CPU + {workers} CPU threads'


@dataclass(frozen=True)
class VegetationBand:
    """One height band: source height range -> destination class."""
    class_code: int
    min_height_m: float
    max_height_m: float

    def __post_init__(self):
        if int(self.class_code) < 0:
            raise ValueError('Vegetation class code cannot be negative.')
        if not np.isfinite([self.min_height_m, self.max_height_m]).all():
            raise ValueError('Vegetation height range must be finite.')
        if self.min_height_m >= self.max_height_m:
            raise ValueError('Min height must be below Max height.')


@dataclass(frozen=True)
class VegetationParams:
    max_triangle_m: float = 100.0
    bands: tuple = ()

    def __post_init__(self):
        if not np.isfinite(self.max_triangle_m) or self.max_triangle_m <= 0:
            raise ValueError('Max triangle must be finite and positive.')
        bands = tuple(self.bands)
        object.__setattr__(self, 'bands', bands)
        codes = [int(b.class_code) for b in bands]
        if len(set(codes)) != len(codes):
            raise ValueError('Vegetation band classes must be different.')


@dataclass(frozen=True)
class LowPointsParams:
    """Parameters for Low Points."""
    search_mode: str = 'groups'
    max_count: int = 6
    more_than_m: float = 0.50
    within_m: float = 5.0
    below_ground_reference: bool = False
    surface_relative: bool = False
    all_classes_as_context: bool = True

    def __post_init__(self):
        if self.search_mode not in ('groups', 'single'):
            raise ValueError('Low Points search mode must be groups or single.')
        if int(self.max_count) < 1:
            raise ValueError('Low Points max count must be at least 1.')
        if not np.isfinite([self.more_than_m, self.within_m]).all():
            raise ValueError('Low Points distances must be finite.')
        if self.more_than_m < 0 or self.within_m <= 0:
            raise ValueError('Low Points within radius must be positive.')


@dataclass(frozen=True)
class BelowSurfaceParams:
    """Parameters for Below Surface."""
    surface_type: str = 'planar'
    limit_m: float = 4.0
    z_tolerance_m: float = 0.10
    num_neighbors: int = 25
    iterative: bool = False
    max_iterations: int = 5

    def __post_init__(self):
        if self.surface_type not in ('planar', 'curved'):
            raise ValueError('Below Surface surface type must be planar or curved.')
        if not np.isfinite([self.limit_m, self.z_tolerance_m]).all():
            raise ValueError('Below Surface distances must be finite.')
        if self.limit_m < 0 or self.z_tolerance_m < 0:
            raise ValueError('Below Surface distances cannot be negative.')
        if int(self.num_neighbors) < 3:
            raise ValueError('Below Surface needs at least 3 neighbours.')
        if int(self.max_iterations) < 1:
            raise ValueError('Below Surface iterations must be at least 1.')


# Ground presets: an exact copy of the host's Ground dialog table
# (gui.lidar_classification_tools.GROUND_TERRAIN_PRESETS, real degrees). ground_presets()
# reads the host's own table when it can be imported, so the plugin never drifts from it.
def _preset(terrain, angle, dist, bld=60.0, reduce=True, edge=5.0, adaptive=False, label=''):
    return dict(max_building_size_m=bld, terrain_angle_deg=terrain, iteration_angle_deg=angle,
                iteration_distance_m=dist, reduce_angle_edge=reduce, edge_length_m=edge,
                stop_triangulation=False, stop_edge_length_m=2.0, adaptive_thresholds=adaptive)


GROUND_PRESETS = {
    'adaptive': _preset(88.0, 6.0, 1.40, adaptive=True),
    'flat_urban': _preset(88.0, 12.0, 0.50),
    'rolling': _preset(55.0, 15.0, 0.80),
    'hilly': _preset(70.0, 20.0, 0.80),
    'mountain': _preset(80.0, 25.0, 1.20),
    'naksha_standard': _preset(88.0, 30.0, 1.40),
    'enel_nt298_macro': _preset(88.0, 10.0, 1.40, reduce=False),
    'naksha_macro': _preset(88.0, 15.0, 1.40, bld=2.0, edge=2.0),
}
_HOST_PRESETS = {}


def ground_presets():
    """Presets as the host's Ground dialog defines them (embedded copy as fallback)."""
    if 'v' in _HOST_PRESETS:
        return _HOST_PRESETS['v']
    table = {k: dict(v) for k, v in GROUND_PRESETS.items()}
    try:
        from gui.lidar_classification_tools import GROUND_TERRAIN_PRESETS as host
        for key, v in host.items():
            suffix = key.split('_', 1)[-1]
            if suffix in ('standard', 'macro'):
                key = 'naksha_' + suffix
            table[key] = dict(
                max_building_size_m=float(v.get('max_building_size', 60.0)),
                terrain_angle_deg=float(v['terrain_angle']),
                iteration_angle_deg=float(v['iteration_angle']),
                iteration_distance_m=float(v['iteration_distance']),
                reduce_angle_edge=bool(v.get('reduce_angle_edge', True)),
                edge_length_m=float(v.get('edge_length_threshold', 5.0)),
                stop_triangulation=bool(v.get('stop_triangulation', False)),
                stop_edge_length_m=float(v.get('stop_edge_length', 2.0)),
                adaptive_thresholds=False)
    except Exception:
        pass
    _HOST_PRESETS['v'] = table
    return table


GROUND_SEED_METHODS = ('aerial_low_ground', 'lowest_only', 'ground_only')
GROUND_METHODS = ('sgf', 'progressive_tin')
SGF_TERRAINS = ('automatic', 'flat', 'urban', 'rolling', 'mountainous', 'forest', 'mixed')
SGF_MODES = ('fast', 'balanced', 'high_accuracy')


@dataclass(frozen=True)
class GroundParams:
    """Parameters for Ground.

    Covers Initial points, Max building size, Terrain angle, Iteration angle,
    Iteration distance, edge reduction, stop edge, distance rating, upward-only
    and the progressive densification options.
    """
    seed_method: str = 'aerial_low_ground'
    max_building_size_m: float = 2.0
    terrain_angle_deg: float = 88.0
    iteration_angle_deg: float = 15.0
    iteration_distance_m: float = 1.40
    reduce_angle_edge: bool = True
    edge_length_m: float = 2.0
    stop_triangulation: bool = False
    stop_edge_length_m: float = 2.0
    use_distance_as_rating: bool = False
    distance_weight: float = 50.0
    add_only_upward: bool = False
    adaptive_thresholds: bool = False
    fast_tin: bool = True
    naksha_compatible_densification: bool = True
    complete_ground_from_final_tin: bool = True
    forest_filter: bool = False
    naksha_strict: bool = False
    # Ground method: 'sgf' = Semi-Global Filtering (Hu et al. 2015, default),
    # 'progressive_tin' = progressive TIN densification.
    method: str = 'sgf'
    sgf_accuracy_m: float = 0.5        # desired DTM accuracy Da (manual/override)
    sgf_cell_m: float = 0.0            # grid cell size, 0 = automatic
    sgf_coarse_unit_m: float = 5.0     # unit height of the first (coarse) pass
    sgf_max_slope_deg: float = 45.0    # steepest slope treated as smooth terrain
    sgf_island_size_m: float = 60.0    # largest roof/terrace island rejected (0 height = off)
    sgf_island_height_m: float = 2.5   # island must rise this much above its surroundings
    # Adaptive Auto-Tuned SGF (AA-SGF).  sgf_auto=True uses terrain selection,
    # automatic parameters and adaptive coarse-to-fine cells; sgf_auto=False
    # keeps the earlier fixed manual SGF behaviour with the fields above.
    sgf_auto: bool = True
    sgf_terrain: str = 'automatic'
    sgf_mode: str = 'balanced'
    sgf_override_accuracy: bool = False
    sgf_override_cell: bool = False
    sgf_override_coarse_unit: bool = False
    sgf_override_max_slope: bool = False
    sgf_override_island_size: bool = False
    sgf_override_island_height: bool = False
    # After either method, also take candidates lying no more than this above the
    # finished ground surface, so no unclassified specks remain. 0 = off.
    gap_fill_m: float = 0.0

    def __post_init__(self):
        if self.method not in GROUND_METHODS:
            raise ValueError('Ground method must be sgf or progressive_tin.')
        if self.sgf_terrain not in SGF_TERRAINS:
            raise ValueError('SGF terrain must be automatic, flat, urban, rolling, '
                             'mountainous, forest or mixed.')
        if self.sgf_mode not in SGF_MODES:
            raise ValueError('SGF processing mode must be fast, balanced or high_accuracy.')
        for name in ('sgf_accuracy_m', 'sgf_coarse_unit_m'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError('SGF parameter must be positive: ' + name)
        if not np.isfinite(self.sgf_island_size_m) or self.sgf_island_size_m <= 0 \
                or not np.isfinite(self.sgf_island_height_m) or self.sgf_island_height_m < 0:
            raise ValueError('SGF island size must be positive and island height not negative.')
        if not np.isfinite(self.sgf_cell_m) or self.sgf_cell_m < 0:
            raise ValueError('SGF cell size must be 0 (auto) or positive.')
        if not np.isfinite(self.sgf_max_slope_deg) or not 1 <= self.sgf_max_slope_deg < 90:
            raise ValueError('SGF max slope must be between 1 and 90 degrees.')
        if self.seed_method not in GROUND_SEED_METHODS:
            raise ValueError('Ground initial points must be aerial_low_ground, '
                             'lowest_only or ground_only.')
        for name in ('max_building_size_m', 'edge_length_m', 'iteration_distance_m',
                     'stop_edge_length_m', 'distance_weight'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError('Ground parameter must be finite and not negative: ' + name)
        for name in ('max_building_size_m', 'edge_length_m'):
            if getattr(self, name) <= 0:
                raise ValueError('Ground parameter must be positive: ' + name)
        for name in ('terrain_angle_deg', 'iteration_angle_deg'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or value > 90:
                raise ValueError('Ground angle must be between 0 and 90 degrees: ' + name)


@dataclass(frozen=True)
class BuildingParams:
    rule: int = 3
    min_area_m2: float = 20.0
    z_tolerance_m: float = 0.20
    use_echo: bool = False
    max_roof_slope_deg: float = 70.0
    cell_size_m: float = 3.0
    min_height_above_ground_m: float = 0.75

    def __post_init__(self):
        if self.rule not in RULE_THRESHOLDS:
            raise ValueError('Building rule must be 1..5.')
        for name in ('min_area_m2', 'z_tolerance_m', 'max_roof_slope_deg',
                     'cell_size_m', 'min_height_above_ground_m'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError('Building parameter must be finite and positive: ' + name)
        if self.max_roof_slope_deg >= 90:
            raise ValueError('Maximum roof slope must be below 90 degrees.')


@dataclass(frozen=True)
class ClassifyOptions:
    ground: int
    building: int
    sources: tuple
    vegetation_params: VegetationParams = VegetationParams()
    building_params: BuildingParams = BuildingParams()
    classify_vegetation: bool = True
    classify_buildings: bool = True
    classify_ground: bool = False
    ground_params: GroundParams = GroundParams()


def _unique_xy(points):
    if len(points) < 2:
        return points
    _, index = np.unique(points[:, :2], axis=0, return_index=True)
    return points[np.sort(index)]


def _thin_ground_gpu(pts, max_points):
    """GPU copy of the cell-average thinning. Returns None on any failure."""
    device = _gpu_device()
    if device is None:
        return None
    torch = None
    try:
        import torch
        pts_t = torch.as_tensor(pts, dtype=torch.float64, device=device)
        origin = pts_t[:, :2].min(dim=0).values
        span = pts_t[:, :2] - origin
        width = span[:, 0].max().clamp(min=1e-6)
        height = span[:, 1].max().clamp(min=1e-6)
        cell = torch.sqrt(width * height / float(max_points)).clamp(min=0.25)
        for _ in range(40):
            cx = torch.floor(span[:, 0] / cell).to(torch.int64)
            cy = torch.floor(span[:, 1] / cell).to(torch.int64)
            stride = int(cy.max().item()) + 1
            keys = cx * stride + cy
            uniq, inv = torch.unique(keys, return_inverse=True)
            count = int(uniq.numel())
            if count <= max_points:
                counts = torch.bincount(inv, minlength=count).clamp(min=1).to(torch.float64)
                xs = torch.bincount(inv, weights=pts_t[:, 0], minlength=count) / counts
                ys = torch.bincount(inv, weights=pts_t[:, 1], minlength=count) / counts
                zs = torch.bincount(inv, weights=pts_t[:, 2], minlength=count) / counts
                out = torch.stack([xs, ys, zs], dim=1).detach().cpu().numpy()
                del pts_t, span, xs, ys, zs
                _GPU_STATE['used'] = True
                return out
            cell = cell * 1.5
    except Exception:
        try:
            if torch is not None:
                torch.cuda.empty_cache()
        except Exception:
            pass
    return None


def _ground_reference_points(ground_xyz, max_points=600_000):
    """Reduce very large ground sets to cell-averaged surface points.

    A TIN with tens of millions of points is slow and uses too much memory.
    Averaging the ground points in each cell keeps the surface height and makes
    building/vegetation height checks fast.  Small clouds are not changed.
    """
    pts = np.asarray(ground_xyz, dtype=float)
    finite = np.isfinite(pts).all(axis=1)
    if not np.all(finite):
        pts = pts[finite]
    if len(pts) <= max_points:
        return pts
    origin = pts[:, :2].min(axis=0)
    span = pts[:, :2] - origin
    width = max(float(np.ptp(span[:, 0])), 1e-6)
    height = max(float(np.ptp(span[:, 1])), 1e-6)
    cell = max(np.sqrt(width * height / float(max_points)), 0.25)
    for _ in range(40):
        cx = np.floor(span[:, 0] / cell).astype(np.int64)
        cy = np.floor(span[:, 1] / cell).astype(np.int64)
        stride = int(cy.max()) + 1
        keys = cx * stride + cy
        _, inverse = np.unique(keys, return_inverse=True)
        inverse = np.asarray(inverse, dtype=np.int64).reshape(-1)
        count = int(inverse.max()) + 1 if len(inverse) else 0
        if count <= max_points:
            counts = np.bincount(inverse, minlength=count)
            xs = np.bincount(inverse, weights=pts[:, 0], minlength=count) / counts
            ys = np.bincount(inverse, weights=pts[:, 1], minlength=count) / counts
            zs = np.bincount(inverse, weights=pts[:, 2], minlength=count) / counts
            return np.column_stack([xs, ys, zs])
        cell *= 1.5
    return pts


def _walk_order(xy):
    """Serpentine strip order: consecutive points are spatial neighbours."""
    xy = np.asarray(xy, dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    if len(xy) < 3 or not finite.any():
        return np.arange(len(xy))
    low = xy[finite].min(axis=0)
    span = xy[finite].max(axis=0) - low
    width = max(float(np.sqrt(span[0] * span[1] / len(xy))) * 4.0, 1e-3)
    strip = np.floor(np.where(finite, xy[:, 0] - low[0], 0.0) / width).astype(np.int64)
    y = np.where(strip % 2, -xy[:, 1], xy[:, 1])
    from . import native_kernels
    order = native_kernels.strip_order(strip, np.where(np.isnan(y), np.inf, y))
    return np.lexsort((y, strip)) if order is None else order


from threading import local as _thread_local
_surfaces = _thread_local()


def _tin_cache():
    if not hasattr(_surfaces, "cache"):
        _surfaces.cache = {}
    return _surfaces.cache


def _shared_tin(base_xy):
    """Delaunay of ``base_xy``, reused while the ground points are unchanged."""
    key = (base_xy.shape, hashlib.blake2b(np.ascontiguousarray(base_xy).data, digest_size=16).digest())
    tin = _tin_cache().get(key)
    if tin is None:
        try:
            tin = Delaunay(base_xy)
        except QhullError:
            return None
        _tin_cache().clear()          # one surface only: bounded memory
        _tin_cache()[key] = tin
    return tin


def _ground_surface_z(ground_xyz, query_xy, max_edge_m=None, check_cancel=lambda: None, direct=False):
    """Interpolate the ground class TIN at query XY positions.

    Returns NaN where the query point is outside the TIN or inside a triangle
    whose longest edge is longer than max_edge_m.

    One triangulation is built and kept for the next call with the same ground
    points.  Lookups are made in spatial order, because each search walks from
    the previous triangle, and results are returned in the caller's order.
    """
    query_xy = np.asarray(query_xy, dtype=float)
    out = np.full(len(query_xy), np.nan, dtype=float)
    if len(ground_xyz) < 3 or not len(query_xy):
        return out
    ref = _unique_xy(np.asarray(ground_xyz, dtype=float))
    if len(ref) < 3:
        return out
    origin = ref[0, :2]
    base_xy = ref[:, :2] - origin

    def query_with(tin, rows):
        xy = query_xy[rows] - origin
        chunk_out = np.full(len(rows), np.nan, dtype=float)
        simplex = tin.find_simplex(xy)
        inside = np.flatnonzero(simplex >= 0)
        if not len(inside):
            return chunk_out
        s = simplex[inside]
        vertices = ref[tin.simplices[s]]
        if max_edge_m is not None:
            edges = np.maximum.reduce([
                np.linalg.norm(vertices[:, i, :2] - vertices[:, j, :2], axis=1)
                for i, j in ((0, 1), (1, 2), (2, 0))
            ])
            supported = edges <= max_edge_m
        else:
            supported = np.ones(len(s), dtype=bool)
        if np.any(supported):
            bary = np.einsum('nij,nj->ni', tin.transform[s, :2],
                             xy[inside] - tin.transform[s, 2])
            weights = np.c_[bary, 1.0 - bary.sum(axis=1)]
            z = np.sum(weights * vertices[:, :, 2], axis=1)
            chunk_out[inside[supported]] = z[supported]
        return chunk_out

    tin = _shared_tin(base_xy)
    if tin is None:
        return out
    if direct and njit is not None and max_edge_m is None and len(query_xy) >= 20000:
        # Avoid materializing every inverse matrix just to test wire height.
        # Same Delaunay faces, spatially seeded walks in bounded chunks.
        incident = np.full(len(base_xy), -2, dtype=np.int32)
        ids = np.arange(len(tin.simplices), dtype=np.int32)
        for col in range(3):
            incident[tin.simplices[:, col]] = ids
        valid = np.flatnonzero(incident >= 0)
        tree = cKDTree(base_xy[valid])
        for start in range(0, len(query_xy), 200000):
            check_cancel()
            q = query_xy[start:start+200000] - origin
            nearest = tree.query(q, workers=threads.count())[1]
            faces = incident[valid[nearest]]
            _walk_triangles(tin.points, tin.simplices, tin.neighbors, q, faces, 100*np.finfo(float).eps)
            rows = np.flatnonzero(faces >= 0)
            ia, ib, ic = tin.simplices[faces[rows]].T
            a = base_xy[ia]
            bx, by = (base_xy[ib] - a).T
            cx, cy = (base_xy[ic] - a).T
            dx, dy = (q[rows] - a).T
            det = bx*cy - by*cx
            u = (dx*cy - dy*cx)/det
            v = (bx*dy - by*dx)/det
            inside = np.minimum(np.minimum(u, v), 1-u-v) >= -100*np.finfo(float).eps
            height = (1-u-v)*ref[ia,2] + u*ref[ib,2] + v*ref[ic,2]
            out[start+rows[inside]] = height[inside]
            retry = np.flatnonzero(faces == -2) + start
            if len(retry):
                out[retry] = query_with(tin, retry)
        return out
    _parallel_transforms(tin)
    order = _walk_order(query_xy)
    total = len(query_xy)
    for start in range(0, total, 200_000):
        check_cancel()
        rows = order[start:start + 200_000]
        out[rows] = query_with(tin, rows)
    return out


def classify_vegetation(xyz, before, ground, sources, params, *,
                        writable, check_cancel, progress, building=None):
    """Classify vegetation bands by height above ground.

    The ground surface is a TIN built from the existing Ground class points.
    A triangle is used only when its longest XY edge is at most Max triangle.
    Bands are applied in order. For each band, a remaining source point is
    assigned to the band class when
    Min height <= point Z - ground TIN Z <= Max height (inclusive).
    """
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    after = before.copy()
    finite = np.isfinite(xyz).all(axis=1)
    bands = tuple(params.bands)
    if not bands:
        raise ValueError('Choose at least one vegetation class and height range.')
    destinations = {int(b.class_code) for b in bands}
    report = dict(changed=0, candidates=0, ground_points=0,
                  bands=[dict(class_code=int(b.class_code), changed=0) for b in bands])
    ground_mask = finite & (before == int(ground))
    report['ground_points'] = int(ground_mask.sum())
    if report['ground_points'] < 3:
        raise ValueError('No sufficient points in the selected Ground class. '
                         'Use a cloud that already has Ground points, or choose the correct Ground class.')
    source_classes = set(map(int, sources)) - {int(ground)} - destinations
    candidate_mask = (finite & writable & np.isin(before, list(source_classes))
                      & (before != int(ground)) & ~np.isin(before, list(destinations)))
    candidate_indices = np.flatnonzero(candidate_mask)
    report['candidates'] = int(len(candidate_indices))
    if not len(candidate_indices):
        return after, report

    progress(70, 'Building ground surface TIN for vegetation heights')
    ground_ref = _ground_reference_points(xyz[ground_mask])
    # Use integer internal units (1/1000 m) for the height test.
    ground_ref = ground_ref.copy()
    ground_ref[:, 2] = np.rint(ground_ref[:, 2] * 1000.0) / 1000.0
    query_xy = xyz[candidate_indices, :2]
    ground_z = _ground_surface_z(ground_ref, query_xy,
                                 max_edge_m=float(params.max_triangle_m),
                                 check_cancel=check_cancel)
    if not np.any(np.isfinite(ground_z)):
        raise ValueError('The Ground class TIN does not cover the source points. '
                         'Increase Max triangle or check the Ground class.')
    valid_ground = np.isfinite(ground_z)
    point_z_mm = np.rint(xyz[candidate_indices, 2] * 1000.0).astype(np.int64)
    ground_z_mm = np.zeros(len(candidate_indices), dtype=np.int64)
    ground_z_mm[valid_ground] = np.rint(ground_z[valid_ground] * 1000.0).astype(np.int64)
    dz_mm = point_z_mm - ground_z_mm
    total = 0
    for band_index, band in enumerate(bands):
        check_cancel()
        remaining = np.isin(after[candidate_indices], list(source_classes))
        min_mm = int(round(band.min_height_m * 1000.0))
        max_mm = int(round(band.max_height_m * 1000.0))
        inside = remaining & valid_ground & (dz_mm >= min_mm) & (dz_mm <= max_mm)
        accepted = candidate_indices[inside]
        if len(accepted):
            after[accepted] = int(band.class_code)
            report['bands'][band_index]['changed'] = int(len(accepted))
            total += len(accepted)
        progress(70 + 25 * (band_index + 1) / len(bands),
                 f'Vegetation band {band_index + 1}/{len(bands)}: {total:,} points')
    report['changed'] = int(total)
    # Roof / planar-structure rejection (the band algorithm above is unchanged). A failure
    # keeps the band result; only points this run assigned can be restored.
    try:
        from . import vegetation_refine
        if vegetation_refine.enabled() and total:
            progress(96, 'Refining vegetation against building surfaces')
            dz_m = np.where(valid_ground, dz_mm / 1000.0, np.nan)
            refined, vinfo = vegetation_refine.refine_vegetation(
                xyz, before, after, candidate_indices, dz_m, destinations, building=building,
                check_cancel=check_cancel, progress=lambda p, t: None)
            if vinfo.get('veg_refine_applied') and vinfo.get('veg_refine_removed'):
                after = refined
                total = 0
                for band_index, band in enumerate(bands):
                    n_b = int(np.count_nonzero((after == int(band.class_code)) & (before != int(band.class_code))))
                    report['bands'][band_index]['changed'] = n_b
                    total += n_b
                report['changed'] = int(total)
            report.update(vinfo)
    except Exception as exc:
        report['veg_refine_error'] = f'{type(exc).__name__}: {exc}'
    return after, report


def _fit_plane(points, tolerance):
    """Fit a plane and return mean, normal, inlier mask, rms and planarity."""
    if len(points) < 3:
        return None
    mean = points.mean(axis=0)
    centered = points - mean
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    if abs(normal[2]) < 1e-6:
        return None
    inlier_mask = np.ones(len(points), dtype=bool)
    limit = max(2.0 * tolerance, 0.05)
    for _ in range(2):
        residual = (points - mean) @ normal
        keep = np.abs(residual) <= limit
        if keep.sum() < max(3, int(0.5 * len(points))):
            break
        if keep.sum() == len(points):
            break
        points_in = points[keep]
        mean = points_in.mean(axis=0)
        centered = points_in - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
    residual = (points - mean) @ normal
    inlier_mask = np.abs(residual) <= max(tolerance, 1e-9)
    if inlier_mask.sum() < 3:
        return None
    inliers = points[inlier_mask]
    mean = inliers.mean(axis=0)
    centered = inliers - mean
    cov = (centered.T @ centered) / len(inliers)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]
    if normal[2] < 0:
        normal = -normal
    if abs(normal[2]) < 1e-6:
        return None
    rms = float(np.sqrt(max(eigvals[0], 0.0)))
    # Flatness of the patch.  Do not divide by the largest eigenvalue:
    # a long rectangular roof is still planar even when it is narrow.
    planarity = float((eigvals[1] - eigvals[0]) / max(eigvals[1], 1e-12))
    return dict(mean=mean, normal=normal, inlier_mask=inlier_mask,
                rms=rms, planarity=planarity)


def _cell_plane_stats(points_local, origin, cell_size, cells, inverse, counts):
    """Cell centroids, plane normals and flatness scores."""
    n_cells = len(cells)
    sx = np.bincount(inverse, weights=points_local[:, 0], minlength=n_cells) / counts
    sy = np.bincount(inverse, weights=points_local[:, 1], minlength=n_cells) / counts
    sz = np.bincount(inverse, weights=points_local[:, 2], minlength=n_cells) / counts
    dx = points_local[:, 0] - sx[inverse]
    dy = points_local[:, 1] - sy[inverse]
    dz = points_local[:, 2] - sz[inverse]
    cxx = np.bincount(inverse, weights=dx * dx, minlength=n_cells) / counts
    cyy = np.bincount(inverse, weights=dy * dy, minlength=n_cells) / counts
    czz = np.bincount(inverse, weights=dz * dz, minlength=n_cells) / counts
    cxy = np.bincount(inverse, weights=dx * dy, minlength=n_cells) / counts
    cxz = np.bincount(inverse, weights=dx * dz, minlength=n_cells) / counts
    cyz = np.bincount(inverse, weights=dy * dz, minlength=n_cells) / counts
    cov = np.empty((n_cells, 3, 3), dtype=float)
    cov[:, 0, 0] = cxx; cov[:, 1, 1] = cyy; cov[:, 2, 2] = czz
    cov[:, 0, 1] = cov[:, 1, 0] = cxy
    cov[:, 0, 2] = cov[:, 2, 0] = cxz
    cov[:, 1, 2] = cov[:, 2, 1] = cyz
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]
    flip = normals[:, 2] < 0
    normals[flip] *= -1.0
    nz = np.clip(np.abs(normals[:, 2]), 0.0, 1.0)
    slopes = np.arccos(nz)
    rms_cell = np.sqrt(np.maximum(eigvals[:, 0], 0.0))
    # Cell flatness (lambda2 - lambda3) / lambda2: independent of cell shape.
    planarity_cell = (eigvals[:, 1] - eigvals[:, 0]) / np.maximum(eigvals[:, 1], 1e-12)
    return sx, sy, sz, normals, nz, slopes, rms_cell, planarity_cell


def _detect_planes(points_local, params, check_cancel, echo_single=None):
    """Find planar roof patches on candidate points using a local cell grid."""
    cell_size = float(params.cell_size_m)
    tolerance = float(params.z_tolerance_m)
    max_slope = np.radians(params.max_roof_slope_deg)
    origin = points_local[:, :2].min(axis=0)
    rel = (points_local[:, :2] - origin) / cell_size
    cell_x = np.floor(rel[:, 0]).astype(np.int64)
    cell_y = np.floor(rel[:, 1]).astype(np.int64)
    cell_xy = np.column_stack([cell_x, cell_y])
    stride = int(cell_y.max()) + 1 if len(cell_y) else 1
    keys = cell_x * stride + cell_y
    uniq_keys, inverse = np.unique(keys, return_inverse=True)
    inverse = np.asarray(inverse, dtype=np.int64).reshape(-1)
    cells = np.column_stack([uniq_keys // stride, uniq_keys % stride])
    n_cells = len(cells)
    counts = np.bincount(inverse, minlength=n_cells)
    sx, sy, sz, normals, nz, slopes, rms_cell, planarity_cell = _cell_plane_stats(
        points_local, origin, cell_size, cells, inverse, counts)
    seed = ((counts >= 3) & (planarity_cell >= 0.50)
            & (rms_cell <= max(2.0 * tolerance, 0.05))
            & (slopes <= max_slope + 1e-9) & (nz > 1e-6))
    seed_index = np.flatnonzero(seed)
    if not len(seed_index):
        return []
    stride = int(cells[:, 1].max()) + 3
    cell_keys = cells[:, 0] * stride + cells[:, 1]
    seed_keys = cell_keys[seed_index]
    normals_s = normals[seed_index]
    mx = sx[seed_index]; my = sy[seed_index]; mz = sz[seed_index]
    nzs = np.maximum(nz[seed_index], 1e-9)
    normal_cos = np.cos(np.radians(25.0))
    gap_limit = max(2.0 * tolerance, 0.10)
    sources = []
    targets = []
    for ax, ay in ((1, 0), (0, 1), (1, 1), (1, -1)):
        target_keys = seed_keys + ax * stride + ay
        pos = np.searchsorted(seed_keys, target_keys)
        valid = (pos < len(seed_keys))
        valid_index = np.flatnonzero(valid)
        if not len(valid_index):
            continue
        pos_valid = pos[valid_index]
        matches = seed_keys[pos_valid] == target_keys[valid_index]
        if not np.any(matches):
            continue
        i = valid_index[matches]
        j = pos_valid[matches]
        dot = np.sum(normals_s[i] * normals_s[j], axis=1)
        compatible = dot >= normal_cos
        mid_x = 0.5 * (mx[i] + mx[j])
        mid_y = 0.5 * (my[i] + my[j])
        zi = mz[i] - (normals_s[i, 0] * (mid_x - mx[i]) + normals_s[i, 1] * (mid_y - my[i])) / nzs[i]
        zj = mz[j] - (normals_s[j, 0] * (mid_x - mx[j]) + normals_s[j, 1] * (mid_y - my[j])) / nzs[j]
        compatible &= np.abs(zi - zj) <= gap_limit
        if np.any(compatible):
            sources.append(i[compatible])
            targets.append(j[compatible])
    m = len(seed_index)
    if sources:
        src = np.concatenate(sources)
        dst = np.concatenate(targets)
        graph = coo_matrix((np.ones(len(src), dtype=np.uint8), (src, dst)),
                           shape=(m, m)).tocsr()
        n_components, labels = connected_components(graph, directed=False)
    else:
        n_components, labels = 1, np.zeros(m, dtype=np.int64)
    cell_label = np.full(n_cells, -1, dtype=np.int64)
    cell_label[seed_index] = labels
    point_comp = cell_label[inverse]
    valid_points = np.flatnonzero(point_comp >= 0)
    if not len(valid_points):
        return []
    order = valid_points[np.argsort(point_comp[valid_points], kind='stable')]
    sorted_labels = point_comp[order]
    bounds = np.searchsorted(sorted_labels, np.arange(n_components + 1))
    threshold = RULE_THRESHOLDS[int(params.rule)]

    jobs = []
    for comp in range(n_components):
        start, stop = int(bounds[comp]), int(bounds[comp + 1])
        if stop - start >= 3:
            jobs.append((comp, order[start:stop]))

    def fit_job(job):
        check_cancel()
        comp, local_indices = job
        return comp, local_indices, _fit_plane(points_local[local_indices], tolerance)

    workers = _worker_count()
    if len(jobs) >= 8 and workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            fits = list(pool.map(fit_job, jobs))
    else:
        fits = [fit_job(job) for job in jobs]

    planes = []
    for comp, local_indices, fit in fits:
        check_cancel()
        if fit is None:
            continue
        normal = fit['normal']
        slope = float(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0)))
        if slope > max_slope + 1e-9:
            continue
        inlier_mask = fit['inlier_mask']
        if inlier_mask.sum() < 3:
            continue
        pts = points_local[local_indices]
        xy_unique = np.unique(pts[:, :2], axis=0)
        if len(xy_unique) >= 3:
            try:
                area = float(ConvexHull(xy_unique).volume)
            except QhullError:
                area = float(len(np.unique(cell_xy[local_indices], axis=0)) * cell_size * cell_size)
        else:
            area = float(len(np.unique(cell_xy[local_indices], axis=0)) * cell_size * cell_size)
        if area + 1e-9 < params.min_area_m2:
            continue
        inlier_fraction = float(inlier_mask.mean())
        fit_quality = float(np.clip(1.0 - fit['rms'] / max(2.0 * tolerance, 1e-9), 0.0, 1.0))
        score = 100.0 * min(inlier_fraction, fit_quality, fit['planarity'])
        if params.use_echo and echo_single is not None:
            single = echo_single[local_indices][inlier_mask]
            if len(single):
                score = min(score, 100.0 * float(single.mean()))
        if score + 1e-9 < threshold:
            continue
        planes.append(dict(
            mean=fit['mean'], normal=normal, area=area, score=score,
            rms=fit['rms'], planarity=fit['planarity'],
            inlier_fraction=inlier_fraction,
            inlier_indices=local_indices[inlier_mask],
        ))
    return planes


def classify_buildings(xyz, before, ground, building, sources, params, *, writable,
                       check_cancel, progress, return_number=None,
                       number_of_returns=None, _joint_rows=None):
    """Classify planar building roofs."""
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    after = before.copy()
    finite = np.isfinite(xyz).all(axis=1)
    report = dict(changed=0, planes=0, candidates=0, ground_points=0,
                  scan_cell_size_m=float(params.cell_size_m))
    source_classes = set(map(int, sources)) - {int(ground), int(building)}
    ground_mask = finite & (before == int(ground))
    report['ground_points'] = int(ground_mask.sum())
    if report['ground_points'] < 3:
        raise ValueError('No sufficient points in the selected Ground class. '
                         'Use a cloud that already has Ground points, or choose the correct Ground class.')
    candidate_mask = (finite & writable & np.isin(before, list(source_classes))
                      & (before != int(ground)) & (before != int(building)))
    if not np.any(candidate_mask):
        return after, report
    progress(66, 'Building a ground reference for roof heights')
    ground_ref = _ground_reference_points(xyz[ground_mask])
    ground_z = _ground_surface_z(ground_ref, xyz[:, :2], check_cancel=check_cancel)
    valid_ground = np.isfinite(ground_z)
    point_z_mm = np.rint(xyz[:, 2] * 1000.0).astype(np.int64)
    ground_z_mm = np.zeros(len(xyz), dtype=np.int64)
    ground_z_mm[valid_ground] = np.rint(ground_z[valid_ground] * 1000.0).astype(np.int64)
    min_height_mm = int(round(params.min_height_above_ground_m * 1000.0))
    height_ok = valid_ground & ((point_z_mm - ground_z_mm) >= min_height_mm)
    candidate_mask &= height_ok
    candidate_indices = np.flatnonzero(candidate_mask)
    report['candidates'] = int(len(candidate_indices))
    # The selected point count must be >= 5.
    if len(candidate_indices) < 5:
        return after, report

    echo_single = None
    if params.use_echo and return_number is not None and number_of_returns is not None:
        rn = np.asarray(return_number)
        nr = np.asarray(number_of_returns)
        if len(rn) == len(before) and len(nr) == len(before):
            echo_single = (rn == nr) & (nr > 0)

    points = xyz[candidate_indices]
    progress(70, 'Searching for planar roof patches')
    planes = _detect_planes(points, params, check_cancel,
                            None if echo_single is None else echo_single[candidate_indices])
    if not planes and abs(params.cell_size_m - 3.0) < 1e-9:
        # Candidate scales include 1.5 and 3.0 m.
        # Retry dense small roofs with the finer 1.5 m scale.
        finer = BuildingParams(**{**params.__dict__, 'cell_size_m': 1.5})
        planes = _detect_planes(points, finer, check_cancel,
                                None if echo_single is None else echo_single[candidate_indices])
        report['scan_cell_size_m'] = 1.5
    from . import joint_roof
    joint = os.environ.get('NAKSHA_PLUGIN_JOINT_ROOF', '1') != '0'
    extra_start = time.perf_counter()
    original_planes = len(planes)
    if joint:
        extra = joint_roof.missed_planes(points, params, _detect_planes, check_cancel,
                                         None if echo_single is None else echo_single[candidate_indices])
        report['supplemental_planes'] = len(extra)
        planes = planes + extra
    search_time = time.perf_counter()-extra_start
    if not planes:
        return after, report
    check_cancel()
    report['planes'] = len(planes)
    # Assign candidate points that fit an accepted plane near its inliers.
    plane_points = np.stack([p['mean'] for p in planes])
    plane_normals = np.stack([p['normal'] for p in planes])
    inlier_global = np.concatenate([
        candidate_indices[p['inlier_indices']] for p in planes
    ])
    plane_ids = np.concatenate([
        np.full(len(p['inlier_indices']), i, dtype=np.int64)
        for i, p in enumerate(planes)
    ])
    assign_radius = max(1.5, 1.25 * float(report['scan_cell_size_m']))
    split = sum(len(p['inlier_indices']) for p in planes[:original_planes])
    distance = nearest = None
    # Original inliers retain their independent nearest-plane assignment.
    # A new patch must never steal the match from an accepted roof facet.
    for lo, hi, radius in ((0, split, assign_radius),
                            (split, len(inlier_global), min(.38, params.cell_size_m*.18))):
        if lo == hi:
            continue
        check_cancel()
        index = cKDTree(xyz[inlier_global[lo:hi]])
        dist, near = index.query(points, workers=threads.count(),
                                 distance_upper_bound=max(2.5, radius)+1e-8)
        near += lo
        selected = np.flatnonzero(dist <= radius)
        plane = plane_ids[near[selected]]
        q = points[selected]
        residual = np.abs(np.einsum('ij,ij->i', q - plane_points[plane], plane_normals[plane]))
        accepted = candidate_indices[selected[residual <= max(params.z_tolerance_m, .05)+1e-9]]
        after[accepted] = int(building)
        if distance is None:
            distance, nearest = dist, near
        else:
            closer = dist < distance
            nearest[closer], distance[closer] = near[closer], dist[closer]
        del index, near, dist
    report['changed'] = int(np.count_nonzero(after[candidate_indices] == int(building)))
    # Automatic outline refinement of this run's building points (sparse occupancy,
    # RANSAC+TLS lines, dominant-orientation regularisation, 3-D boundary validation).
    # The pass above is unchanged; a failure here keeps its result as it is.
    try:
        from . import building_refine
        if building_refine.enabled() and report['changed']:
            progress(88, 'Refining building outlines')
            plane_info = [dict(mean=p['mean'], normal=p['normal'],
                               global_idx=candidate_indices[p['inlier_indices']]) for p in planes]
            refined, rinfo = building_refine.refine_buildings(
                xyz, before, after, int(building), candidate_indices, plane_info,
                max(params.z_tolerance_m, 0.05), check_cancel=check_cancel, progress=progress)
            if rinfo.get('refine_applied'):
                after = refined
                report['changed'] = int(np.count_nonzero((after == int(building)) & (before != int(building))))
            report.update(rinfo)
    except Exception as exc:  # never lose the classification because of the refinement
        report['refine_error'] = f'{type(exc).__name__}: {exc}'
    if joint:
        progress(96, 'Checking roof and vegetation geometry')
        added, released, info = joint_roof.evidence(
            points, candidate_indices, planes, plane_ids, nearest, distance, after,
            int(building), params.z_tolerance_m, check_cancel)
        after[released] = before[released]
        if _joint_rows is None:
            after[added] = int(building)
        else:
            _joint_rows.append(added)
        info.update(search_seconds=search_time, supplemental_planes=report['supplemental_planes'])
        report['joint_roof'] = info
        report['changed'] = int(np.count_nonzero(after[candidate_indices] == int(building)))
    return after, report


# ---------------------------------------------------------------------------
# Ground: progressive TIN densification from the dialog values.
# The plugin does not call the host application's Ground engine.
# ---------------------------------------------------------------------------
def _cell_low_seeds(points, indices, cell_size):
    """One lowest point per square cell of Max building size (aerial low seed)."""
    idx = np.asarray(indices, dtype=np.intp)
    if not len(idx):
        return idx
    cell = max(float(cell_size), 1e-6)
    xy = points[idx, :2]
    xmin = float(xy[:, 0].min()); ymin = float(xy[:, 1].min())
    nx = max(1, int(np.ceil(max(float(np.ptp(xy[:, 0])), 1e-9) / cell)))
    ny = max(1, int(np.ceil(max(float(np.ptp(xy[:, 1])), 1e-9) / cell)))
    cx = np.clip(((xy[:, 0] - xmin) / cell).astype(np.int64), 0, nx - 1)
    cy = np.clip(((xy[:, 1] - ymin) / cell).astype(np.int64), 0, ny - 1)
    cid = cx * ny + cy
    cell_count = nx * ny
    min_z = np.full(cell_count, np.inf, dtype=np.float64)
    np.minimum.at(min_z, cid, points[idx, 2])
    low_pos = np.flatnonzero(points[idx, 2] == min_z[cid])
    chosen = np.full(cell_count, len(idx), dtype=np.intp)
    np.minimum.at(chosen, cid[low_pos], low_pos)
    return idx[chosen[chosen < len(idx)]]


def _filter_elevated_seeds(points, seed_idx, cell_size):
    """Drop fine-grid cell lows that sit far above neighbouring cell lows.

    A 2 m cell inside a roof or a dense canopy can have no ground return,
    so its lowest point is a roof/canopy point.  Terrain slope cancels when
    the seed is compared with the median of nearby seeds.
    """
    ids = np.asarray(seed_idx, dtype=np.intp)
    if len(ids) < 5 or float(cell_size) > 10.0:
        return ids
    pts = np.asarray(points)
    xy = np.ascontiguousarray(pts[ids, :2], dtype=np.float64)
    z = np.asarray(pts[ids, 2], dtype=np.float64)
    radius = max(8.0 * float(cell_size), 10.0)
    threshold = max(1.5, 0.25 * float(cell_size))
    try:
        neighbours = cKDTree(xy).query_ball_point(xy, r=radius, workers=threads.count())
    except Exception:
        return ids
    m = len(ids)
    maxn = max((len(nb) for nb in neighbours), default=0)
    if maxn < 4:
        return ids
    mat = np.full((m, maxn), -1, dtype=np.int32)
    for i, nb in enumerate(neighbours):
        if nb:
            mat[i, :len(nb)] = nb
    row = np.arange(m, dtype=np.int32)[:, None]
    valid = (mat >= 0) & (mat != row)
    counts = valid.sum(axis=1)
    safe = np.where(valid, mat, 0)
    zmat = np.where(valid, z[safe], np.nan)
    zmat.sort(axis=1)
    lo = np.maximum((counts - 1) // 2, 0)
    hi = np.maximum(counts // 2, 0)
    median = 0.5 * (
        np.take_along_axis(zmat, lo[:, None], axis=1)[:, 0]
        + np.take_along_axis(zmat, hi[:, None], axis=1)[:, 0]
    )
    keep = ~((counts >= 3) & (z - median > threshold))
    return ids[keep]


def _filter_seed_outliers(points, seed_idx, cell_size):
    """Drop seed points that sit far above or below their local seed plane.

    Per-cell minima can pick a roof corner (high outlier) or a noise return
    under the ground (low outlier).  A plane fitted to the nearest seeds
    follows slopes and gentle curvature, so a large residual identifies an
    outlier that would distort the initial TIN.
    """
    ids = np.asarray(seed_idx, dtype=np.intp)
    n = len(ids)
    if n < 8:
        return ids
    xy = np.asarray(points[ids, :2], dtype=np.float64)
    z = np.asarray(points[ids, 2], dtype=np.float64)
    k = min(12, n)
    try:
        tree = cKDTree(xy)
        _, nb = tree.query(xy, k=k, workers=threads.count())
    except Exception:
        return ids
    nb = np.asarray(nb, dtype=np.intp).reshape(n, k)
    dx = xy[nb, 0] - xy[:, 0, None]
    dy = xy[nb, 1] - xy[:, 1, None]
    zz = z[nb]
    ones = np.ones_like(dx)
    xm = np.stack([ones, dx, dy], axis=2)
    ata = np.einsum('nki,nkj->nij', xm, xm)
    ata[:, 0, 0] += 1e-9; ata[:, 1, 1] += 1e-9; ata[:, 2, 2] += 1e-9
    aty = np.einsum('nki,nk->ni', xm, zz)
    try:
        coef = np.linalg.solve(ata, aty)
    except Exception:
        return ids
    pred = coef[:, 0]
    resid = z - pred
    lo = max(0.35, 0.04 * float(cell_size))
    hi = max(1.5, 0.25 * float(cell_size))
    keep = (resid >= -lo) & (resid <= hi)
    if not np.any(keep):
        return ids
    return ids[keep]


def _extend_seed_hull(points, source_idx, seed_idx):
    """Add low seeds along the data boundary so the TIN covers every point.

    Per-cell minima sit on the downhill corner of each cell, so the convex
    hull of the seeds can stop short of the survey edge.  One low point near
    each convex-hull vertex extends the seed hull to the full data extent,
    which lets boundary ground points be classified too.
    """
    ids = np.asarray(source_idx, dtype=np.intp)
    seeds = np.unique(np.asarray(seed_idx, dtype=np.intp))
    if len(ids) < 3:
        return seeds
    xy = np.asarray(points[ids, :2], dtype=np.float64)
    z = np.asarray(points[ids, 2], dtype=np.float64)
    try:
        hull = ConvexHull(xy)
        boundary = xy[hull.vertices]
    except Exception:
        return seeds
    if not len(boundary):
        return seeds
    diag = float(np.hypot(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))
    if diag <= 0.0:
        return seeds
    tol = max(1.0, 0.01 * diag)
    try:
        tree = cKDTree(xy)
        near = tree.query_ball_point(boundary, r=tol, workers=threads.count())
    except Exception:
        return seeds
    extra = [int(ids[i]) for i in hull.vertices]
    for nb in near:
        if not nb:
            continue
        local = np.asarray(nb, dtype=np.intp)
        extra.append(int(ids[local[int(np.argmin(z[local]))]]))
    if extra:
        seeds = np.unique(np.concatenate([seeds, np.asarray(extra, dtype=np.intp)]))
    return seeds


def _dedupe_xy(points, indices):
    idx = np.unique(np.asarray(indices, dtype=np.intp))
    if len(idx) < 2:
        return idx
    xy = np.round(points[idx, :2], 9)
    _, first = np.unique(xy, axis=0, return_index=True)
    return idx[np.sort(first)]


try:
    from numba import njit
except ImportError:
    njit = None

if njit is not None:
    @njit(cache=True)
    def _walk_triangles(vertices, triangles, neighbours, queries, starts, tol=1e-9):
        """Walk across the edge opposite a negative barycentric coordinate."""
        for i in range(len(queries)):
            t = starts[i]
            if t < 0:
                continue
            starts[i] = -2  # fall back to Qhull on degeneracy or a long walk
            for _ in range(64):
                if t < 0:
                    starts[i] = -1
                    break
                if t >= len(triangles):
                    break
                a, b, c = triangles[t]
                x, y = vertices[a, 0], vertices[a, 1]
                bx, by = vertices[b, 0] - x, vertices[b, 1] - y
                cx, cy = vertices[c, 0] - x, vertices[c, 1] - y
                dx, dy = queries[i, 0] - x, queries[i, 1] - y
                det = bx * cy - by * cx
                if abs(det) < 1e-15:
                    break
                u = (dx * cy - dy * cx) / det
                v = (bx * dy - by * dx) / det
                w = 1.0 - u - v
                if min(u, v, w) >= -tol:
                    starts[i] = t
                    break
                edge = 0 if w <= min(u, v) else (1 if u <= v else 2)
                t = neighbours[t, edge]


def _parallel_transforms(tin):
    """Build independent blocks with the same SciPy routine as Delaunay."""
    workers = min(threads.count(), 8)
    if workers < 2 or len(tin.simplices) < 80000 or getattr(tin, '_transform', True) is not None:
        return
    try:
        from scipy.spatial._qhull import _get_barycentric_transforms
        result = np.empty((len(tin.simplices), 3, 2), dtype=np.float64)
        def fill(i):
            rows = slice(i, i+32768)
            result[rows] = _get_barycentric_transforms(tin.points, tin.simplices[rows],
                                                       np.finfo(float).eps)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fill, range(0, len(result), 32768)))
        tin._transform = result
    except (ImportError, TypeError, AttributeError, ValueError):
        return


if njit is not None:
    @njit(cache=True, nogil=True)
    def _matching_faces(old, new, n):
        """Index ordered faces by first vertex, without sorting both meshes."""
        head = np.full(n, -1, dtype=np.int32)
        link = np.empty(len(old), dtype=np.int32)
        for j in range(len(old)):
            a = old[j, 0]
            link[j] = head[a]
            head[a] = j
        matches = np.full(len(new), -1, dtype=np.int32)
        for i in range(len(new)):
            j = head[new[i, 0]]
            while j >= 0:
                if old[j, 1] == new[i, 1] and old[j, 2] == new[i, 2]:
                    matches[i] = j
                    break
                j = link[j]
        return matches


def _reuse_transforms(previous, mesh):
    """Reuse only exact ordered triangles on an append-only anchor list.

    SciPy has no public partial transform API. Fall back to its lazy full
    transform when internals differ or when the previous lookup needed none.
    """
    transforms = getattr(previous, '_transform', None)
    if transforms is None or not hasattr(mesh, '_transform'):
        return
    n = len(mesh.points)
    if n >= 2**21 or not np.array_equal(previous.points, mesh.points[:len(previous.points)]):
        return
    try:
        from scipy.spatial._qhull import _get_barycentric_transforms
        if njit is None or not len(previous.simplices):
            return
        at = _matching_faces(previous.simplices, mesh.simplices, n)
        changed = at < 0
        if changed.sum() > .75 * len(at):
            return
        result = transforms[at]
        if changed.any():
            result[changed] = _get_barycentric_transforms(
                mesh.points, mesh.simplices[changed], np.finfo(float).eps)
        mesh._transform = result
    except (AttributeError, ImportError, TypeError, ValueError):
        return


def _search_faces(tin, points, workers):
    """Parallelize long Qhull walks while retaining serial boundary choices.

    find_simplex starts a query at the previous result. Repeat a short
    prefix and confirm that both walks agree at each block boundary.
    """
    n = len(points)
    count = min(workers, n // 2048)
    if count < 2:
        return tin.find_simplex(points, tol=1e-9)
    # Initialize lazy arrays before concurrent read-only calls.
    _ = tin.transform
    bounds = np.linspace(0, n, count + 1, dtype=int)
    def search(i):
        start = max(0, bounds[i]-8)
        return tin.find_simplex(points[start:bounds[i+1]], tol=1e-9)
    with ThreadPoolExecutor(max_workers=count) as pool:
        blocks = list(pool.map(search, range(count)))
    out = np.empty(n, dtype=np.int32)
    for i, block in enumerate(blocks):
        start, stop = bounds[i:i+2]
        if i and (out[start-1] < 0 or block[7] != out[start-1]):
            return tin.find_simplex(points, tol=1e-9)
        out[start:stop] = block[-(stop-start):]
    return out


def _locate_simplices(tin, xy):
    if njit is None:
        return tin.find_simplex(xy, tol=1e-9)
    # Start at a triangle incident to the nearest vertex. Unlike a fixed
    # number of nearest centroids this also handles narrow triangles.
    workers = threads.count() if len(xy) >= 32000 else 1
    nearest = cKDTree(tin.points).query(xy, workers=workers)[1]
    # Qhull can omit coincident vertices. Build only valid triangle IDs
    # and let find_simplex handle queries nearest an omitted vertex.
    incident = np.full(len(tin.points), -2, dtype=np.int32)
    ids = np.arange(len(tin.simplices), dtype=np.int32)
    for col in range(3):
        incident[tin.simplices[:, col]] = ids
    result = incident[nearest]
    _walk_triangles(tin.points, tin.simplices, tin.neighbors, xy, result)
    retry = result == -2
    if retry.any():
        _parallel_transforms(tin)
        result[retry] = _search_faces(tin, xy[retry], workers)
    return result


def _eval_ground_candidates(xyz, remaining_idx, tin, anchor_idx, params, one_best,
                            apply_reduction=True, located=None):
    """Apply the acceptance tests to candidate points."""
    if located is None:
        xy = xyz[remaining_idx, :2]
        s_all = _locate_simplices(tin, xy)
        inside = np.flatnonzero(s_all >= 0)
        if not len(inside):
            return np.empty(0, dtype=np.intp)
        s = s_all[inside]
        q_idx = remaining_idx[inside]
        verts = xyz[anchor_idx[tin.simplices[s]]]
    else:
        q_idx = np.flatnonzero(located >= 0)
        if not len(q_idx):
            return q_idx
        s = located[q_idx]
        verts = xyz[tin.simplices[s]]
    v0 = verts[:, 0]; v1 = verts[:, 1]; v2 = verts[:, 2]
    normal = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(normal, axis=1)
    ok = nlen > 1e-12
    unit = normal / np.maximum(nlen, 1e-12)[:, None]
    nz = np.clip(np.abs(unit[:, 2]), 0.0, 1.0)
    slope = np.arccos(nz)
    ok &= slope <= np.radians(float(params.terrain_angle_deg)) + 1e-12
    l01 = np.linalg.norm(v1 - v0, axis=1)
    l12 = np.linalg.norm(v2 - v1, axis=1)
    l20 = np.linalg.norm(v0 - v2, axis=1)
    max_edge = np.maximum.reduce([l01, l12, l20])
    if params.stop_triangulation:
        ok &= max_edge >= float(params.stop_edge_length_m)
    pts = xyz[q_idx]
    d_perp = np.einsum('ij,ij->i', pts - v0, unit)
    abs_d = np.abs(d_perp)
    ok &= abs_d <= float(params.iteration_distance_m) + 1e-12
    if params.add_only_upward:
        # The point on the triangle plane directly under/over the candidate.
        plane_z = pts[:, 2] - d_perp
        ok &= (pts[:, 2] - plane_z) >= 0.0
    # On later rounds most remaining candidates already failed slope or
    # distance. Compute vertex angles only for possible insertions.
    if np.count_nonzero(ok) < len(ok) // 2:
        if not ok.any():
            return np.empty(0, dtype=np.intp)
        pts, v0, v1, v2 = pts[ok], v0[ok], v1[ok], v2[ok]
        s, q_idx, abs_d, max_edge = s[ok], q_idx[ok], abs_d[ok], max_edge[ok]
        ok = np.ones(len(s), dtype=bool)
    d0 = np.linalg.norm(pts - v0, axis=1)
    d1 = np.linalg.norm(pts - v1, axis=1)
    d2 = np.linalg.norm(pts - v2, axis=1)
    vlen = np.minimum(np.minimum(d0, d1), d2)
    in_plane = np.sqrt(np.maximum(vlen * vlen - abs_d * abs_d, 0.0))
    angle = np.arctan2(abs_d, np.maximum(in_plane, 1e-12))
    eff = np.full(len(angle), np.radians(float(params.iteration_angle_deg)))
    if params.reduce_angle_edge and apply_reduction:
        scale = np.clip(max_edge / max(float(params.edge_length_m), 1e-12), 0.0, 1.0)
        eff = eff * scale
    ok &= angle <= eff + 1e-12
    selected = np.flatnonzero(ok)
    if not len(selected):
        return np.empty(0, dtype=np.intp)
    if one_best:
        order = np.lexsort((q_idx[selected], abs_d[selected], angle[selected], s[selected]))
        ss = s[selected][order]
        first = np.r_[True, ss[1:] != ss[:-1]]
        chosen = selected[order][first]
    else:
        chosen = selected
    return q_idx[chosen]


def _ground_region(xyz, candidate_idx, seed_source_idx, existing_ground_idx, params,
                   check_cancel, progress=None):
    """One progressive TIN densification region (Ground steps)."""
    candidate_idx = np.unique(np.asarray(candidate_idx, dtype=np.intp))
    seed_source_idx = np.unique(np.asarray(seed_source_idx, dtype=np.intp))
    existing_ground_idx = np.unique(np.asarray(existing_ground_idx, dtype=np.intp))
    accepted = np.zeros(len(xyz), dtype=bool)
    if not len(candidate_idx):
        return np.empty(0, dtype=np.intp), dict(seed_count=0, rounds=0, completed=0)
    if params.seed_method == 'ground_only':
        seed_idx = existing_ground_idx
    else:
        seed_cell = float(params.max_building_size_m)
        seed_idx = _cell_low_seeds(xyz, seed_source_idx, seed_cell)
        seed_idx = _filter_elevated_seeds(xyz, seed_idx, seed_cell)
        seed_idx = _filter_seed_outliers(xyz, seed_idx, seed_cell)
        seed_idx = _extend_seed_hull(xyz, seed_source_idx, seed_idx)
        seed_idx = _filter_seed_outliers(xyz, seed_idx, seed_cell)
        if params.seed_method == 'aerial_low_ground' and len(existing_ground_idx):
            seed_idx = np.concatenate([seed_idx, existing_ground_idx])
    seed_idx = _dedupe_xy(xyz, seed_idx)
    if len(seed_idx) < 3:
        return np.empty(0, dtype=np.intp), dict(seed_count=int(len(seed_idx)), rounds=0, completed=0)
    if params.fast_tin and len(candidate_idx) >= 4096:
        from .ground_mesh import Ambiguous, densify
        try:
            return densify(xyz, candidate_idx, seed_idx, params, check_cancel, progress,
                           threads.count(), _eval_ground_candidates)
        except Ambiguous:
            # Discard the entire attempt, including its provisional labels.
            # Restart from the original seeds with the original tie rules.
            pass
    accepted[seed_idx] = True
    anchors = seed_idx
    # Only source candidates inside this region are inserted during rounds.
    remaining = candidate_idx[~accepted[candidate_idx]]
    rounds = 0
    cancelled = False
    tin = None

    def surface(previous, ids):
        mesh = Delaunay(xyz[ids, :2])
        if params.fast_tin and previous is not None:
            _reuse_transforms(previous, mesh)
        return mesh

    for rnd in range(100):
        if check_cancel():
            cancelled = True
            break
        if not len(remaining):
            break
        try:
            tin = surface(tin, anchors)
        except QhullError:
            try:
                anchors = _dedupe_xy(xyz, anchors)
                tin = surface(None, anchors)
            except QhullError:
                tin = None
                break
        new_idx = _eval_ground_candidates(xyz, remaining, tin, anchors, params, one_best=True)
        rounds += 1
        if not len(new_idx):
            break
        accepted[new_idx] = True
        anchors = np.concatenate([anchors, new_idx])
        remaining = remaining[~accepted[remaining]]
        if progress and (rnd % 2 == 0):
            progress(min(90, 10 + rnd * 2), f'Ground densification round {rnd + 1}: {int(accepted[candidate_idx].sum()):,} ground points')
    completed = 0
    if (params.complete_ground_from_final_tin and not cancelled and len(remaining)
            and len(anchors) >= 3):
        try:
            if tin is None or len(tin.points) != len(anchors):
                tin = surface(tin, anchors)
            final_idx = _eval_ground_candidates(xyz, remaining, tin, anchors, params,
                                                one_best=False, apply_reduction=False)
            if len(final_idx):
                accepted[final_idx] = True
                completed = int(len(final_idx))
        except QhullError:
            pass
    if tin is not None:
        tin.close()
    result = candidate_idx[accepted[candidate_idx]]
    stats = dict(seed_count=int(len(seed_idx)), rounds=int(rounds), completed=int(completed))
    return result, stats


def _ground_tiled(xyz, candidate_idx, seed_source_idx, existing_ground_idx, params,
                  check_cancel, progress, workers, stats=None):
    """Run Ground per spatial tile with a context halo on multiple CPU threads."""
    xy = xyz[candidate_idx, :2]
    xmin, ymin = xy.min(axis=0); xmax, ymax = xy.max(axis=0)
    partitions = threads.machine_budget()
    cols = max(1, int(np.ceil(np.sqrt(max(2, partitions)))))
    rows = max(1, int(np.ceil(partitions / cols)))
    halo = max(float(params.max_building_size_m), 4.0 * float(params.iteration_distance_m),
               2.0 * float(params.edge_length_m), 5.0)
    xedges = np.linspace(xmin, xmax, cols + 1) if cols > 1 else np.array([xmin, xmax])
    yedges = np.linspace(ymin, ymax, rows + 1) if rows > 1 else np.array([ymin, ymax])
    cand_xy = xy
    accepted = np.zeros(len(xyz), dtype=bool)
    tiles = []
    for i in range(len(xedges) - 1):
        for j in range(len(yedges) - 1):
            cx0, cx1 = float(xedges[i]), float(xedges[i + 1])
            cy0, cy1 = float(yedges[j]), float(yedges[j + 1])
            core = ((cand_xy[:, 0] >= cx0) & (cand_xy[:, 0] <= cx1)
                    & (cand_xy[:, 1] >= cy0) & (cand_xy[:, 1] <= cy1))
            core_idx = candidate_idx[core]
            if len(core_idx):
                tiles.append((core_idx, cx0 - halo, cy0 - halo, cx1 + halo, cy1 + halo))
    tiles.sort(key=lambda tile: -len(tile[0]))
    if not tiles:
        return accepted
    def index(ids):
        xs = xyz[ids, 0]
        order = np.argsort(xs, kind='stable')
        return xs[order], ids[order]

    def window(data, x0, x1, y0, y1):
        xs, ids = data
        rows = ids[xs.searchsorted(x0):xs.searchsorted(x1, side='right')]
        y = xyz[rows, 1]
        return rows[(y >= y0) & (y <= y1)]

    seed_data = index(seed_source_idx)
    ground_data = index(existing_ground_idx)

    def run_tile(tile):
        core_idx, ex0, ey0, ex1, ey1 = tile
        check_cancel()
        seed_local = window(seed_data, ex0, ex1, ey0, ey1)
        ground_local = window(ground_data, ex0, ex1, ey0, ey1)
        # Renumber in original row order to preserve all tie breaks. The
        # acceptance mask now scales with this tile, not the entire flight.
        ids = np.unique(np.concatenate((core_idx, seed_local, ground_local)))
        with threads.budget(1, numba=False):
            idx, _stats = _ground_region(
                xyz[ids], np.searchsorted(ids, core_idx), np.searchsorted(ids, seed_local),
                np.searchsorted(ids, ground_local), params, check_cancel)
        return ids[idx], bool(_stats.get('persistent_mesh'))

    if stats is not None:
        stats.update(tiles=len(tiles), persistent_tiles=0)
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=min(int(workers), len(tiles))) as pool:
        futures = [pool.submit(run_tile, tile) for tile in tiles]
        done = 0
        for future in as_completed(futures):
            idx, native = future.result()
            if stats is not None:
                stats['persistent_tiles'] += int(native)
            # Exact seam coordinates are in both closed tile cores. Match
            # the previous union rule, regardless of completion order.
            if len(idx):
                accepted[idx] = True
            done += 1
            if progress:
                progress(min(95, int(10 + 85 * done / len(tiles))),
                         f'Ground tiles: {done}/{len(tiles)}')
    return accepted


GROUND_TRIM_CELL_M = 1.0
GROUND_TRIM_QUANTILE = 0.7
GROUND_TRIM_ABOVE_M = 0.25
# Settings fitted to reference ground on nine sites. NAKSHA_PLUGIN_GROUND_MATCH=0
# restores the looser settings above and the automatic accuracy.
MATCH_ACCURACY_M = 0.2
MATCH_TRIM_QUANTILE = 0.1
MATCH_TRIM_ABOVE_M = 0.05


def _match_reference():
    return os.environ.get('NAKSHA_PLUGIN_GROUND_MATCH', '1') != '0'


def _ground_above_surface(points):
    """True for ground points standing above the local ground surface.

    The surface is a TIN through one point per cell (the 70th percentile by
    height), so it follows slopes and breaks, and low vegetation accepted as
    ground stands clear of it.
    """
    ij = np.floor((points[:, :2] - points[:, :2].min(axis=0)) / GROUND_TRIM_CELL_M).astype(np.int64)
    key = (ij[:, 0] << 32) + ij[:, 1]
    order = np.lexsort((points[:, 2], key))
    first = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    count = np.diff(np.r_[first, len(order)])
    match = _match_reference()
    quantile = MATCH_TRIM_QUANTILE if match else GROUND_TRIM_QUANTILE
    above = MATCH_TRIM_ABOVE_M if match else GROUND_TRIM_ABOVE_M
    pick = order[first + (quantile * (count - 1)).astype(np.int64)]
    surface = _ground_surface_z(points[pick], points[:, :2])
    return np.isfinite(surface) & (points[:, 2] - np.where(np.isfinite(surface), surface, 0.0)
                                   > above)


def _near_ground_surface(xyz, surface, candidates, height, check_cancel,
                         progress=lambda done, total: None,
                         tile=100.0, halo=10.0, below=0.5, thin=0.5):
    """Candidates within *height* above (or *below* under) the TIN of *surface*.

    The TIN is built from one averaged ground point per *thin* cell, and points
    clearly above or under the nearby ground are dropped before interpolating.
    Works tile by tile so a large cloud never needs one huge triangulation.
    """
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import maximum_filter, minimum_filter
    from concurrent.futures import ThreadPoolExecutor, as_completed
    near = np.zeros(len(candidates), dtype=bool)
    if len(surface) < 3 or not len(candidates):
        return near
    origin = xyz[surface, :2].min(axis=0)
    ground = xyz[surface] - (origin[0], origin[1], 0.0)

    # One averaged point per thin cell.
    cell = np.floor(ground[:, :2] / thin).astype(np.int64)
    width = int(cell[:, 1].max()) + 1
    _, owner = np.unique(cell[:, 0] * width + cell[:, 1], return_inverse=True)
    owner = np.asarray(owner).reshape(-1)
    count = np.bincount(owner)
    ground = np.column_stack([np.bincount(owner, weights=ground[:, i]) / count for i in range(3)])
    check_cancel()

    # Cheap rejection against the highest and lowest ground in the 3x3 cells around.
    coarse = 2.0
    cell = np.floor(ground[:, :2] / coarse).astype(np.int64)
    shape = tuple(cell.max(axis=0) + 1)
    top = np.full(shape, -np.inf)
    bottom = np.full(shape, np.inf)
    np.maximum.at(top, (cell[:, 0], cell[:, 1]), ground[:, 2])
    np.minimum.at(bottom, (cell[:, 0], cell[:, 1]), ground[:, 2])
    top, bottom = maximum_filter(top, size=3), minimum_filter(bottom, size=3)
    keep = []
    for start in range(0, len(candidates), 2_000_000):
        check_cancel()
        points = xyz[candidates[start:start + 2_000_000]]
        at = np.floor((points[:, :2] - origin) / coarse).astype(np.int64)
        at = np.clip(at, 0, np.array(shape) - 1)
        high, low = top[at[:, 0], at[:, 1]], bottom[at[:, 0], at[:, 1]]
        unknown = ~np.isfinite(high)          # no ground nearby: let the TIN decide
        possible = unknown | ((points[:, 2] <= high + height) & (points[:, 2] >= low - below))
        keep.append(start + np.flatnonzero(possible))
    keep = np.concatenate(keep)
    if not len(keep):
        return near

    qxy = xyz[candidates[keep], :2] - origin
    cells = np.floor(qxy / tile).astype(np.int64)
    keys, owner = np.unique(cells, axis=0, return_inverse=True)
    owner = np.asarray(owner).reshape(-1)
    order = np.argsort(owner, kind='stable')
    ends = np.cumsum(np.bincount(owner, minlength=len(keys)))
    by_x = np.argsort(ground[:, 0])
    xs = ground[by_x, 0]
    def fill(k):
        low, high = keys[k] * tile - halo, (keys[k] + 1) * tile + halo
        strip = by_x[np.searchsorted(xs, low[0]):np.searchsorted(xs, high[0], side='right')]
        local = strip[(ground[strip, 1] >= low[1]) & (ground[strip, 1] <= high[1])]
        if len(local) < 3:
            return
        rows = order[ends[k - 1] if k else 0:ends[k]]
        try:
            z = LinearNDInterpolator(ground[local, :2] - low, ground[local, 2])(qxy[rows] - low)
        except Exception:       # collinear ground in this tile: no surface to fill
            return
        rise = xyz[candidates[keep[rows]], 2] - z
        near[keep[rows]] = (rise <= height) & (rise >= -below)     # NaN (outside) is False

    # Squares are independent and write separate rows, so they run side by side.
    with ThreadPoolExecutor(max_workers=max(1, min(_worker_count(), len(keys), 8))) as pool:
        jobs = [pool.submit(fill, k) for k in range(len(keys))]
        try:
            for done, job in enumerate(as_completed(jobs)):
                job.result()
                check_cancel()
                progress(done, len(keys))
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    return near


def classify_ground_pass(xyz, before, to_class, from_classes, params, *, current_ground=None,
                         writable=None, exclude_classes=(),
                         check_cancel=lambda: None, progress=lambda p, t: None):
    """Ground classification implemented in this plugin.

    Steps: From classes and current ground selection, initial
    points (aerial low per Max building size cell + ground points), a TIN that
    grows by progressive densification, Terrain angle test, Iteration angle
    and Iteration distance tests, angle reduction for short edges, stop edge,
    progressive one-point-per-triangle insertion, final surface completion
    and optional upward-only insertion.  Uses all CPU cores for large clouds
    by spatial tiling with a context halo and NumPy/thread workers.
    """
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    writable = np.ones(len(before), dtype=bool) if writable is None else np.asarray(writable, dtype=bool)
    after = before.copy()
    to_class = int(to_class)
    src = set(map(int, from_classes)) - {to_class}
    if not src:
        raise ValueError('Select at least one source class for Ground classification.')
    finite = np.isfinite(xyz).all(axis=1)
    src_mask = finite & np.isin(before, list(src)) & (before != to_class)
    excluded = set(map(int, exclude_classes)) - {to_class}
    if excluded:
        # Low Point / Below Surface noise must not enter ground seeds or the
        # terrain surface, even if its destination class was a source class.
        src_mask &= ~np.isin(before, list(excluded))
    cand_mask = src_mask & writable
    candidate_idx = np.flatnonzero(cand_mask)
    seed_source_idx = np.flatnonzero(src_mask)
    ground_mask = np.zeros(len(before), dtype=bool)
    if current_ground is not None:
        ground_mask = finite & (before == int(current_ground))
    existing_ground_idx = np.flatnonzero(ground_mask)
    if params.seed_method == 'ground_only' and not len(existing_ground_idx):
        raise ValueError('Current ground points only needs existing Ground class points. '
                         'Choose "Aerial low + Ground points" instead.')
    if not len(candidate_idx):
        return after, dict(changed=0, raw=dict(seed_count=0, rounds=0, completed=0))
    workers = _worker_count()
    stats = {}
    if params.method == 'sgf':
        progress(2, 'Semi-global ground filtering')
        pts_idx = np.union1d(seed_source_idx, existing_ground_idx)
        fitted = params
        if _match_reference() and params.sgf_auto and not params.sgf_override_accuracy:
            fitted = replace(params, sgf_override_accuracy=True, sgf_accuracy_m=MATCH_ACCURACY_M)
        gmask, stats = sgf_ground_mask(xyz[pts_idx], ground_mask[pts_idx], fitted,
                                       check_cancel=check_cancel, progress=progress,
                                       trusted_only=(params.seed_method == 'ground_only'))
        accepted = np.zeros(len(xyz), dtype=bool)
        accepted[pts_idx[gmask]] = True
    else:
        from contextlib import nullcontext
        scope = nullcontext()
        if params.fast_tin:
            try:
                from gui.ground_ptd_incremental import blas_single_thread
            except ImportError:
                pass
            else:
                scope = blas_single_thread()
        with scope:
            if len(candidate_idx) >= 250_000 and threads.machine_budget() > 1:
                accepted = _ground_tiled(xyz, candidate_idx, seed_source_idx, existing_ground_idx,
                                         params, check_cancel, progress, workers, stats)
            else:
                progress(2, 'Building ground seed TIN')
                acc_idx, stats = _ground_region(xyz, candidate_idx, seed_source_idx,
                                                existing_ground_idx, params, check_cancel, progress)
                accepted = np.zeros(len(xyz), dtype=bool)
                if len(acc_idx):
                    accepted[acc_idx] = True
    trimmed = 0
    if params.method == 'sgf' and os.environ.get('NAKSHA_PLUGIN_GROUND_TRIM', '1') != '0':
        ground_idx = np.flatnonzero(accepted)
        if len(ground_idx) >= 3:
            check_cancel()
            high = ground_idx[_ground_above_surface(xyz[ground_idx])]
            high = high[cand_mask[high]]      # never ground that already existed
            accepted[high] = False
            trimmed = int(len(high))
    filled = 0
    if params.gap_fill_m > 0:
        progress(97, 'Filling gaps in the ground')
        surface = np.flatnonzero(accepted | ground_mask)
        rest = np.flatnonzero(cand_mask & ~accepted)
        height = float(params.gap_fill_m)
        try:                        # height grid: GPU when usable, else CPU
            from .grid_fill import near_ground
            near = near_ground(xyz, surface, rest, height, check_cancel)
        except InterruptedError:
            raise
        except Exception as exc:    # no PyTorch, huge extent or GPU failure
            print(f'[Naksha] Grid gap fill unavailable, using triangulation: {exc}')
            near = _near_ground_surface(
                xyz, surface, rest, height, check_cancel,
                progress=lambda k, n: progress(97, f'Filling gaps in the ground: square {k + 1} of {n}'))
        take = rest[near]
        accepted[take] = True
        filled = int(len(take))
    changed_idx = np.flatnonzero(accepted & cand_mask)
    if len(changed_idx):
        after[changed_idx] = to_class
    progress(100, 'Ground classification complete')
    raw = dict(stats)
    if params.method == 'sgf':
        if params.sgf_auto and raw.get('aa_sgf'):
            raw['messages'] = (f"adaptive auto-tuned semi-global filtering (Hu et al. 2015; "
                               f"terrain={raw.get('terrain')}, mode={raw.get('mode')})")
        else:
            raw['messages'] = 'semi-global filtering (Hu et al. 2015)'
    else:
        raw['messages'] = 'progressive TIN densification (plugin implementation)'
    raw['trimmed_above_surface'] = trimmed
    raw['gap_filled'] = filled
    return after, dict(changed=int(len(changed_idx)), raw=raw)


def classify_naksha(xyz, before, *, ground, building, sources,
                       vegetation_params=None, building_params=None, writable=None,
                       check_cancel=lambda: None, progress=lambda percent, text: None,
                       return_number=None, number_of_returns=None,
                       classify_vegetation=True, classify_buildings=True,
                       classify_low_points=False, low_points_to=None,
                       low_points_from=None, low_points_params=None,
                       classify_below_surface=False, below_surface_to=None,
                       below_surface_from=None, below_surface_params=None,
                       classify_ground=False, ground_from=None, ground_params=None,
                       classify_wires=False, wires_to=None, wires_from=None,
                       wires_params=None, wires_ground=None,
                       classify_poles=False, poles_from=None, poles_params=None,
                       classify_refinement=True, tower_to=None,
                       scope_polygons=None, group_values=None):
    """Run the passes in pipeline order: Low Points, Below
    Surface, Ground, Buildings, vegetation bands, Wires and Poles.

    Buildings are accepted before vegetation so roof points do not fall into
    the vegetation height range.  Ground is the height reference for buildings
    and vegetation; it is only changed when the Ground pass is selected.
    """
    from .gpu_groups import usage
    usage.points = 0
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    if xyz.shape != (len(before), 3) or before.ndim != 1:
        raise ValueError('XYZ and classification sizes differ.')
    if before.dtype.kind not in 'iu' or np.any(before < 0):
        raise ValueError('Class codes must be nonnegative integers.')
    params_v = vegetation_params or VegetationParams()
    params_b = building_params or BuildingParams()
    params_lp = low_points_params or LowPointsParams()
    params_bs = below_surface_params or BelowSurfaceParams()
    params_g = ground_params or GroundParams()
    band_codes = [int(b.class_code) for b in params_v.bands]
    if not (classify_vegetation or classify_buildings or classify_low_points
            or classify_below_surface or classify_ground
            or classify_wires or classify_poles):
        raise ValueError('Choose at least one classification pass.')
    if classify_vegetation and not band_codes:
        raise ValueError('Choose at least one vegetation class and height range.')
    if int(ground) < 0 or int(building) < 0:
        raise ValueError('Ground and Building must be nonnegative PTC classes.')
    used = [int(ground), int(building)] + band_codes
    if len(set(used)) != len(used):
        raise ValueError('Ground, Building and vegetation classes must all be different.')
    b_sources = set(map(int, sources)) - {int(ground), int(building)}
    v_sources = set(map(int, sources)) - {int(ground), int(building)} - set(band_codes)
    if classify_low_points:
        if low_points_to is None:
            raise ValueError('Choose a destination class for Low Points.')
        lp_from = set(map(int, low_points_from if low_points_from is not None else sources)) - {int(low_points_to)}
        if not lp_from:
            raise ValueError('Select at least one source class for Low Points.')
    else:
        lp_from = set()
    if classify_below_surface:
        if below_surface_to is None:
            raise ValueError('Choose a destination class for Below Surface.')
        bs_from = set(map(int, below_surface_from if below_surface_from is not None else sources)) - {int(below_surface_to)}
        if not bs_from:
            raise ValueError('Select at least one source class for Below Surface.')
    else:
        bs_from = set()
    if classify_ground:
        g_from = set(map(int, ground_from if ground_from is not None else sources)) - {int(ground)}
        if not g_from:
            raise ValueError('Select at least one source class for Ground classification.')
    else:
        g_from = set()
    if classify_wires:
        if wires_to is None:
            raise ValueError('Choose a destination class for Wires.')
        w_to = int(wires_to)
        w_from = set(map(int, wires_from if wires_from is not None else sources)) - {w_to}
        if not w_from:
            raise ValueError('Select at least one source class for Wires classification.')
        params_w = wires_params or WiresParams()
        if w_to in used:
            raise ValueError('Wires destination must differ from the Ground, Building and vegetation classes.')
    else:
        w_to = None; w_from = set(); params_w = None
    pole_active = []
    pole_classes = set()
    if classify_poles:
        params_p = poles_params or PolesParams()
        pole_active = [item for item in params_p.items if item.active]
        if not pole_active and params_p.to_class is None:
            raise ValueError("No active pole library items. Use 'Scan options' first and define pole library items.")
        for item in pole_active:
            if item.sample is None or len(np.asarray(item.sample)) == 0:
                detail = item.error or 'sample file missing or empty'
                raise ValueError(f"Pole library item '{item.name or '(unnamed)'}': {detail}")
        p_from = set(map(int, poles_from if poles_from is not None else sources))
        if not p_from:
            raise ValueError('Select at least one source class for Poles classification.')
        pole_classes = {int(item.to_class) for item in pole_active}
        if params_p.to_class is not None:
            from dataclasses import replace
            if w_to is not None:
                params_p = replace(params_p,wire_class=int(w_to))
            pole_classes.add(int(params_p.to_class))
            if params_p.wire_class in used:
                raise ValueError('Conductor reference must differ from Ground, Building and vegetation.')
            p_from -= {int(ground),int(building),params_p.to_class,params_p.wire_class}
            if not p_from:
                raise ValueError('Choose a source class containing unclassified pole points.')
        if pole_classes & set(used):
            raise ValueError('Poles destination must differ from the Ground, Building and vegetation classes.')
        if w_to is not None and w_to in pole_classes:
            raise ValueError('Wires and Poles destination classes must be different.')
    else:
        params_p = None; p_from = set()
    if classify_buildings and not b_sources:
        raise ValueError('Select at least one source class for building classification.')
    if classify_vegetation and not v_sources:
        raise ValueError('Select at least one source class for vegetation classification.')
    writable = np.ones(len(before), dtype=bool) if writable is None else np.asarray(writable, dtype=bool)
    if writable.shape != before.shape:
        raise ValueError('The processing scope does not match the cloud.')
    after = before.copy()
    try:
        from .sgf import BACKEND as _sgf_backend
        _sgf_backend.update(gpu=False, threads=1)
    except Exception:
        pass
    report = dict(vegetation_changed=0, building_changed=0, low_points_changed=0,
                  below_surface_changed=0, ground_changed=0, wires_changed=0,
                  poles_changed=0, changed=0,
                  vegetation_candidates=0, vegetation_ground_points=0,
                  vegetation_bands=[], planes=0, candidates=0, ground_points=0,
                  low_points={}, below_surface={}, ground={}, wires={}, poles={},
                  refinement_changed=0, refinement={}, towers_changed=0, towers={},
                  spans_changed=0, spans={},
                  completion_changed=0, building_completion={},
                  building_rejected=0, abfr={},
                  roof_gaps_recovered=0, lrgr={},
                  ground_protected=0, ground_guard={},
                  poles_recovered=0, pole_refine={})

    def pass_progress(lo, hi):
        def emit(pct, text):
            try:
                pct = max(0.0, min(100.0, float(pct)))
            except (TypeError, ValueError):
                pct = 0.0
            progress(int(lo + (hi - lo) * pct / 100.0), text)
        return emit

    restored_classes = set()
    low_class = int(low_points_to) if classify_low_points else None
    below_class = int(below_surface_to) if classify_below_surface else None
    if classify_low_points:
        progress(2, 'Classifying low points')
        after, lp_report = classify_low_points_pass(
            xyz, after, int(low_points_to), lp_from, params_lp,
            writable=writable, ground_class=int(ground),
            check_cancel=check_cancel, progress=pass_progress(2, 14))
        lp_raw = lp_report.get('raw', {})
        report['low_points_changed'] = lp_report['changed']
        report['low_points'] = lp_raw
        restored_classes.update(int(c) for c in (lp_raw.get('restored_classes') or []))
    if classify_below_surface:
        progress(14, 'Detecting points below surface (preliminary)')
        bs_start = after.copy()
        after, bs_pre_report = classify_below_surface_pass(
            xyz, after, int(below_surface_to), bs_from, params_bs,
            writable=writable, ground_class=int(ground), low_class=low_class,
            stage='preliminary', check_cancel=check_cancel,
            progress=pass_progress(14, 26))
        bs_pre_raw = bs_pre_report.get('raw', {})
        restored_classes.update(int(c) for c in (bs_pre_raw.get('restored_classes') or []))
    if classify_ground:
        progress(26, 'Classifying ground')
        exclude_ground = tuple(c for c in (low_class, below_class) if c is not None)
        after, ground_report = classify_ground_pass(
            xyz, after, int(ground), g_from, params_g,
            current_ground=int(ground), writable=writable,
            exclude_classes=exclude_ground,
            check_cancel=check_cancel, progress=pass_progress(26, 48))
        report['ground_changed'] = ground_report['changed']
        report['ground'] = ground_report.get('raw', {})
    if classify_below_surface:
        progress(48, 'Validating points below surface against ground')
        after, bs_val_report = classify_below_surface_pass(
            xyz, after, int(below_surface_to), bs_from, params_bs,
            writable=writable, ground_class=int(ground), low_class=low_class,
            stage='validate', original=bs_start,
            check_cancel=check_cancel, progress=pass_progress(48, 56))
        bs_raw = dict(bs_val_report.get('raw', {}))
        bs_raw['preliminary'] = bs_pre_raw
        bs_raw['preliminary_changed'] = int(bs_pre_report.get('changed', 0))
        restored_classes.update(int(c) for c in (bs_raw.get('restored_classes') or []))
        report['below_surface_changed'] = int(np.count_nonzero((after == below_class) != (bs_start == below_class)))
        report['below_surface'] = bs_raw
    joint_rows = []
    if classify_buildings:
        progress(56, 'Classifying planar building roofs')
        after, building_report = classify_buildings_pass(
            xyz, after, int(ground), int(building), b_sources, params_b,
            writable=writable, check_cancel=check_cancel, progress=pass_progress(56, 72),
            return_number=return_number, number_of_returns=number_of_returns,
            _joint_rows=joint_rows if classify_vegetation else None)
        report['building_changed'] = building_report['changed']
        report['joint_roof'] = building_report.get('joint_roof', {})
        report['planes'] = building_report['planes']
        report['candidates'] = building_report['candidates']
        report['ground_points'] = building_report['ground_points']
    if classify_vegetation:
        progress(72, 'Classifying vegetation by height from ground')
        after, vegetation_report = classify_vegetation_pass(
            xyz, after, int(ground), v_sources, params_v,
            writable=writable, check_cancel=check_cancel, progress=pass_progress(72, 86),
            building=int(building) if classify_buildings else None)
        report.update({k: v for k, v in vegetation_report.items() if k.startswith('veg_refine')})
        report['vegetation_changed'] = vegetation_report['changed']
        report['vegetation_candidates'] = vegetation_report['candidates']
        report['vegetation_ground_points'] = vegetation_report['ground_points']
        report['vegetation_bands'] = vegetation_report['bands']
        if joint_rows and len(joint_rows[0]):
            # Existing building rows never enter the height pass. For newly
            # grown rows, settle conflicts with the actual band assignments.
            rows = joint_rows[0]
            for band in report['vegetation_bands']:
                won = (after[rows] == band['class_code']) & (before[rows] != after[rows])
                band['changed'] -= int(won.sum())
                report['vegetation_changed'] -= int(won.sum())
            after[rows] = int(building)
            report['building_changed'] += len(rows)
    # One eligibility check for every building stage (ground_guard.py).
    terrain = None
    if ground_guard.enabled() and (classify_buildings or classify_vegetation):
        ground_rows = np.flatnonzero(np.isfinite(xyz).all(axis=1) & (after == int(ground)))
        if len(ground_rows) >= 50:
            terrain = ground_guard.Terrain(xyz, ground_rows, _ground_surface_z, check_cancel)

    def protect_ground(classes, correct_existing=False):
        if terrain is None:
            return classes
        classes, counts = ground_guard.apply(
            xyz, before, classes, building=int(building), ground_class=int(ground),
            terrain=terrain, writable=writable, correct_existing=correct_existing)
        total = report['ground_guard']
        for key, value in counts.items():
            total[key] = total.get(key, 0) + value
        refused = sum(counts[k] for k in ('refused_on_terrain', 'refused_low',
                                          'refused_connected', 'corrected'))
        if refused:
            report['ground_protected'] += refused
            report['building_changed'] = int(np.count_nonzero(
                (classes == int(building)) & (before != int(building))))
            for band in report['vegetation_bands']:
                code = band['class_code']
                now = int(np.count_nonzero((classes == code) & (before != code)))
                report['vegetation_changed'] += now - band['changed']
                band['changed'] = now
        return classes

    after = protect_ground(after, correct_existing=classify_buildings)
    if classify_buildings and building_complete.enabled():
        progress(85, 'Completing building roofs')
        roof_sources = (b_sources | set(band_codes) | {0}) - {int(ground), int(building),
                                                              low_class, below_class, None}
        after, completion = building_complete.complete_buildings(
            xyz, before, after, building=int(building), eligible_classes=sorted(roof_sources),
            writable=writable, ground_class=int(ground), min_area_m2=params_b.min_area_m2,
            z_tolerance_m=params_b.z_tolerance_m, return_number=return_number,
            number_of_returns=number_of_returns, check_cancel=check_cancel,
            progress=pass_progress(85, 86))
        report['building_completion'] = completion
        report['completion_changed'] = int(completion.get('changed', 0))
        if report['completion_changed']:
            report['building_changed'] += report['completion_changed']
            # Roof points leave the height bands they were put in.
            for band in report['vegetation_bands']:
                code = band['class_code']
                now = int(np.count_nonzero((after == code) & (before != code)))
                report['vegetation_changed'] -= band['changed'] - now
                band['changed'] = now
    after = protect_ground(after)          # nothing seeds the checks from terrain
    if classify_buildings and abfr.enabled():
        progress(86, 'Checking new building points')
        bands = [(b.class_code, b.min_height_m, b.max_height_m)
                 for b in params_v.bands] if classify_vegetation else []
        after, checked = abfr.reject_false_positives(
            xyz, before, after, building=int(building), ground_class=int(ground),
            vegetation_bands=bands, writable=writable,
            number_of_returns=number_of_returns, check_cancel=check_cancel,
            progress=pass_progress(86, 86))
        report['abfr'] = checked
        report['building_rejected'] = int(checked.get('rejected', 0))
        if report['building_rejected']:
            report['building_changed'] -= report['building_rejected']
            for band in report['vegetation_bands']:
                code = band['class_code']
                now = int(np.count_nonzero((after == code) & (before != code)))
                report['vegetation_changed'] += now - band['changed']
                band['changed'] = now
    if (classify_buildings or classify_vegetation) and lrgr.enabled():
        # Also after a vegetation-only run, against the roofs already there.
        gap_codes = {int(b.class_code) for b in params_v.bands}
        if classify_buildings:
            gap_codes |= b_sources
        gap_codes -= {int(ground), int(building), low_class, below_class}
        progress(86, 'Closing small gaps in roofs')
        after, gaps = lrgr.recover_gaps(
            xyz, before, after, building=int(building), candidate_classes=sorted(gap_codes),
            writable=writable, check_cancel=check_cancel, progress=pass_progress(86, 86))
        report['lrgr'] = gaps
        report['roof_gaps_recovered'] = int(gaps.get('recovered', 0))
        if report['roof_gaps_recovered']:
            report['building_changed'] += report['roof_gaps_recovered']
            for band in report['vegetation_bands']:
                code = band['class_code']
                now = int(np.count_nonzero((after == code) & (before != code)))
                report['vegetation_changed'] += now - band['changed']
                band['changed'] = now
    after = protect_ground(after)          # final: no building stage can bypass it
    # Classes as they stand before any wire or pole label (used to undo pole
    # labels that a lattice tower does not support).
    pre_assets = after.copy()
    if classify_wires:
        progress(86, 'Finding wires')
        w_ground = int(wires_ground if wires_ground is not None else ground)
        # Vegetation has already run and may have banded the conductors. Wires
        # searches those points under the class they had before.
        wire_input = after
        if classify_vegetation:
            moved = (after != before) & np.isin(after, list(band_codes)) & np.isin(before, list(w_from))
            if moved.any():
                wire_input = after.copy()
                wire_input[moved] = before[moved]
        labelled, wires_report = classify_wires_pass(
            xyz, wire_input, int(w_to), w_from, params_w,
            writable=writable, ground_class=w_ground,
            polygons=scope_polygons, check_cancel=check_cancel,
            progress=pass_progress(86, 92))
        after = after.copy()
        after[labelled != wire_input] = int(w_to)
        report['wires_changed'] = wires_report['changed']
        report['wires'] = wires_report
    # What the Find Wires pass itself labelled: evidence for span refinement even
    # where a later stage removes the label.
    wire_seed = ((after == w_to) & (before != w_to)) if classify_wires else None
    if classify_poles:
        progress(92, 'Finding poles')
        pole_scope = writable
        if params_p.to_class is not None:
            # Newly height-banded shaft points remain eligible only when their
            # original class was selected. Preserve previously classified assets.
            pole_scope = writable & np.isin(before,list(p_from))
            if classify_vegetation:
                p_from.update(band_codes)
        after, poles_report = classify_poles_pass(
            xyz, after, p_from, params_p, writable=pole_scope,
            ground_class=int(ground), group_values=group_values,
            polygons=scope_polygons, check_cancel=check_cancel,
            progress=pass_progress(92, 96))
        report['poles_changed'] = poles_report['changed']
        report['poles'] = poles_report
        # Shafts the grouping above skips because they touch vegetation.
    refinement_ran = False
    # Geometry mode already validates the entire shaft. The template grower
    # would expand it beyond the source mask and into adjacent branches.
    geometric_poles = classify_poles and params_p.to_class is not None
    if (classify_wires or (classify_poles and not geometric_poles)) and classify_refinement:
        progress(96, 'Refining pole and powerline geometry')
        cand_classes = set(map(int, sources)) | set(band_codes)
        cand_classes -= {int(ground), int(building)} | set(pole_classes)
        if w_to is not None:
            cand_classes.discard(int(w_to))
        after, refine_report = refine_classification(
            xyz, before, after, writable=writable, ground_class=int(ground),
            wire_class=int(w_to) if w_to is not None else None,
            pole_classes=() if geometric_poles else tuple(sorted(pole_classes)),
            vegetation_classes=tuple(sorted(set(band_codes))),
            candidate_classes=tuple(sorted(cand_classes)),
            group_values=group_values, polygons=scope_polygons,
            check_cancel=check_cancel, progress=pass_progress(96, 99.4))
        report['refinement_changed'] = int(refine_report.get('changed', 0))
        report['refinement'] = refine_report
        refinement_ran = True
    # Lattice transmission towers: a PTC tower class when one exists, otherwise
    # the geometric pole destination.
    tower_class = None
    if classify_vegetation or classify_wires or classify_poles:
        if tower_to is not None:
            tower_class = int(tower_to)
        elif geometric_poles:
            tower_class = int(params_p.to_class)
        blocked = set(used) | {w_to, low_class, below_class}
        if tower_class in blocked or not tower_refine.enabled():
            tower_class = None
    if tower_class is not None:
        progress(99, 'Detecting lattice transmission towers')
        eligible = set(map(int, sources)) | set(band_codes) | {0}
        if geometric_poles:
            eligible.update(p_from)
        eligible -= {int(ground), int(building), w_to, low_class, below_class, None}
        conductor = w_to
        if conductor is None and geometric_poles:
            conductor = params_p.wire_class
        after, tower_report = tower_refine.refine_towers(
            xyz, before, after, tower_class=tower_class, eligible_classes=sorted(eligible),
            writable=writable, ground_class=int(ground), wire_class=conductor,
            pole_classes=tuple(sorted(pole_classes)), restore=pre_assets,
            check_cancel=check_cancel, progress=pass_progress(99, 99.8))
        report['towers'] = tower_report
        report['towers_changed'] = int(tower_report.get('changed', 0))
    if (classify_wires and classify_refinement and ascr.enabled()
            and params_w.find_mode == 'all' and params_w.wire_type == 'powerline'):
        progress(99, 'Reconstructing powerline spans')
        span_sources = set(map(int, sources)) | set(w_from) | set(band_codes) | {0}
        span_sources -= {int(ground), int(building), low_class, below_class, None}
        protected = set(pole_classes) | {tower_class, low_class, below_class} - {None}
        after, span_report = ascr.refine_conductors(
            xyz, before, after, wire_class=int(w_to), eligible_classes=sorted(span_sources),
            seed_mask=wire_seed, writable=writable, ground_class=int(ground),
            protected_classes=sorted(protected - {None}), check_cancel=check_cancel,
            progress=pass_progress(99, 99.9))
        report['spans'] = span_report
        report['spans_changed'] = int(span_report.get('changed', 0))
    if classify_poles:
        codes = ({int(params_p.to_class)} if params_p.to_class is not None else pole_classes)
        if len(codes) == 1 and pole_refine.enabled():
            conductor = w_to if w_to is not None else params_p.wire_class
            eligible = set(p_from)
            if classify_wires:
                eligible.add(int(w_to))
            after, shafts = pole_refine.refine_poles(
                xyz, before, after, pole_class=min(codes),
                eligible_classes=sorted(eligible - {int(ground), int(building)}),
                writable=pole_scope, ground_class=int(ground),
                conductor_class=None if conductor is None else int(conductor),
                building_class=int(building), check_cancel=check_cancel,
                progress=pass_progress(99.9, 99.9))
            report['pole_refine'] = shafts
            report['poles_recovered'] = int(shafts.get('changed', 0))
            report['poles_changed'] += report['poles_recovered']
    changed = after != before
    allowed = set()
    if classify_buildings:
        allowed.add(int(building))
    if classify_vegetation:
        allowed |= set(band_codes)
    if classify_low_points:
        allowed.add(int(low_points_to))
    if classify_below_surface:
        allowed.add(int(below_surface_to))
    if classify_ground:
        allowed.add(int(ground))
    if classify_wires:
        allowed.add(int(w_to))
    if classify_poles:
        allowed |= pole_classes
    if tower_class is not None and report['towers_changed']:
        allowed.add(tower_class)
        allowed |= set(int(c) for c in np.unique(pre_assets[changed]))
    if refinement_ran:
        # Refinement may restore rejected points to their original classes.
        allowed |= set(int(c) for c in np.unique(before))
    # Low Point and Below Surface restoration writes back the previous local
    # source/original class of a valid point, never an arbitrary class.
    allowed |= restored_classes
    if report['ground_guard'].get('corrected'):
        allowed.add(int(ground))       # terrain that carried a building label
    # Safety invariant: writes only go to the chosen destination classes
    # and only inside the allowed source/scope rules.
    if np.any(changed & ~writable):
        raise RuntimeError('Classification wrote outside the processing scope.')
    if allowed and np.any(~np.isin(after[changed], list(allowed))):
        raise RuntimeError('Classification result contains an unexpected destination class.')
    report['changed'] = int(changed.sum())
    report['acceleration'] = acceleration_label()
    if usage.points:
        report['cuda_group_points'] = usage.points
        report['acceleration'] += ' + CUDA grouping'
    if report.get('joint_roof', {}).get('vulkan_candidates'):
        report['acceleration'] += ' + Vulkan roof distance filter'
    progress(100, 'Classification complete')
    _tin_cache().clear()  # release the triangulation with the run
    return after, report



def _class_slot_view(before, from_classes, to_class):
    """Map arbitrary PTC class codes to 0..255 slots for the fused native path."""
    values = np.unique(before)
    extras = [int(to_class)] + [int(c) for c in from_classes]
    codes = np.unique(np.concatenate([values.astype(np.int64),
                                      np.asarray(extras, dtype=np.int64)]))
    if len(codes) > 256:
        return None
    slots = np.searchsorted(codes, before.astype(np.int64)).astype(np.uint8)
    lookup = {int(c): i for i, c in enumerate(codes)}
    from_slots = sorted({lookup[int(c)] for c in from_classes})
    return codes, slots, from_slots, lookup[int(to_class)]


def classify_low_points_pass(xyz, before, to_class, from_classes, params, *, writable=None,
                             ground_class=2, check_cancel=lambda: None, progress=lambda p, t: None):
    """Low Points, corrected.

    Existing controls are preserved: From classes, To class, single/group
    mode (max count), vertical separation (More than), 2D search radius
    (Within), Below ground reference, Surface relative and all-classes
    context.  The robust multiscale MAD/plane/connectivity detector lives in
    low_below.py.
    """
    from .low_below import classify_low_points as _low_points
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    if xyz.shape != (len(before), 3) or before.ndim != 1:
        raise ValueError('XYZ and classification sizes differ.')
    writable = np.ones(len(before), dtype=bool) if writable is None else np.asarray(writable, dtype=bool)
    if writable.shape != before.shape:
        raise ValueError('The processing scope does not match the cloud.')
    from_list = None if from_classes is None else sorted(set(map(int, from_classes)) - {int(to_class)})
    if from_list is not None and not from_list:
        raise ValueError('Select at least one source class for Low Points.')
    after, raw = _low_points(
        xyz, before, int(to_class), from_list, params,
        writable=writable, ground_class=ground_class,
        check_cancel=check_cancel, progress=progress)
    report = dict(changed=int((after != before).sum()), raw=raw)
    return after, report


def classify_below_surface_pass(xyz, before, to_class, from_classes, params, *, writable=None,
                                ground_class=None, low_class=None, stage='auto', original=None,
                                check_cancel=lambda: None, progress=lambda p, t: None):
    """Below Surface, corrected.

    Existing controls are preserved: From classes, To class, surface type
    (Planar / Curved), Limit (multiplier), Z tolerance, K neighbours, fence
    and iteration.  Stage 'preliminary' uses a temporary robust terrain
    reference; stage 'validate' uses validated Ground points where available
    and can restore preliminary false positives to their original class.
    """
    from .low_below import classify_below_surface as _below_surface
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    if xyz.shape != (len(before), 3) or before.ndim != 1:
        raise ValueError('XYZ and classification sizes differ.')
    writable = np.ones(len(before), dtype=bool) if writable is None else np.asarray(writable, dtype=bool)
    if writable.shape != before.shape:
        raise ValueError('The processing scope does not match the cloud.')
    from_list = None if from_classes is None else sorted(set(map(int, from_classes)) - {int(to_class)})
    if from_list is not None and not from_list:
        raise ValueError('Select at least one source class for Below Surface.')
    after, raw = _below_surface(
        xyz, before, int(to_class), from_list, params,
        writable=writable, ground_class=ground_class, low_class=low_class,
        stage=stage, original=original,
        check_cancel=check_cancel, progress=progress)
    report = dict(changed=int((after != before).sum()), raw=raw)
    return after, report


# Distinct names used internally so the public functions above remain readable.
classify_vegetation_pass = classify_vegetation
classify_buildings_pass = classify_buildings
