"""Find Wires / Find Powerline Wires and Find Poles (pole library).

* Find Wires / Find Powerline Wires: builds chains from the From classes using
  the Wires-apart neighbour threshold, fits straight line segments (Find Wires)
  or catenary/parabola segments (Find Powerline Wires), applies Max angle, Min
  wire length, Limit result by height from ground, alignment direction/offset
  and marks From-class points within Tolerance from wire into the To class.

* Find Poles: reads the pole library file OBJECT_LIBRARY.INF (keys TYPE,
  ACTIVE, TOCLASS, REQUIREMATCH, CELLDIM, NAME, CELL, CLIP, HEIGHTVARIATION,
  MAXLEAN, ALIGNMENT, MAXHEIGHT, DIAMETER, CENTERTOLZ, EDGETOLZ) plus
  OBJECT_LIBRARY/<NAME>.XYZ sample points in object coordinates.  Groups are
  selected with Groups with (One or more points / Majority of points / All
  points), filtered by the sample height variation, XY width and Max lean,
  tested against each active sample at different horizontal rotations within
  Tolerance (using the Center/Edge Z tolerance factors), Require match percent
  and the alignment side, and accepted groups are classified into the item's
  To class.
"""
from dataclasses import dataclass, field
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from . import threads


_NO_ACTIVE_POLE_MESSAGE = (
    "No active pole library items. Use 'Scan options' first and define pole "
    "library items.")


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WiresParams:
    """Find Wires / Find Powerline Wires dialog settings."""

    wire_type: str = 'powerline'      # powerline | generic
    spacing_m: float = 0.30           # Wires apart: neighbour picking threshold
    tolerance_m: float = 0.10         # Tolerance from wire
    min_length_m: float = 5.0         # Min wire length
    max_angle_deg: float = 90.0       # Max angle off horizontal
    limit_by_height: bool = True      # Limit result by height from ground
    min_distance_m: float = 15.0      # Min distance from ground
    find_mode: str = 'all'            # all | parallel | perpendicular
    angle_tolerance_deg: float = 4.0  # Alignment angle tolerance
    within_offset_m: float = 20.0     # Within offset from alignment

    def __post_init__(self):
        if self.wire_type not in ('powerline', 'generic'):
            raise ValueError('Wire type must be powerline or generic.')
        if self.find_mode not in ('all', 'parallel', 'perpendicular'):
            raise ValueError('Find must be all, parallel or perpendicular.')
        for name in ('spacing_m', 'tolerance_m', 'min_length_m',
                     'angle_tolerance_deg', 'within_offset_m'):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError('Wires parameter must be finite and not negative: ' + name)
        if self.spacing_m <= 0:
            raise ValueError('Wires apart must be positive.')
        if self.tolerance_m <= 0:
            raise ValueError('Tolerance from wire must be positive.')
        if not np.isfinite(self.min_distance_m) or self.min_distance_m < 0:
            raise ValueError('Min distance must be finite and not negative.')
        if not np.isfinite(self.max_angle_deg) or not 0 <= self.max_angle_deg <= 90:
            raise ValueError('Max angle must be between 0 and 90 degrees.')


@dataclass
class PoleLibraryItem:
    """One pole library item (OBJECT_LIBRARY.INF entry)."""

    type: int = 0                    # 0 = single vertical column, 1 = complex
    active: bool = True
    to_class: int = 13
    require_match: float = 90.0      # Require match %
    cell_dim: int = 3
    name: str = ''
    cell: str = ''
    clip: bool = False
    height_variation: float = 1.0
    max_lean_deg: float = 0.0
    alignment: int = 0               # 0 not defined, 1 on left, 2 on right
    max_height: float = 0.0
    diameter: float = 0.3
    center_tol_z: float = 1.0        # * XY tolerance
    edge_tol_z: float = 1.0          # * XY tolerance
    sample: object = field(default=None, repr=False)
    sample_path: str = ''
    error: str = ''


@dataclass(frozen=True)
class PolesParams:
    """Find Poles dialog settings + active pole library items."""

    groups_with: str = 'one'          # one | majority | all
    tolerance_m: float = 0.10
    rotation_mode: str = 'free'       # free | vector
    angle_tolerance_deg: float = 4.0
    group_distance_m: float = 0.30    # auto-grouping when LAS has no group
    items: tuple = ()
    to_class: int | None = None
    wire_class: int | None = None

    def __post_init__(self):
        if self.groups_with not in ('one', 'majority', 'all'):
            raise ValueError('Groups with must be one, majority or all.')
        if self.rotation_mode not in ('free', 'vector'):
            raise ValueError('Rotation must be free or vector.')
        for name in ('tolerance_m', 'angle_tolerance_deg', 'group_distance_m'):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError('Poles parameter must be finite and not negative: ' + name)
        if self.tolerance_m <= 0:
            raise ValueError('Poles tolerance must be positive.')
        if self.group_distance_m <= 0:
            raise ValueError('Group distance must be positive.')
        if self.to_class is not None:
            if self.items or int(self.to_class) < 0 or self.to_class == self.wire_class:
                raise ValueError('Choose a distinct pole class or use library items.')
        object.__setattr__(self, 'items', tuple(self.items))


# ---------------------------------------------------------------------------
# Pole library (OBJECT_LIBRARY.INF + OBJECT_LIBRARY/*.XYZ)
# ---------------------------------------------------------------------------
def _to_int(text, default=0):
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError):
        return default


def _to_float(text, default=0.0):
    try:
        value = float(str(text).strip())
        return value if np.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _clean_value(text):
    value = str(text).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    return value


def _find_file_ci(folder, filename):
    if not folder or not filename or not os.path.isdir(folder):
        return None
    direct = os.path.join(folder, filename)
    if os.path.isfile(direct):
        return direct
    target = filename.lower()
    try:
        for entry in os.listdir(folder):
            if entry.lower() == target and os.path.isfile(os.path.join(folder, entry)):
                return os.path.join(folder, entry)
    except OSError:
        pass
    return None


def resolve_pole_library_inf(path):
    """Resolve a file or folder to the pole library OBJECT_LIBRARY.INF path."""
    text = os.fspath(path or '').strip().strip('"')
    if not text:
        raise ValueError('Choose a pole library (OBJECT_LIBRARY.INF or its folder).')
    text = os.path.expanduser(os.path.expandvars(text))
    if os.path.isdir(text):
        inf = _find_file_ci(text, 'object_library.inf')
        if inf is None:
            for entry in sorted(os.listdir(text)):
                sub = os.path.join(text, entry)
                if os.path.isdir(sub):
                    inf = _find_file_ci(sub, 'object_library.inf')
                    if inf is not None:
                        break
        if inf is None:
            raise ValueError('OBJECT_LIBRARY.INF not found in: ' + text)
        return inf
    if os.path.isfile(text):
        return text
    raise ValueError('Pole library file not found: ' + text)


def _read_xyz(path):
    points = []
    try:
        with open(path, 'r', encoding='utf-8-sig', errors='replace') as handle:
            for line in handle:
                text = line.strip()
                if not text or text[0] in '#;':
                    continue
                parts = text.replace(',', ' ').split()
                if len(parts) < 3:
                    continue
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                except ValueError:
                    continue
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                    points.append((x, y, z))
    except OSError as exc:
        raise ValueError(f'Could not read pole sample file {path}: {exc}')
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)


def _find_sample_file(inf_dir, name):
    if not name:
        return None
    filename = name if os.path.splitext(name)[1] else name + '.XYZ'
    for folder in (os.path.join(inf_dir, 'OBJECT_LIBRARY'),
                   os.path.join(inf_dir, 'object_library'), inf_dir):
        found = _find_file_ci(folder, filename)
        if found:
            return found
    return None


def _parse_pole_item(key, value, current):
    key = key.upper()
    if key == 'TYPE':
        current['type'] = _to_int(value, 0)
    elif key == 'ACTIVE':
        current['active'] = _to_int(value, 1) != 0
    elif key == 'TOCLASS':
        current['to_class'] = _to_int(value, 13)
    elif key == 'REQUIREMATCH':
        current['require_match'] = _to_float(value, 90.0)
    elif key == 'CELLDIM':
        current['cell_dim'] = _to_int(value, 3)
    elif key == 'NAME':
        current['name'] = _clean_value(value)
    elif key == 'CELL':
        current['cell'] = _clean_value(value)
    elif key == 'CLIP':
        current['clip'] = _to_int(value, 0) != 0
    elif key == 'HEIGHTVARIATION':
        current['height_variation'] = _to_float(value, 1.0)
    elif key == 'MAXLEAN':
        current['max_lean_deg'] = _to_float(value, 0.0)
    elif key == 'ALIGNMENT':
        current['alignment'] = _to_int(value, 0)
    elif key == 'MAXHEIGHT':
        current['max_height'] = _to_float(value, 0.0)
    elif key == 'DIAMETER':
        current['diameter'] = _to_float(value, 0.3)
    elif key == 'CENTERTOLZ':
        current['center_tol_z'] = _to_float(value, 1.0)
    elif key == 'EDGETOLZ':
        current['edge_tol_z'] = _to_float(value, 1.0)


def load_pole_library(path):
    """Read OBJECT_LIBRARY.INF and its OBJECT_LIBRARY/*.XYZ sample points.

    Returns ``(inf_path, items)``.  Unknown keys are ignored.  Item defaults
    match the DLL initializer (ACTIVE=1, TOCLASS=13, REQUIREMATCH=90,
    CELLDIM=3, HEIGHTVARIATION=1.0, DIAMETER=0.3, CENTERTOLZ=1.0,
    EDGETOLZ=1.0, MAXLEAN=0, MAXHEIGHT=0, ALIGNMENT=0, TYPE=0).
    """
    inf_path = resolve_pole_library_inf(path)
    inf_dir = os.path.dirname(os.path.abspath(inf_path))
    items = []
    current = None
    try:
        with open(inf_path, 'r', encoding='utf-8-sig', errors='replace') as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line[0] in ';#':
                    continue
                if line.startswith('[') and line.endswith(']'):
                    continue
                if '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip().upper()
                if key == 'TYPE':
                    if current is not None:
                        items.append(current)
                    current = dict(type=0, active=True, to_class=13,
                                   require_match=90.0, cell_dim=3, name='', cell='',
                                   clip=False, height_variation=1.0,
                                   max_lean_deg=0.0, alignment=0, max_height=0.0,
                                   diameter=0.3, center_tol_z=1.0, edge_tol_z=1.0)
                if current is not None:
                    _parse_pole_item(key, value, current)
        if current is not None:
            items.append(current)
    except OSError as exc:
        raise ValueError(f'Could not read {inf_path}: {exc}')

    result = []
    for data in items:
        item = PoleLibraryItem(**data)
        sample_path = _find_sample_file(inf_dir, item.name)
        if sample_path:
            try:
                sample = _read_xyz(sample_path)
                item.sample_path = sample_path
                item.sample = sample
                if len(sample) == 0:
                    item.error = 'Sample file has no valid XYZ points: ' + sample_path
            except Exception as exc:
                item.error = str(exc)
        else:
            item.error = (f"Sample file not found: OBJECT_LIBRARY/{item.name}.XYZ "
                          f"beside {inf_path}")
        result.append(item)
    return inf_path, result


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def _xy_diameter(xy):
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return 0.0
    try:
        hull = ConvexHull(xy)
        pts = xy[hull.vertices]
        if len(pts) < 2:
            return 0.0
        diff = pts[:, None, :] - pts[None, :, :]
        return float(np.sqrt((diff * diff).sum(axis=2)).max())
    except Exception:
        centre = xy.mean(axis=0)
        return float(np.sqrt(((xy - centre) ** 2).sum(axis=1)).max() * 2.0)


def _polygon_segments_xy(polygons):
    segments = []
    for poly in polygons or ():
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        if arr.shape[1] > 2:
            arr = arr[:, :2]
        for i in range(len(arr) - 1):
            a, b = arr[i], arr[i + 1]
            if np.hypot(*(b - a)) > 1e-12:
                segments.append((a, b))
        if len(arr) > 2:
            a, b = arr[-1], arr[0]
            if np.hypot(*(b - a)) > 1e-12:
                segments.append((a, b))
    return segments


def _nearest_alignment(xy, align_segments):
    best = None
    for a, b in align_segments:
        ab = b - a
        den = float(ab @ ab)
        if den <= 1e-18:
            continue
        u = float(np.clip(((xy - a) @ ab) / den, 0.0, 1.0))
        point = a + u * ab
        dist = float(np.hypot(*(xy - point)))
        if best is None or dist < best['dist']:
            best = dict(dist=dist, angle_deg=float(np.degrees(np.arctan2(ab[1], ab[0]))),
                        a=a, b=b)
    return best


def _undirected_angle_diff(d1, d2):
    n1 = float(np.hypot(d1[0], d1[1]))
    n2 = float(np.hypot(d2[0], d2[1]))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    c = abs(float(d1[0] * d2[0] + d1[1] * d2[1]) / (n1 * n2))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Find Wires / Find Powerline Wires
# ---------------------------------------------------------------------------
def _fit_wire_chain(coords, params, align_segments):
    """Fit one connected chain of wire points.

    Generic wires: straight 3D line elements along the chain.
    Powerline wires: catenary/parabola (z = a*t^2 + b*t + c) elements.
    Returns (segments, length) or None.
    """
    n = len(coords)
    if n < 2:
        return None
    xy = coords[:, :2]
    centre = xy.mean(axis=0)
    delta = xy - centre
    try:
        _vals, vecs = np.linalg.eigh(delta.T @ delta)
        hdir = vecs[:, -1]
    except np.linalg.LinAlgError:
        return None
    t = delta @ hdir
    tmin, tmax = float(t.min()), float(t.max())
    if not np.isfinite(tmin) or tmax - tmin <= 1e-9:
        return None

    tol = max(float(params.tolerance_m), 1e-4)
    if params.wire_type == 'powerline':
        chunk_len = max(10.0, 80.0 * tol)
    else:
        chunk_len = max(5.0, 30.0 * tol)
    n_chunks = max(1, int(np.ceil((tmax - tmin) / chunk_len)))
    bounds = np.linspace(tmin, tmax, n_chunks + 1)
    segments = []
    intervals = []
    max_angle = float(params.max_angle_deg)

    for ci in range(n_chunks):
        lo, hi = float(bounds[ci]), float(bounds[ci + 1])
        if ci == n_chunks - 1:
            mask = (t >= lo - 1e-12) & (t <= hi + 1e-12)
        else:
            mask = (t >= lo - 1e-12) & (t < hi)
        if int(mask.sum()) < 2:
            continue
        tt = t[mask]
        ttspan = float(tt.max() - tt.min())
        if ttspan <= 1e-9:
            continue
        Xw = coords[mask, 0]
        Yw = coords[mask, 1]
        Zw = coords[mask, 2]
        chunk = coords[mask]

        if params.wire_type == 'powerline':
            degree = 2 if len(tt) >= 4 else 1
            try:
                zcoef = np.polyfit(tt, Zw, degree)
                xcoef = np.polyfit(tt, Xw, 1)
                ycoef = np.polyfit(tt, Yw, 1)
            except Exception:
                continue
            zfit = np.polyval(zcoef, tt)
            inliers = np.abs(Zw - zfit) <= max(1.25 * tol, 0.03)
            if int(inliers.sum()) < max(2, int(0.5 * len(tt))):
                continue
            if int(inliers.sum()) >= 4 and degree == 2:
                try:
                    zcoef = np.polyfit(tt[inliers], Zw[inliers], 2)
                    xcoef = np.polyfit(tt[inliers], Xw[inliers], 1)
                    ycoef = np.polyfit(tt[inliers], Yw[inliers], 1)
                except Exception:
                    pass
            ti = tt[inliers]
            zres = Zw[inliers] - np.polyval(zcoef, ti)
            rms = float(np.sqrt(np.mean(zres * zres))) if len(zres) else 0.0
            if rms > max(1.25 * tol, 0.05):
                continue
            if len(zcoef) >= 3:
                a, b = float(zcoef[0]), float(zcoef[1])
            else:
                a, b = 0.0, float(zcoef[0])
            max_slope = max(abs(2.0 * a * float(ti.min()) + b),
                            abs(2.0 * a * float(ti.max()) + b))
            angle = float(np.degrees(np.arctan(max_slope)))
            if max_angle < 90.0 - 1e-9 and angle > max_angle + 1e-9:
                continue
            t_eval = np.linspace(float(ti.min()), float(ti.max()), 7)
            px = np.polyval(xcoef, t_eval)
            py = np.polyval(ycoef, t_eval)
            pz = np.polyval(zcoef, t_eval)
            pts = np.column_stack([px, py, pz])
            tinterval = (float(ti.min()), float(ti.max()))
        else:
            try:
                xcoef = np.polyfit(tt, Xw, 1)
                ycoef = np.polyfit(tt, Yw, 1)
                zcoef = np.polyfit(tt, Zw, 1)
            except Exception:
                continue
            t0, t1 = float(tt.min()), float(tt.max())
            a3 = np.array([np.polyval(xcoef, t0), np.polyval(ycoef, t0),
                           np.polyval(zcoef, t0)])
            b3 = np.array([np.polyval(xcoef, t1), np.polyval(ycoef, t1),
                           np.polyval(zcoef, t1)])
            ab = b3 - a3
            den = float(ab @ ab)
            if den <= 1e-18:
                continue
            u = np.clip(((chunk - a3) @ ab) / den, 0.0, 1.0)
            proj = a3 + u[:, None] * ab
            dist = np.linalg.norm(chunk - proj, axis=1)
            inliers = dist <= max(tol, 0.01)
            if int(inliers.sum()) < max(2, int(0.5 * len(tt))):
                continue
            if int(inliers.sum()) >= 2:
                try:
                    xcoef = np.polyfit(tt[inliers], Xw[inliers], 1)
                    ycoef = np.polyfit(tt[inliers], Yw[inliers], 1)
                    zcoef = np.polyfit(tt[inliers], Zw[inliers], 1)
                except Exception:
                    pass
            ti = tt[inliers]
            t0, t1 = float(ti.min()), float(ti.max())
            a3 = np.array([np.polyval(xcoef, t0), np.polyval(ycoef, t0),
                           np.polyval(zcoef, t0)])
            b3 = np.array([np.polyval(xcoef, t1), np.polyval(ycoef, t1),
                           np.polyval(zcoef, t1)])
            ab = b3 - a3
            den = float(ab @ ab)
            if den <= 1e-18:
                continue
            u = np.clip(((chunk[inliers] - a3) @ ab) / den, 0.0, 1.0)
            proj = a3 + u[:, None] * ab
            resid = np.linalg.norm(chunk[inliers] - proj, axis=1)
            rms = float(np.sqrt(np.mean(resid * resid))) if len(resid) else 0.0
            if rms > max(1.25 * tol, 0.05):
                continue
            dz_dt = float(zcoef[0])
            horiz = float(np.hypot(xcoef[0], ycoef[0]))
            angle = float(np.degrees(np.arctan2(abs(dz_dt), max(horiz, 1e-12))))
            if max_angle < 90.0 - 1e-9 and angle > max_angle + 1e-9:
                continue
            pts = np.vstack([a3, b3])
            tinterval = (t0, t1)

        if params.find_mode != 'all':
            if not align_segments:
                continue
            mid_xy = pts[:, :2].mean(axis=0)
            nearest = _nearest_alignment(mid_xy, align_segments)
            if nearest is None or nearest['dist'] > float(params.within_offset_m) + 1e-9:
                continue
            d = pts[-1, :2] - pts[0, :2]
            diff = _undirected_angle_diff(d, nearest['b'] - nearest['a'])
            if params.find_mode == 'parallel':
                if diff > float(params.angle_tolerance_deg) + 1e-9:
                    continue
            elif abs(diff - 90.0) > float(params.angle_tolerance_deg) + 1e-9:
                continue

        for i in range(len(pts) - 1):
            segments.append((pts[i], pts[i + 1]))
        intervals.append(tinterval)

    if not segments:
        return None
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    total_len = float(sum(end - start for start, end in merged))
    if total_len + 1e-9 < float(params.min_length_m):
        return None
    return np.asarray(segments, dtype=np.float64), total_len


def _near_wire_segments(points, wire_segments, tolerance):
    near = np.zeros(len(points), dtype=bool)
    tol = float(tolerance)
    # Index the widest axis once and retain the exact 3-D box and distance tests.
    order = None
    if len(points) >= 2048 and len(wire_segments) >= 8:
        axis = int(np.ptp(points, axis=0).argmax())
        order = np.argsort(points[:, axis])
        coord = points[order, axis]
    for segments in wire_segments:
        if len(segments) == 0:
            continue
        nodes = segments.reshape(-1, 3)
        lo = nodes.min(axis=0) - tol - 1e-9
        hi = nodes.max(axis=0) + tol + 1e-9
        if order is None:
            box = np.all((points >= lo) & (points <= hi), axis=1)
            idx = np.flatnonzero(box & ~near)
        else:
            left = coord.searchsorted(lo[axis])
            right = coord.searchsorted(hi[axis], side='right')
            rows = order[left:right]
            q = points[rows]
            idx = rows[np.all((q >= lo) & (q <= hi), axis=1) & ~near[rows]]
        if not len(idx):
            continue
        q = points[idx]
        dmin = np.full(len(idx), np.inf, dtype=float)
        for a, b in segments:
            ab = b - a
            den = float(ab @ ab)
            if den <= 1e-18:
                d = np.linalg.norm(q - a, axis=1)
            else:
                u = np.clip(((q - a) @ ab) / den, 0.0, 1.0)
                proj = a + u[:, None] * ab
                d = np.linalg.norm(q - proj, axis=1)
            np.minimum(dmin, d, out=dmin)
        near[idx[dmin <= tol + 1e-9]] = True
    return near


def _linked_components(points, radius, check_cancel, chunk=200_000):
    """Components of the "closer than radius" graph in bounded memory.

    Building every pair at once needs hundreds of millions of rows on a dense
    tile. Merging chunk by chunk gives the same components, numbered the same.
    """
    n = len(points)
    tree = cKDTree(points)
    labels = np.arange(n, dtype=np.int64)      # smallest point of each component
    step = n if n <= chunk else chunk

    def neighbours(start):
        if step == n:
            pairs = tree.query_pairs(r=radius, output_type='ndarray')
            return pairs[:, 0], pairs[:, 1]
        found = cKDTree(points[start:start + step]).sparse_distance_matrix(
            tree, radius, output_type='ndarray')
        return found['i'] + start, found['j']

    def in_order():
        # A small window: pair lists of a dense tile are large.
        workers = min(3, threads.count())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            waiting = deque()
            for start in range(0, n, step):
                waiting.append(pool.submit(neighbours, start))
                if len(waiting) >= workers:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()

    from . import native_kernels
    for a, b in in_order():
        check_cancel()
        if native_kernels.merge_pairs(labels, a, b):
            continue
        a, b = labels[a], labels[b]
        differ = a != b
        if not differ.any():
            continue
        nodes, ends = np.unique(np.concatenate([a[differ], b[differ]]), return_inverse=True)
        ends = ends.reshape(2, -1)
        graph = coo_matrix((np.ones(ends.shape[1], dtype=np.uint8), (ends[0], ends[1])),
                           shape=(len(nodes), len(nodes)))
        count, group = connected_components(graph, directed=False)
        smallest = np.full(count, n, dtype=np.int64)
        np.minimum.at(smallest, group, nodes)
        remap = np.arange(n, dtype=np.int64)
        remap[nodes] = smallest[group]
        labels = remap[labels]
    roots, labels = np.unique(labels, return_inverse=True)
    return len(roots), labels.reshape(-1)


def classify_wires_pass(xyz, before, to_class, from_classes, params, *,
                        writable=None, ground_class=None, polygons=None,
                        check_cancel=lambda: None,
                        progress=lambda p, t: None):
    """Find Wires / Find Powerline Wires classification pass."""
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    after = before.copy()
    to_class = int(to_class)
    writable = (np.ones(len(before), dtype=bool) if writable is None
                else np.asarray(writable, dtype=bool))
    if writable.shape != before.shape:
        raise ValueError('The processing scope does not match the cloud.')
    finite = np.isfinite(xyz).all(axis=1)
    source_classes = sorted(set(map(int, from_classes)) - {to_class})
    if not source_classes:
        raise ValueError('Select at least one source class for Wires classification.')
    report = dict(changed=0, candidates=0, wires=0, wire_segments=0,
                  height_excluded=0, from_classes=source_classes,
                  wire_type=params.wire_type)

    align_segments = _polygon_segments_xy(polygons)
    if params.find_mode != 'all' and not align_segments:
        raise ValueError(
            'Find Parallel/Perpendicular to alignment needs selected fence geometry. '
            "Use Area = Selected fences with a fence around the wire corridor, or choose 'All wires'.")

    cand_mask = finite & writable & np.isin(before, source_classes)
    cand_idx = np.flatnonzero(cand_mask)
    if params.limit_by_height:
        progress(5, 'Wire height check from ground')
        ground_mask = finite & (before == int(ground_class)) if ground_class is not None else np.zeros(len(before), bool)
        ground_idx = np.flatnonzero(ground_mask)
        if len(ground_idx) < 3:
            raise ValueError(
                'Limit result by height requires points in the selected Ground class. '
                'Choose the Ground class or switch Limit result by height off.')
        from .core import _ground_reference_points, _ground_surface_z
        ground_ref = _ground_reference_points(xyz[ground_idx])
        gz = _ground_surface_z(ground_ref, xyz[cand_idx, :2], check_cancel=check_cancel)
        valid = np.isfinite(gz)
        dz = np.where(valid, xyz[cand_idx, 2] - gz, -np.inf)
        keep = valid & (dz >= float(params.min_distance_m) - 1e-9)
        report['height_excluded'] = int((~keep).sum())
        cand_idx = cand_idx[keep]
    report['candidates'] = int(len(cand_idx))
    if len(cand_idx) < 2:
        progress(100, 'Wires classification complete')
        return after, report

    points = xyz[cand_idx]
    progress(15, f'Building wire chains from {len(points):,} points')
    n_comp, labels = _linked_components(points, float(params.spacing_m), check_cancel)
    order = np.argsort(labels, kind='stable')
    sorted_labels = labels[order]
    bounds = np.searchsorted(sorted_labels, np.arange(n_comp + 1))

    accepted_wires = []
    for comp in range(n_comp):
        start, stop = int(bounds[comp]), int(bounds[comp + 1])
        if stop - start < 2:
            continue
        if check_cancel():
            raise InterruptedError('Cancelled; no classes changed.')
        local_idx = order[start:stop]
        fitted = _fit_wire_chain(points[local_idx], params, align_segments)
        if fitted is not None:
            accepted_wires.append(fitted)
        if progress and (comp % 200 == 0):
            progress(15 + int(60 * comp / max(n_comp, 1)),
                     f'Fitting wire chains: {comp:,}/{n_comp:,} chains, '
                     f'{len(accepted_wires):,} wires')
    report['wires'] = len(accepted_wires)
    report['wire_segments'] = int(sum(len(segments) for segments, _ in accepted_wires))
    if accepted_wires:
        progress(80, f'Marking points within {params.tolerance_m:g} m of {len(accepted_wires):,} wires')
        near = _near_wire_segments(points, [s for s, _ in accepted_wires],
                                   float(params.tolerance_m))
        changed_idx = cand_idx[near]
        if len(changed_idx):
            after[changed_idx] = to_class
            report['changed'] = int(len(changed_idx))
    progress(100, 'Wires classification complete')
    return after, report


# ---------------------------------------------------------------------------
# Find Poles (pole library template matching)
# ---------------------------------------------------------------------------
def _group_lean_deg(points):
    z = points[:, 2]
    height = float(z.max() - z.min())
    if height <= 1e-9 or len(points) < 2:
        return 90.0
    edges = np.linspace(float(z.min()), float(z.max()), 9)
    centres = []
    xs = []
    ys = []
    for i in range(8):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 7:
            mask = (z >= lo) & (z <= hi)
        else:
            mask = (z >= lo) & (z < hi)
        if not np.any(mask):
            continue
        sub = points[mask]
        centres.append(float(sub[:, 2].mean()))
        xs.append(float(np.median(sub[:, 0])))
        ys.append(float(np.median(sub[:, 1])))
    if len(centres) < 2:
        return 90.0
    Z = np.asarray(centres)
    zc = Z - Z.mean()
    den = float((zc * zc).sum())
    if den <= 1e-12:
        return 90.0
    sx = float((zc * (np.asarray(xs) - np.mean(xs))).sum() / den)
    sy = float((zc * (np.asarray(ys) - np.mean(ys))).sum() / den)
    return float(np.degrees(np.arctan(np.hypot(sx, sy))))


def _prepare_pole_sample(item):
    sample = np.asarray(item.sample, dtype=float)
    sample = sample[np.isfinite(sample).all(axis=1)]
    if not len(sample):
        return None
    sample = sample.copy()
    sample[:, 2] -= float(sample[:, 2].min())
    width = _xy_diameter(sample[:, :2])
    sample_height = float(sample[:, 2].max())
    maxrad = float(np.hypot(sample[:, 0], sample[:, 1]).max())
    height = float(item.max_height) if item.max_height > 0 else sample_height
    radial = np.hypot(sample[:, 0], sample[:, 1]) / max(width * 0.5, 1e-6)
    radial = np.clip(radial, 0.0, 1.0)
    return dict(item=item, sample=sample, width=width, height=height,
                sample_height=sample_height, maxrad=maxrad, radial=radial,
                n=len(sample))


def _score_pole_angle(angle_deg, group_pts, group_tree, prep, base_xy, base_z,
                      tolerance):
    item = prep['item']
    sample = prep['sample']
    sx, sy, sz = sample[:, 0], sample[:, 1], sample[:, 2] + base_z
    tol = float(tolerance)
    rad = prep['radial']
    ztol = tol * (float(item.center_tol_z) * (1.0 - rad)
                  + float(item.edge_tol_z) * rad)
    ztol = np.maximum(ztol, 1e-6)
    angle = np.radians(float(angle_deg))
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    tx = base_xy[0] + ca * sx - sa * sy
    ty = base_xy[1] + sa * sx + ca * sy
    q = np.column_stack([tx, ty, sz])
    k = min(2, len(group_pts))
    gdist, gidx = group_tree.query(q, k=k, workers=1 if len(q) < 4096 else threads.count())
    if k == 1:
        gdist = gdist[:, None]
        gidx = gidx[:, None]
    gpoints = group_pts[gidx]
    dx = gpoints[..., 0] - tx[:, None]
    dy = gpoints[..., 1] - ty[:, None]
    dz = gpoints[..., 2] - sz[:, None]
    ok = (dx * dx + dy * dy <= tol * tol) & (np.abs(dz) <= ztol[:, None])
    matched_s = ok.any(axis=1)
    matched_n = int(matched_s.sum())
    if matched_n:
        norm = np.sqrt((dx * dx + dy * dy) / (tol * tol)
                       + (dz * dz) / (ztol[:, None] * ztol[:, None]))
        norm = np.where(ok, norm, np.inf)
        dmin = norm.min(axis=1)
        mean_norm = float(np.mean(dmin[matched_s]))
    else:
        mean_norm = 3.0
    sfrac = matched_n / float(prep['n'])

    stree = cKDTree(q)
    ks = min(2, len(q))
    _gd, si = stree.query(group_pts, k=ks, workers=1 if len(group_pts) < 4096 else threads.count())
    if ks == 1:
        si = si[:, None]
    sp = q[si]
    sdx = sp[..., 0] - group_pts[:, 0, None]
    sdy = sp[..., 1] - group_pts[:, 1, None]
    sdz = sp[..., 2] - group_pts[:, 2, None]
    sztol = ztol[si] if ks > 1 else ztol[si[:, 0]][:, None]
    okg = (sdx * sdx + sdy * sdy <= tol * tol) & (np.abs(sdz) <= sztol)
    matched_g = int(okg.any(axis=1).sum())
    gfrac = matched_g / float(len(group_pts))
    score = sfrac + 0.5 * gfrac - 0.02 * min(mean_norm, 3.0)
    return dict(angle_deg=float(angle_deg), score=float(score),
                sample_fraction=float(sfrac), group_fraction=float(gfrac),
                matched_sample=matched_n, matched_group=matched_g,
                mean_norm=float(mean_norm))


def _match_pole_group(group_pts, prep, params, alignment_info):
    base_xy, base_z = prep['base_xy'], prep['base_z']
    group_tree = prep['group_tree']
    tol = float(params.tolerance_m)
    item = prep['item']

    def best_of(angles):
        best = None
        for ang in angles:
            res = _score_pole_angle(ang, group_pts, group_tree, prep,
                                    base_xy, base_z, tol)
            if best is None or res['score'] > best['score']:
                best = res
        return best

    if params.rotation_mode == 'vector' and alignment_info is not None:
        az = float(alignment_info['angle_deg'])
        atol = max(0.0, float(params.angle_tolerance_deg))
        step = 1.0 if atol >= 2.0 else max(0.25, atol / 2.0 if atol > 0 else 1.0)
        offsets = (np.arange(-atol, atol + 1e-9, step) if atol > 0
                   else np.array([0.0]))
        angles = list(az + offsets) + list(az + 180.0 + offsets)
        best = best_of(angles)
    else:
        coarse_step = float(np.clip(
            np.degrees(np.arctan2(2.0 * tol, max(prep['maxrad'], 0.2))),
            3.0, 15.0))
        coarse = np.arange(0.0, 360.0, coarse_step)
        best = best_of(coarse)
        centre = best['angle_deg']
        fine_step = max(0.5, coarse_step / 8.0)
        fine = np.arange(centre - coarse_step, centre + coarse_step + 1e-9, fine_step)
        fine_best = best_of(fine)
        if fine_best['score'] > best['score']:
            best = fine_best
    if best is None:
        return None
    if best['sample_fraction'] * 100.0 + 1e-9 < float(item.require_match):
        return None
    return best


def _pole_group_list(xyz, before, from_classes, params, writable, group_values,
                     check_cancel):
    """Yield (static_points, all_group_indices, group_label).

    With LAS group numbers: groups come from the group attribute; the static
    points are the group points in the From classes and the 'Groups with'
    rule selects eligible groups.  Without group numbers: groups are built
    from the From-class points inside the processing scope with the Group
    distance radius.
    """
    finite = np.isfinite(xyz).all(axis=1)
    from_set = set(map(int, from_classes))
    if group_values is not None:
        gv = np.asarray(group_values)
        if len(gv) == len(before):
            valid = finite & (gv != 0)
            idx = np.flatnonzero(valid)
            if len(idx):
                vals = gv[idx]
                order = np.argsort(vals, kind='stable')
                idx_s = idx[order]
                vals_s = vals[order]
                bounds = np.r_[0, np.flatnonzero(vals_s[1:] != vals_s[:-1]) + 1, len(vals_s)]
                for bi in range(len(bounds) - 1):
                    if check_cancel():
                        return
                    grp = idx_s[int(bounds[bi]):int(bounds[bi + 1])]
                    classes = before[grp]
                    in_from = np.isin(classes, list(from_set))
                    n = len(grp)
                    n_from = int(in_from.sum())
                    if n_from == 0:
                        continue
                    if params.groups_with == 'one':
                        eligible = n_from >= 1
                    elif params.groups_with == 'majority':
                        eligible = n_from * 2 > n
                    else:
                        eligible = n_from == n
                    if not eligible:
                        continue
                    static = xyz[grp[in_from]]
                    if len(static) < 1:
                        continue
                    yield grp, static, f'las:{int(vals_s[bounds[bi]])}'
            return
    # Auto grouping of From-class points in the scope.
    cand = np.flatnonzero(finite & writable & np.isin(before, list(from_set)))
    if len(cand) < 1:
        return
    pts = xyz[cand]
    if len(cand) == 1:
        yield cand, pts, 'auto:0'
        return
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=float(params.group_distance_m), output_type='ndarray')
    if len(pairs):
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                           shape=(len(cand), len(cand)))
        n_comp, labels = connected_components(graph, directed=False)
    else:
        n_comp, labels = len(cand), np.arange(len(cand), dtype=np.int64)
    order = np.argsort(labels, kind='stable')
    bounds = np.searchsorted(labels[order], np.arange(n_comp + 1))
    for comp in range(n_comp):
        if check_cancel():
            return
        start, stop = int(bounds[comp]), int(bounds[comp + 1])
        if stop - start < 3:
            continue
        local = order[start:stop]
        yield cand[local], pts[local], f'auto:{comp}'


def classify_poles_pass(xyz, before, from_classes, params, *, writable=None,
                        ground_class=None, group_values=None, polygons=None,
                        check_cancel=lambda: None,
                        progress=lambda p, t: None):
    """Find Poles classification pass using the pole library."""
    xyz = np.asarray(xyz, dtype=float)
    before = np.asarray(before)
    after = before.copy()
    writable = (np.ones(len(before), dtype=bool) if writable is None
                else np.asarray(writable, dtype=bool))
    if writable.shape != before.shape:
        raise ValueError('The processing scope does not match the cloud.')
    from_set = set(map(int, from_classes))
    if not from_set:
        raise ValueError('Select at least one source class for Poles classification.')

    if params.to_class is not None:
        from .pole_geometry import detect
        if params.to_class == ground_class:
            raise ValueError('Pole and Ground classes must differ.')
        return detect(xyz,before,from_set-{ground_class},params,writable,check_cancel,progress)
    active_items = [item for item in params.items if item.active]
    if not active_items:
        raise ValueError(_NO_ACTIVE_POLE_MESSAGE)
    for item in active_items:
        if item.sample is None or len(np.asarray(item.sample)) == 0:
            detail = item.error or f"OBJECT_LIBRARY/{item.name}.XYZ is missing or empty."
            raise ValueError(f"Pole library item '{item.name or '(unnamed)'}': {detail}")

    prepared = []
    for item in active_items:
        prep = _prepare_pole_sample(item)
        if prep is None:
            raise ValueError(f"Pole library item '{item.name or '(unnamed)'}' has no valid sample points.")
        prepared.append(prep)

    align_segments = _polygon_segments_xy(polygons)
    report = dict(changed=0, poles=0, groups=0, groups_tested=0,
                  items={item.name or f'item{i + 1}': 0 for i, item in enumerate(active_items)},
                  active_items=len(active_items),
                  from_classes=sorted(from_set), ground_class=ground_class)
    if group_values is None and not align_segments and params.rotation_mode == 'vector':
        # Without vector geometry the DLL rotation option is inactive; free is used.
        params = PolesParams(groups_with=params.groups_with,
                             tolerance_m=params.tolerance_m,
                             rotation_mode='free',
                             angle_tolerance_deg=params.angle_tolerance_deg,
                             group_distance_m=params.group_distance_m,
                             items=params.items)

    poles_found = []
    groups = _pole_group_list(xyz, before, from_set, params, writable,
                              group_values, check_cancel)
    for grp_idx, static_pts, label in groups:
        if check_cancel():
            raise InterruptedError('Cancelled; no classes changed.')
        report['groups'] += 1
        if len(static_pts) < 2:
            continue
        zmin = float(static_pts[:, 2].min())
        zmax = float(static_pts[:, 2].max())
        group_height = zmax - zmin
        group_width = _xy_diameter(static_pts[:, :2])
        group_lean = _group_lean_deg(static_pts)
        low_band = max(0.15, 0.12 * max(group_height, 0.0))
        low = static_pts[static_pts[:, 2] <= zmin + low_band]
        if not len(low):
            low = static_pts
        base_xy = np.array([np.median(low[:, 0]), np.median(low[:, 1])], dtype=float)
        group_tree = cKDTree(static_pts)
        alignment_info = None
        if align_segments:
            alignment_info = _nearest_alignment(base_xy, align_segments)

        best = None
        for prep in prepared:
            item = prep['item']
            height = prep['height']
            hv = float(item.height_variation)
            if height > 0:
                if group_height < 0.9 * height - hv - 1e-9:
                    continue
                if group_height > 1.1 * height + hv + 1e-9:
                    continue
            width = prep['width'] if prep['width'] > 0 else max(float(item.diameter), 0.05)
            if width > 0:
                if group_width < 0.65 * width - 1e-9:
                    continue
                if group_width > 2.5 * width + 1e-9:
                    continue
            if item.max_lean_deg > 0 and group_lean > item.max_lean_deg + 1e-9:
                continue
            if item.alignment in (1, 2):
                if alignment_info is None:
                    continue
                ab = alignment_info['b'] - alignment_info['a']
                v = base_xy - alignment_info['a']
                cross = float(ab[0] * v[1] - ab[1] * v[0])
                if abs(cross) <= 1e-9:
                    continue
                # alignment == 1: alignment is left of the object -> object right.
                if item.alignment == 1 and cross > 0:
                    continue
                if item.alignment == 2 and cross < 0:
                    continue
            report['groups_tested'] += 1
            prep_for_group = dict(prep)
            prep_for_group['base_xy'] = base_xy
            prep_for_group['base_z'] = zmin
            prep_for_group['group_tree'] = group_tree
            match = _match_pole_group(static_pts, prep_for_group, params, alignment_info)
            if match is None:
                continue
            if best is None or match['score'] > best['match']['score'] + 1e-12:
                best = dict(prep=prep_for_group, match=match)
        if best is not None:
            item = best['prep']['item']
            target = int(item.to_class)
            changed = grp_idx[writable[grp_idx] & (after[grp_idx] != target)]
            if len(changed):
                after[changed] = target
                report['changed'] += len(changed)
            report['poles'] += 1
            key = item.name or 'item'
            report['items'][key] = report['items'].get(key, 0) + 1
            poles_found.append(dict(group=str(label), item=key, to_class=target,
                                    score=float(best['match']['score']),
                                    angle_deg=float(best['match']['angle_deg']),
                                    sample_fraction=float(best['match']['sample_fraction'])))
    report['fitted'] = len(poles_found)
    progress(100, f'Poles classification complete: {report["poles"]:,} poles')
    return after, report
