"""Cross-section of a pole shaft, whatever its shape.

The width is read from where the returns around the axis stop, so no radius is
assumed. The model (circle, rectangle, polygon or irregular) is chosen by the
residual of the observed points plus a penalty per parameter; it describes the
pole in the report and never creates or moves a point.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

MAX_HALF_WIDTH_M = 0.40


def shaft_width(radial, hag):
    """Radius enclosing the shaft: the first clear gap in the radial density.

    Only the middle of the structure is used, away from ground clutter and
    crossarms.
    """
    top = float(np.percentile(hag[radial <= 0.35], 95)) if np.any(radial <= 0.35) else float(hag.max())
    middle = radial[(hag >= 0.25 * top) & (hag <= 0.75 * top) & (radial <= 1.0)]
    if len(middle) < 8:
        middle = radial[radial <= 1.0]
    if not len(middle):
        return 0.2
    count, edges = np.histogram(middle, bins=20, range=(0.0, 1.0))
    total = 0
    for i, n in enumerate(count):
        total += n
        # A gap: two nearly empty 5 cm rings once most of the core is inside.
        if (total >= 0.4 * count[:12].sum() and i + 2 < len(count)
                and count[i + 1] + count[i + 2] <= 0.04 * total):
            return float(np.clip(edges[i + 1] + 0.04, 0.14, MAX_HALF_WIDTH_M))
    return 0.3


def _segment_distance(points, loop):
    a, b = loop, np.roll(loop, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum('nki,ki->nk', points[:, None, :] - a, ab)
                / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points[:, None, :] - (a + t[:, :, None] * ab), axis=2).min(axis=1)


def _circle(points):
    centre = points.mean(axis=0)
    for _ in range(3):
        offset = points - centre
        design = np.column_stack([2.0 * offset, np.ones(len(offset))])
        value = (offset * offset).sum(axis=1)
        residual = np.abs(np.linalg.norm(offset, axis=1)
                          - np.median(np.linalg.norm(offset, axis=1)))
        weight = 1.0 / np.maximum(residual, 0.01)
        solved = np.linalg.lstsq(design * weight[:, None], value * weight, rcond=None)[0]
        centre = centre + solved[:2]
    radius = np.linalg.norm(points - centre, axis=1)
    middle = float(np.median(radius))
    return np.abs(radius - middle), 2.0 * middle


def cross_section(points, offsets):
    """dict(shape, size_m, residual_m) for one shaft."""
    step = max(1, len(offsets) // 1500)
    p = offsets[::step]
    result = dict(shape='irregular', size_m=float(2.0 * np.percentile(np.linalg.norm(p, axis=1), 95)),
                  residual_m=None)
    if len(p) < 30:
        result['shape'] = 'sparse'
        return result
    try:
        hull = p[ConvexHull(p).vertices]
    except QhullError:
        return result
    if np.ptp(p, axis=0).max() < 0.08:
        result['shape'] = 'thin'
        return result
    models = []
    residual, size = _circle(p)
    models.append(('circle', residual, size, 3))
    # Smallest rectangle over the hull edge directions.
    best = None
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        edge = b - a
        edge = edge / max(np.linalg.norm(edge), 1e-12)
        frame = np.column_stack([edge, [-edge[1], edge[0]]])
        turned = p @ frame
        low, high = np.percentile(turned, [1, 99], axis=0)
        area = float(np.prod(high - low))
        if best is None or area < best[0]:
            best = (area, turned, low, high)
    _area, turned, low, high = best
    loop = np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])
    sides = high - low
    name = 'square' if min(sides) >= 0.8 * max(sides) else 'rectangle'
    models.append((name, _segment_distance(turned, loop), float(max(sides)), 5))
    # Polygon with the fewest hull corners that keeps the outline.
    corners = hull.copy()
    perimeter = np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1).sum()
    while len(corners) > 3:
        before, after = np.roll(corners, 1, axis=0), np.roll(corners, -1, axis=0)
        chord = after - before
        lift = np.abs(chord[:, 0] * (corners - before)[:, 1] - chord[:, 1] * (corners - before)[:, 0]) \
            / np.maximum(np.linalg.norm(chord, axis=1), 1e-12)
        weakest = int(np.argmin(lift))
        if lift[weakest] > 0.02 * perimeter or len(corners) > 8 and lift[weakest] > 0:
            if len(corners) <= 8:
                break
        corners = np.delete(corners, weakest, axis=0)
    name = {3: 'triangle', 4: 'quadrilateral', 6: 'hexagon', 8: 'octagon'}.get(len(corners), 'polygon')
    models.append((name, _segment_distance(p, corners), float(np.ptp(corners, axis=0).max()),
                   2 * len(corners)))
    scored = sorted((float(np.median(r)) + 0.0015 * k, n, float(np.median(r)), s)
                    for n, r, s, k in models)
    _score, name, residual, size = scored[0]
    # Filled returns (both faces of an H, noise) fit no outline well.
    if residual <= max(0.025, 0.12 * result['size_m']):
        result.update(shape=name, size_m=size)
    result['residual_m'] = residual
    return result
