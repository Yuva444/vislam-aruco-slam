"""User-designed rooms and walking paths for the simulator: waypoints -> smooth curve, validation, random generation.

The curve is built exactly like the simulator builds the walk (natural cubic spline over chord length), so the
preview in the dashboard is the path the simulated person will really follow.  A room is any simple polygon
(list of (x, y) corners in metres); the default is the 6 x 5 m rectangle the experiments use."""
import numpy as np
from scipy.interpolate import CubicSpline

ROOM = (6.0, 5.0)

PRESETS = {
    "Rectangle loop": [(1.5, 1.5), (4.5, 1.5), (4.5, 3.5), (1.5, 3.5), (1.5, 1.5)],
    "L-shape": [(1.5, 1.5), (4.5, 1.5), (4.5, 3.8)],
    "Zig-zag": [(1.0, 1.0), (2.5, 3.8), (3.5, 1.0), (5.0, 3.8)],
    "S-curve": [(1.0, 1.0), (2.0, 3.6), (3.2, 1.6), (4.2, 3.8), (5.0, 2.2)],
    "Triangle loop": [(1.5, 1.2), (4.8, 1.8), (3.0, 3.9), (1.5, 1.2)],
}




def rect_poly(room=ROOM):
    return [(0.0, 0.0), (float(room[0]), 0.0), (float(room[0]), float(room[1])), (0.0, float(room[1]))]


ROOM_PRESETS = {
    "Rectangle 6 × 5 m": rect_poly((6, 5)),
    "Large hall 10 × 7 m": rect_poly((10, 7)),
    "L-shaped room": [(0, 0), (8, 0), (8, 4), (4, 4), (4, 7), (0, 7)],
    "T-shaped room": [(3, 0), (6, 0), (6, 3), (9, 3), (9, 6), (0, 6), (0, 3), (3, 3)],
    "U-shaped room": [(0, 0), (9, 0), (9, 7), (6.5, 7), (6.5, 3), (2.5, 3), (2.5, 7), (0, 7)],
    "Corridor 12 × 2.5 m": rect_poly((12, 2.5)),
    "Two rooms + doorway": [(0, 0), (5, 0), (5, 1.8), (6.2, 1.8), (6.2, 0), (11.2, 0), (11.2, 5), (6.2, 5), (6.2, 3.2),
                            (5, 3.2), (5, 5), (0, 5)],
}
# walks that suit a room preset better than a random one (e.g. one that actually goes through the doorway)
ROOM_PATHS = {
    "Two rooms + doorway": [(1.2, 3.8), (1.4, 1.4), (3.8, 1.5), (5.6, 2.5), (7.4, 2.6), (9.8, 1.4), (10.0, 3.8), (7.6, 4.0)],
}


def poly_ccw(poly):
    """Corners as an (N,2) array in counter-clockwise order (so the inward wall normal is the left normal)."""
    P = np.asarray(poly, float)
    area2 = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if area2 > 0 else P[::-1].copy()


def poly_area(poly):
    P = np.asarray(poly, float)
    return 0.5 * abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def point_in_poly(p, poly):
    x, y, inside = p[0], p[1], False
    P = np.asarray(poly, float)
    for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, 0)):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def wall_distance(p, poly):
    """Distance from point p to the nearest wall of the room."""
    P = np.asarray(poly, float)
    A, B = P, np.roll(P, -1, 0)
    d = B - A
    L2 = np.maximum((d ** 2).sum(1), 1e-12)
    t = np.clip(((np.asarray(p, float) - A) * d).sum(1) / L2, 0, 1)
    return float(np.min(np.linalg.norm(A + t[:, None] * d - p, axis=1)))


def inside_room(p, poly, margin=0.0):
    return point_in_poly(p, poly) and wall_distance(p, poly) >= margin


def wall_markers(poly, spacing=2.75, start_id=0):
    """Markers evenly spread along the walls: rows [id, x, y, nx, ny, z] (normal points into the room)."""
    P = poly_ccw(poly)
    A, B = P, np.roll(P, -1, 0)
    L = np.linalg.norm(B - A, axis=1)
    per = L.sum()
    n = max(3, int(round(per / spacing)))
    rows, k = [], start_id
    for j in range(n):
        s = (j + 0.5) * per / n
        e = int(np.searchsorted(np.cumsum(L), s, side="right"))
        e = min(e, len(L) - 1)
        if L[e] < 0.5:
            continue
        u = np.clip(s - (np.cumsum(L)[e] - L[e]), 0.25, L[e] - 0.25)
        d = (B[e] - A[e]) / L[e]
        x, y = A[e] + u * d
        rows.append([k, round(float(x), 3), round(float(y), 3), float(-d[1]), float(d[0]), round(1.2 + 0.1 * (k % 6), 2)])
        k += 1
    return rows


def path_length(wp):
    wp = np.asarray(wp, float)
    return float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum()) if len(wp) > 1 else 0.0


def path_curve(wp, n=300):
    """Points (n,2) of the smooth path through the waypoints."""
    wp = np.asarray(wp, float)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))]
    return CubicSpline(u, wp, bc_type="natural")(np.linspace(0, u[-1], n))


def validate_path(wp, room=ROOM, margin=0.5, min_length=3.0, max_length=60.0, poly=None):
    """Returns (errors, warnings): errors block the simulation, warnings are advice.  poly = room corners (default: room rectangle)."""
    errors, warnings = [], []
    poly = rect_poly(room) if poly is None else poly
    try:
        wp = np.asarray(wp, float)
    except (TypeError, ValueError):
        return ["Waypoints must be numbers."], []
    if wp.ndim != 2 or wp.shape[1] != 2 or len(wp) < 2:
        return ["Add at least 2 waypoints (x and y)."], []
    if not np.isfinite(wp).all():
        return ["Some waypoints are empty - fill in or delete those rows."], []
    out = [i for i, p in enumerate(wp) if not inside_room(p, poly, margin)]
    if out:
        errors.append(f"Waypoint(s) {', '.join(str(i + 1) for i in out)} are too close to a wall or outside the room: "
                      f"keep every waypoint at least {margin:g} m inside the walls.")
    if (np.linalg.norm(np.diff(wp, axis=0), axis=1) < 0.05).any():
        errors.append("Two consecutive waypoints are (almost) identical - remove one.")
    if errors:
        return errors, warnings
    L = path_length(wp)
    if L < min_length:
        errors.append(f"The path is only {L:.1f} m long - make it at least {min_length:g} m so there is something to estimate.")
    if L > max_length:
        warnings.append(f"A {L:.0f} m path will take a while to simulate and analyse.")
    c = path_curve(wp)
    if not all(inside_room(p, poly, 0.25) for p in c):
        warnings.append("The smoothed path swings very close to a wall or outside the room between two waypoints - "
                        "add a waypoint there or soften the sharp turn.")
    return errors, warnings


def _crosses(a, b, c, d):
    """True if segment ab properly intersects segment cd."""
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def self_intersects(wp):
    wp = np.asarray(wp, float)
    n = len(wp) - 1
    return any(_crosses(wp[i], wp[i + 1], wp[j], wp[j + 1]) for i in range(n) for j in range(i + 2, n))


def _segment_inside(a, b, poly, margin):
    n = max(2, int(np.linalg.norm(b - a) / 0.2))
    return all(inside_room(a + (b - a) * k / n, poly, margin) for k in range(n + 1))


def random_path(seed, n_points=5, closed=False, room=ROOM, margin=0.9, min_step=1.3, max_step=3.2, tries=2000, poly=None):
    """Random valid walk inside the room (any polygon).  Deterministic for a given seed.  closed=True returns to the start."""
    rng = np.random.default_rng(seed)
    poly = rect_poly(room) if poly is None else poly
    P = np.asarray(poly, float)
    lo, hi = P.min(0) + margin, P.max(0) - margin
    if (hi <= lo).any():
        raise RuntimeError("the room is too narrow for a random path")
    for _ in range(tries):
        for _ in range(60):
            first = rng.uniform(lo, hi)
            if inside_room(first, poly, margin):
                break
        else:
            continue
        pts = [first]
        for _ in range(n_points - 1):
            for _ in range(60):
                p = rng.uniform(lo, hi)
                if (min_step <= np.linalg.norm(p - pts[-1]) <= max_step and all(np.linalg.norm(p - q) > 0.8 for q in pts[:-1])
                        and inside_room(p, poly, margin) and _segment_inside(pts[-1], p, poly, 0.5)):
                    pts.append(p)
                    break
            else:
                break
        if len(pts) < n_points:
            continue
        if closed:
            if not _segment_inside(pts[-1], pts[0], poly, 0.5):
                continue
            pts.append(pts[0].copy())
        wp = np.round(np.array(pts), 2)
        errs, warns = validate_path(wp, margin=0.5, poly=poly)
        if not errs and not warns and not self_intersects(wp):
            return wp
    raise RuntimeError("could not generate a random path in this room; try fewer nodes")
