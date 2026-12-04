"""Marker visibility model and automatic ("optimal") marker placement on the walls of any room polygon.

The visibility model is the one the simulator uses (vislam/sim.py), seen from above: a marker counts as seen from a
floor point when it is within range, faces the camera within the incidence limit and no wall lies in between.  The
camera's field of view is ignored here because the handheld camera sweeps left/right while walking."""
import numpy as np
from .paths import _crosses, path_curve, poly_ccw

CAM_Z, MAX_RANGE, MAX_INC_DEG = 1.5, 3.5, 70.0


def visible(points, marker, room=None, max_range=MAX_RANGE, max_inc_deg=MAX_INC_DEG, cam_z=CAM_Z):
    """Bool array: can each floor point (N,2) see marker = (id, x, y, nx, ny, z)?"""
    P = np.atleast_2d(np.asarray(points, float))
    _, mx, my, nx, ny, mz = marker
    d = np.column_stack([P[:, 0] - mx, P[:, 1] - my, np.full(len(P), cam_z - mz)])
    r = np.linalg.norm(d, axis=1)
    ok = (r > 0.3) & (r < max_range) & ((d[:, 0] * nx + d[:, 1] * ny) / np.maximum(r, 1e-9) >= np.cos(np.radians(max_inc_deg)))
    if room is not None and ok.any():
        R = np.asarray(room, float)
        walls = list(zip(R, np.roll(R, -1, 0)))
        m = (mx + 0.02 * nx, my + 0.02 * ny)
        for k in np.where(ok)[0]:
            if any(_crosses(P[k], m, a, b) for a, b in walls):
                ok[k] = False
    return ok


def coverage(points, markers, room=None):
    """Number of markers visible from each point."""
    P = np.atleast_2d(np.asarray(points, float))
    return np.sum([visible(P, m, room) for m in markers], axis=0) if markers else np.zeros(len(P), int)


def wall_candidates(room, step=0.25, corner_gap=0.3):
    """Candidate marker spots along all walls: rows (x, y, nx, ny)."""
    P = poly_ccw(room)
    out = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.linalg.norm(b - a)
        if L < 2 * corner_gap:
            continue
        d = (b - a) / L
        for s in np.arange(corner_gap, L - corner_gap + 1e-9, step):
            out.append((*(a + d * s), -d[1], d[0]))
    return np.array(out)


def auto_place(room, wp, n, want=2, heights=(1.2, 1.3, 1.4, 1.5, 1.6, 1.7), min_gap=0.6, start_id=0):
    """Greedy marker placement for a given walk.

    Every point of the smoothed path wants to see `want` markers (2 = a pose can always be cross-checked).  Each step
    adds the wall spot that most increases sum_k min(count_k, want), breaking ties by how many path points see it
    at all and by distance to markers already placed.  Returns marker rows [id, x, y, nx, ny, z]."""
    C = wall_candidates(room)
    pts = path_curve(np.asarray(wp, float), 160) if len(wp) >= 2 else np.asarray(wp, float).reshape(-1, 2)
    V = np.array([visible(pts, (0, c[0], c[1], c[2], c[3], 1.4), room) for c in C])     # (n_cand, n_pts)
    count = np.zeros(len(pts))
    chosen = []
    for k in range(int(n)):
        gain = (np.minimum(count + V, want) - np.minimum(count, want)).sum(1).astype(float)
        gain += 1e-3 * V.sum(1)
        if chosen:
            dmin = np.min(np.linalg.norm(C[:, None, :2] - C[chosen][None, :, :2], axis=2), axis=1)
            gain[dmin < min_gap] = -np.inf
            gain += 1e-6 * dmin
        j = int(np.argmax(gain))
        if not np.isfinite(gain[j]):
            break
        chosen.append(j)
        count += V[j]
    return [[start_id + k, round(float(C[j, 0]), 3), round(float(C[j, 1]), 3), float(C[j, 2]), float(C[j, 3]),
             heights[k % len(heights)]] for k, j in enumerate(chosen)]


def path_coverage_stats(room, wp, markers):
    pts = path_curve(np.asarray(wp, float), 160)
    c = coverage(pts, markers, room)
    return {"seen_any": float(np.mean(c >= 1)), "seen_two": float(np.mean(c >= 2)), "mean_visible": float(np.mean(c))}
