"""Markers placed by the user in the dashboard's room editor reach the simulator and the ground-truth map."""
import numpy as np
from vislam.sim import SimConfig, simulate


def test_custom_marker_slots_are_used():
    slots = {3: (2.0, 5.0, 0.0, -1.0, 1.4), 11: (6.0, 2.5, -1.0, 0.0, 1.3)}
    ds = simulate(SimConfig(path="rect", slots=slots, marker_ids=tuple(sorted(slots)), seed=1))
    assert set(ds.map_gt) == {3, 11}
    assert np.allclose(ds.map_gt[3][:3, 3], [2.0, 5.0, 1.4])
    assert np.allclose(ds.map_gt[11][:3, 3], [6.0, 2.5, 1.3])
    assert set(np.unique(ds.obs_id)) <= {3, 11} and len(ds.obs_id) > 0
    assert ds.meta["config"]["slots"] == {3: [2.0, 5.0, 0.0, -1.0, 1.4], 11: [6.0, 2.5, -1.0, 0.0, 1.3]}


def test_walls_of_a_custom_room_block_the_view():
    """L-shaped room: a marker in the far end of one arm cannot be seen from the other arm."""
    from vislam.paths import ROOM_PRESETS, inside_room, random_path, validate_path, wall_markers
    room = ROOM_PRESETS["L-shaped room"]                       # (0,0)-(8,0)-(8,4)-(4,4)-(4,7)-(0,7)
    slots = {0: (2.0, 7.0, 0.0, -1.0, 1.4)}                   # top wall of the vertical arm, faces down
    path = [(7.0, 1.0), (7.3, 3.3), (5.5, 3.4)]                # right end of the horizontal arm: the inner corner hides it
    assert not validate_path(path, poly=room)[0]
    cfg = dict(path=path, slots=slots, marker_ids=(0,), seed=0, p_miss=0.0, max_range=20.0, max_incidence_deg=89.0, fov_deg=180.0)
    blocked = simulate(SimConfig(room_poly=tuple(room), **cfg))
    free = simulate(SimConfig(**cfg))
    assert len(blocked.obs_id) == 0 < len(free.obs_id)
    assert blocked.meta["room_poly"] == [list(map(float, q)) for q in room]
    # helpers used by the dashboard work for non-rectangular rooms
    assert not inside_room((6.0, 6.0), room) and inside_room((2.0, 6.0), room, 0.5)
    wp = random_path(3, 6, True, poly=room)
    assert all(inside_room(p, room, 0.5) for p in wp)
    assert all(inside_room((m[1] + 0.05 * m[3], m[2] + 0.05 * m[4]), room) for m in wall_markers(room))   # normals point inward
