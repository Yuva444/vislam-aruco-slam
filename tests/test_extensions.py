"""Uncertainty / consistency, heading observability, auto marker placement, experiment lab, camera view, multi-room."""
import numpy as np
from vislam.analysis import consistency, cov_ellipse, heading_error_deg, nees
from vislam.camera_view import frame_view
from vislam.lab import NO_GATE, run_sweep, summarise
from vislam.paths import PRESETS, ROOM, ROOM_PATHS, ROOM_PRESETS, rect_poly, validate_path
from vislam.pipeline import run_method
from vislam.placement import auto_place, coverage, path_coverage_stats
from vislam.sim import SimConfig, simulate

ROOM_R = rect_poly(ROOM)
WALK = PRESETS["Rectangle loop"]


def test_filters_store_covariance_and_nees_is_computable():
    ds = simulate(SimConfig(path="rect", seed=0))
    tr = run_method(ds, "VIO + anchors (EKF)")[0]
    assert tr.pos_cov.shape == (len(ds.cam_t), 3, 3)
    q = nees(tr, ds)
    assert np.isfinite(q[tr.ok]).all() and (q[tr.ok] >= 0).all()
    c = consistency(tr, ds)
    assert c["mean_nees"] > 0 and 0 <= c["inside_band"] <= 1 and c["verdict"]
    # a perfect estimate is perfectly "consistent" (NEES = 0) - sanity check of the formula
    tr.p = ds.gt_p.copy()
    assert np.nanmax(nees(tr, ds)) < 1e-9
    assert run_method(ds, "VIO + landmarks (graph SLAM)")[0].pos_cov is None


def test_cov_ellipse_axes():
    el = cov_ellipse(np.diag([4.0, 1.0]), n_sigma=1)
    assert np.isclose(np.abs(el[:, 0]).max(), 2.0, atol=1e-2) and np.isclose(np.abs(el[:, 1]).max(), 1.0, atol=1e-2)


def test_markers_make_heading_observable():
    ds = simulate(SimConfig(path="rect", seed=2, laps=2))
    vio = np.abs(heading_error_deg(run_method(ds, "VIO")[0], ds))
    anc = np.abs(heading_error_deg(run_method(ds, "VIO + anchors (EKF)")[0], ds))
    assert np.nanmean(anc) < np.nanmean(vio)


def test_auto_place_covers_the_walk():
    mk = auto_place(ROOM_R, WALK, 4)
    assert len(mk) == 4 and len({m[0] for m in mk}) == 4
    st = path_coverage_stats(ROOM_R, WALK, mk)
    assert st["seen_two"] > 0.9
    assert path_coverage_stats(ROOM_R, WALK, auto_place(ROOM_R, WALK, 2))["seen_two"] < st["seen_two"]
    # markers sit on the walls and face into the room
    for _, x, y, nx, ny, _ in mk:
        assert min(x, y, ROOM[0] - x, ROOM[1] - y) < 1e-6
        assert 0 < x + 0.1 * nx < ROOM[0] and 0 < y + 0.1 * ny < ROOM[1]


def test_lab_sweep_shapes_and_gating_toggle():
    base = SimConfig(path=[tuple(p) for p in WALK], room_poly=tuple(map(tuple, ROOM_R)))
    df = run_sweep(base, "outliers", ROOM_R, WALK, values=[0.0, 0.1], seeds=(0,), methods=("VIO + anchors (EKF)",))
    assert set(df.method) == {"VIO + anchors (EKF)", NO_GATE} and len(df) == 4
    sm = summarise(df)
    assert {"ate_mean", "fail_rate"} <= set(sm.columns)
    m = run_sweep(base, "markers", ROOM_R, WALK, values=[3], seeds=(0,), methods=("VIO + anchors (EKF)",))
    assert np.isfinite(m.ate_m).all()


def test_synthetic_camera_view_shows_logged_detections():
    ds = simulate(SimConfig(path="rect", seed=0))
    f = int(np.bincount(ds.obs_frame).argmax())
    img, dets, kind = frame_view(ds, f)
    assert kind == "synthetic" and img.shape == (480, 640, 3)
    assert sorted(d["id"] for d in dets) == sorted(ds.obs_id[ds.obs_frame == f].tolist())
    none = next(k for k in range(len(ds.cam_t)) if k not in set(ds.obs_frame.tolist()))
    assert frame_view(ds, none)[1] == []


def test_two_room_preset_and_doorway_blocks_view():
    room = ROOM_PRESETS["Two rooms + doorway"]
    walk = ROOM_PATHS["Two rooms + doorway"]
    assert validate_path(walk, poly=room) == ([], [])
    marker_in_b = [0, 11.2, 4.0, -1.0, 0.0, 1.4]                     # far wall of the second room
    assert coverage([(1.5, 2.5)], [marker_in_b], room)[0] == 0       # hidden behind the partition wall
    assert coverage([(9.0, 3.0)], [marker_in_b], room)[0] == 1
