"""Tests for real-data support: position-only metrics and the real-experiment batch script."""
import os, subprocess, sys
from vislam.sim import simulate, SimConfig
from vislam.pipeline import run_filter
from vislam.metrics import traj_metrics

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_rotation_metric_skipped_without_heading_gt():
    ds = simulate(SimConfig(path="L", laps=1, seed=0))
    tr = run_filter(ds, ds.map_gt, True)
    assert "rot_rmse_deg" in traj_metrics(tr, ds)                 # simulator has full GT
    ds.meta["gt_has_rotation"] = False                            # what make_dataset.py sets for tape-measured GT
    m = traj_metrics(tr, ds)
    assert "rot_rmse_deg" not in m and "ate_rmse_m" in m


def test_real_batch_script(tmp_path):
    root, out = tmp_path / "data", tmp_path / "out"
    simulate(SimConfig(path="L", laps=1, seed=1, name="e1")).save(str(root / "room_E1_simple_r1"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "run_real_experiments.py"),
                        "--root", str(root), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = (out / "RESULTS_REAL.md").read_text(encoding="utf-8")
    assert "E1_simple_path" in text and "±" in text


def test_real_batch_script_no_data_fails_cleanly(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "run_real_experiments.py"),
                        "--root", str(tmp_path), "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert r.returncode != 0 and "No recordings found" in (r.stderr + r.stdout)


def test_prefix_and_simulated_label(tmp_path):
    root, out = tmp_path / "data", tmp_path / "out"
    simulate(SimConfig(path="L", laps=1, seed=1, name="e1")).save(str(root / "sim_E1_simple_r1"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "run_real_experiments.py"), "--root", str(root),
                        "--out", str(out), "--prefix", "sim", "--label", "simulated"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "SIMULATED" in (out / "RESULTS_SIM.md").read_text(encoding="utf-8")
