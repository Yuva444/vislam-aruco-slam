"""Batch-process REAL recordings (handout section 8) through the same methods as the simulator study.

Expected layout (one folder per recording, made with scripts/make_dataset.py; repeats = extra folders):

  data/room_E1_simple_r1/      data/room_E1_simple_r2/ ...      E1 simple path
  data/room_E2_markerloss_r1/                                   E2 marker-loss path
  data/room_E3_loop_r1/                                         E3 closed loop (also builds the saved map)
  data/room_E4_reloc_r1/                                        E4 new run, different start, saved map
  data/room_E5_difficult_r1/                                    E5 difficult condition

A folder is matched by the pattern  <prefix>_E<n>*  (default prefix "room"; use --prefix sim for the simulated
suite made by scripts/generate_sim_suite.py).  Each folder should contain
imu.csv, cam_times.csv, markers.csv, meta.json and, for anchors/metrics, map_gt.json and gt.csv.

  python experiments/run_real_experiments.py [--root data] [--out results/real] [--map saved_map.json]
  python experiments/run_real_experiments.py --prefix sim --label simulated --out results/sim_suite

Methods per run: IMU only | VIO | VIO + anchors (needs map_gt.json) | VIO + landmarks (graph SLAM).
E4 instead runs: Relocalisation (map + EKF) | VIO.  The E4 map is the graph-SLAM map estimated on E3 (saved to
<out>/map_saved.json) unless --map is given.  NOTE: E4 ground truth must be expressed in the same room frame as that map.
Metrics that need ground truth are skipped (and listed as '–') when gt.csv is missing."""
import argparse, glob, json, os, sys, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from run_experiments import summarise, write_markdown, M_IMU, M_VIO, M_EKF, M_SLAM, M_REL
from vislam.dataset import Dataset, save_map, load_map
from vislam.pipeline import run_filter, run_slam, initial_pose
from vislam.metrics import traj_metrics, map_metrics, detection_stats
from vislam import viz

EXPERIMENTS = {"E1_simple_path": "E1", "E2_marker_loss": "E2", "E3_closed_loop": "E3",
               "E4_relocalisation": "E4", "E5_difficult": "E5"}


def run_standard(ds):
    trajs = {M_IMU: run_filter(ds, None, False), M_VIO: run_filter(ds, None, True)}
    if ds.map_gt:
        trajs[M_EKF] = run_filter(ds, ds.map_gt, True)
    mk, info = None, None
    try:
        trajs[M_SLAM], mk, info = run_slam(ds)
    except Exception:                                   # e.g. too few detections for the graph
        print("  graph SLAM failed on this run:\n" + traceback.format_exc(limit=2))
    res = {k: traj_metrics(t, ds) | {"runtime_s": t.stats.get("runtime_s")} for k, t in trajs.items()}
    if mk and ds.map_gt and M_SLAM in res:
        res[M_SLAM] |= map_metrics(mk, ds.map_gt)
    if M_EKF in res:
        res[M_EKF]["gated_updates"] = trajs[M_EKF].stats["gated"]
    return res, trajs, mk


def run_reloc(ds, saved_map, nominal_start=None):
    """Relocalise from the first sighting of a map marker; the VIO baseline *assumes* the user starts where the
    mapping run (E3) started (nominal_start), which is wrong when the new run begins elsewhere."""
    rel = run_filter(ds, saved_map, True, init_from_marker=True)
    base = run_filter(ds, None, True, init_pose=nominal_start)
    res = {M_REL: traj_metrics(rel, ds) | {"reloc_time_s": rel.stats["reloc_time_s"], "runtime_s": rel.stats["runtime_s"]},
           M_VIO: traj_metrics(base, ds) | {"runtime_s": base.stats["runtime_s"]}}
    return res, {M_REL: rel, M_VIO: base}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--out", default="results/real")
    ap.add_argument("--map", help="saved marker map for E4 (default: map estimated on E3)")
    ap.add_argument("--prefix", default="room", help="folder prefix: <prefix>_E1*, <prefix>_E2* ... (default: room)")
    ap.add_argument("--label", default="real", choices=["real", "simulated"], help="only changes the report title/file name")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allres, saved_map, nominal_start = {}, (load_map(a.map) if a.map else None), None
    for name, eid in EXPERIMENTS.items():               # E3 runs before E4 (dict order) so its map is available
        pattern = os.path.join(a.root, f"{a.prefix}_{eid}*")
        folders = sorted(p for p in glob.glob(pattern) if os.path.isdir(p))
        if not folders:
            print(f"{name}: no folder matching {pattern} - skipped"); continue
        if name == "E4_relocalisation" and saved_map is None:
            print(f"{name}: no saved map (run E3 first or pass --map) - skipped"); continue
        per, first = [], None
        for f in folders:
            print(f"{name}: {f}")
            ds = Dataset.load(f)
            res, trajs, mk = run_reloc(ds, saved_map, nominal_start) if name == "E4_relocalisation" else run_standard(ds)
            per.append(res)
            if first is None:
                first = (ds, trajs, mk)
                if name == "E3_closed_loop":
                    nominal_start = initial_pose(ds)             # the room frame is anchored at the E3 start pose
                if name == "E3_closed_loop" and mk and saved_map is None:
                    saved_map = mk
                    save_map(f"{a.out}/map_saved.json", mk, ds.meta.get("marker_size", 0.0))
        ds, trajs, mk = first
        keys = set.intersection(*[set(r) for r in per])      # methods present in every repeat
        per = [{m: r[m] for m in r if m in keys} for r in per]
        allres[name] = {"summary": summarise(per), "dataset": detection_stats(ds), "n_runs": len(per), "runs": folders}
        if ds.gt_p is not None:
            viz.plot_scene(ds, trajs, mk, f"{a.out}/{name}_map.png", name.replace("_", " "))
            viz.plot_errors(ds, trajs, f"{a.out}/{name}_error.png", name.replace("_", " "))
    if not allres:
        sys.exit(f"No recordings found under {a.root}/ (expected folders like {a.prefix}_E1_simple_r1).")
    json.dump(allres, open(f"{a.out}/metrics.json", "w", encoding="utf-8"), indent=2, default=float)
    kind = "Real-data" if a.label == "real" else "SIMULATED (not real-world)"
    write_markdown(allres, 0, f"{a.out}/RESULTS_{'REAL' if a.label == 'real' else 'SIM'}.md",
                   title=f"# {kind} experiment results (mean ± std over repeated runs; std = 0 for a single run)\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
