"""Experiment lab: repeatable parameter sweeps on a user-designed room, walk and marker layout.

Each sweep changes one factor, re-simulates the walk with several noise seeds and runs the estimators, so the
effect of the factor can be told apart from noise.  Results come back as a tidy table (one row per run)."""
from dataclasses import replace
import numpy as np
import pandas as pd
from .ekf import EKFConfig
from .metrics import traj_metrics
from .paths import path_length
from .pipeline import run_method
from .placement import auto_place
from .sim import SimConfig, simulate

NO_GATE = "VIO + anchors, χ² gate OFF"
SWEEPS = {
    "markers": dict(label="Number of markers (auto-placed)", values=[2, 3, 4, 6, 8, 10], unit="markers",
                    question="How many markers does this room need? (sparse vs dense)"),
    "blackout": dict(label="Marker blackout length", values=[0, 3, 6, 9, 12, 15], unit="s",
                     question="How long can the system go without seeing any marker?"),
    "speed": dict(label="Walking speed", values=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4], unit="m/s",
                  question="Does walking faster hurt? (fewer frames per metre, more motion)"),
    "outliers": dict(label="False marker detections", values=[0.0, 0.01, 0.02, 0.05, 0.1], unit="per frame",
                     question="What do false detections do, and does χ² gating protect the filter?"),
}


def _config(base, kind, v, room, wp):
    cfg = replace(base)
    if kind == "markers":
        mk = auto_place(room, wp, int(v))
        cfg = replace(cfg, slots={int(m[0]): tuple(m[1:6]) for m in mk}, marker_ids=tuple(int(m[0]) for m in mk))
    elif kind == "blackout":
        dur = path_length(wp) / cfg.speed + cfg.ramp
        t0 = max(1.0, (dur - v) / 2)
        cfg = replace(cfg, blackouts=((t0, t0 + v),) if v > 0 else ())
    elif kind == "speed":
        cfg = replace(cfg, speed=float(v))
    elif kind == "outliers":
        cfg = replace(cfg, p_outlier=float(v))
    return cfg


def run_sweep(base: SimConfig, kind, room, wp, values=None, seeds=(0, 1, 2), methods=("VIO", "VIO + anchors (EKF)"),
              fail_m=0.5, progress=None):
    """Run a sweep.  Returns a DataFrame with columns value, seed, method, ate_m, endpoint_m, failed."""
    values = SWEEPS[kind]["values"] if values is None else values
    methods = list(methods) + ([NO_GATE] if kind == "outliers" and NO_GATE not in methods else [])
    rows, total, done = [], len(values) * len(seeds), 0
    for v in values:
        for s in seeds:
            ds = simulate(replace(_config(base, kind, v, room, wp), seed=int(s)))
            for m in methods:
                if m == NO_GATE:
                    tr = run_method(ds, "VIO + anchors (EKF)", cfg=EKFConfig(gate=False))[0]
                else:
                    tr = run_method(ds, m)[0]
                met = traj_metrics(tr, ds)
                ate = met.get("ate_rmse_m", np.nan)
                rows.append(dict(value=v, seed=int(s), method=m, ate_m=ate, endpoint_m=met.get("endpoint_drift_m", np.nan),
                                 failed=bool(not np.isfinite(ate) or ate > fail_m)))
            done += 1
            if progress:
                progress(done / total, f"{SWEEPS[kind]['label']} = {v} · seed {s}")
    return pd.DataFrame(rows)


def summarise(df):
    """Mean / std ATE and failure rate per (value, method)."""
    g = df.groupby(["value", "method"])
    return g.agg(ate_mean=("ate_m", "mean"), ate_std=("ate_m", "std"), fail_rate=("failed", "mean"), runs=("seed", "count")).reset_index()
