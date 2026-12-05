"""VISLAM-ArUco dashboard.   Run:  streamlit run app/dashboard.py

Design a walking path (or press 🎲 for a random one) -> simulate -> every method is run -> results, replay and analysis."""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from vislam.dataset import Dataset, save_map, load_map
from vislam.diagnostics import sensor_health
from vislam.metrics import map_metrics, detection_stats
from vislam.paths import PRESETS, ROOM, ROOM_PATHS, ROOM_PRESETS, path_length, random_path, rect_poly, validate_path, wall_markers
from vislam.placement import auto_place, path_coverage_stats
from vislam.pipeline import METHODS, run_method
from vislam.replay import COLORS, build_replay, plotly_replay, render_video
from vislam.report import gap_stats, method_table, narrative
from vislam.sim import SimConfig, SLOTS, simulate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ui_kit as ui
from room_editor import room_editor
import panels

st.set_page_config(page_title="VISLAM-ArUco", page_icon="📍", layout="wide", initial_sidebar_state="expanded")
ui.setup()
S = st.session_state

DEFAULT_METHODS = ["IMU only", "VIO", "VIO + anchors (EKF)", "VIO + landmarks (graph SLAM)"]
SOURCES = {"Design a path (simulate)": "Try ideas without hardware: shape a room, place markers, draw the walk.",
           "Phone over Wi-Fi": "Use the phone as camera + IMU and remote: record on the phone, process on this laptop.",
           "Load saved dataset": "Analyse a recorded or simulated dataset from the data/ folder."}
DIFFICULTY = {
    "Easy": dict(imu_noise_scale=0.5, det_noise_scale=0.5, p_miss=0.05),
    "Normal": dict(),
    "Hard": dict(imu_noise_scale=2.0, det_noise_scale=2.0, p_miss=0.4, p_outlier=0.02, sway_deg=60.0),
}
EXPLAIN = {"ate_rmse_m": "Average position error [m] (ATE RMSE) — lower is better",
           "ate_max_m": "Worst position error [m]", "rot_rmse_deg": "Average heading error [°]",
           "endpoint_drift_m": "Error at the end of the walk [m]", "drift_per_m": "End error divided by distance walked",
           "runtime_s": "Computation time [s]"}


# ====================================================================================== helpers
RELOC = "Relocalisation (map + EKF)"


def run_analysis(ds, methods, reloc_map=None):
    """Run every method.  reloc_map (a saved marker map, or "surveyed") adds the relocalisation method (experiment E4)."""
    methods = list(methods) + ([RELOC] if reloc_map is not None else [])
    res = {"traj": {}, "est_map": None, "info": None}
    bar = st.progress(0.0, "Starting …")
    for n, m in enumerate(methods):
        bar.progress(n / len(methods), f"Running {m} …")
        tr, mk, info = run_method(ds, m, None if (m != RELOC or isinstance(reloc_map, str)) else reloc_map)
        res["traj"][m] = tr
        if mk is not None:
            res["est_map"], res["info"] = mk, info
    bar.empty()
    return res


PRESET_ICONS = {"Rectangle loop": "▭", "L-shape": "⌐", "Zig-zag": "⩘", "S-curve": "∿", "Triangle loop": "△"}
ROOM_ICONS = {"Rectangle 6 × 5 m": "▭", "Large hall 10 × 7 m": "⬜", "L-shaped room": "⌙", "T-shaped room": "⊤",
              "U-shaped room": "⊔", "Corridor 12 × 2.5 m": "▬", "Two rooms + doorway": "⧉"}
MARKER_SPACING = {"Dense": 2.0, "Normal": 2.75, "Sparse": 4.5}
DEFAULT_ROOM = rect_poly(ROOM)


def is_default_room(room):
    R = np.asarray(room, float)
    return R.shape == (4, 2) and np.allclose(R, DEFAULT_ROOM)


def default_markers(room=None):
    """Marker rows [id, x, y, nx, ny, z] for the editor: the simulator's 8 standard slots in the default room,
    else evenly spread along the walls."""
    if room is None or is_default_room(room):
        return [[i, *map(float, v)] for i, v in SLOTS.items()]
    return wall_markers(room)


def fit_preset(wp, room):
    """Scale a preset drawn for the 6 x 5 m room into the bounding box of the current room."""
    R = np.asarray(room, float)
    lo, hi = R.min(0), R.max(0)
    return (lo + np.asarray(wp, float) / np.array(ROOM[:2]) * (hi - lo)).round(2)


def new_random_path():
    """Callback: draw a random path with the current node count / loop setting and push it into the editor."""
    try:
        wp = random_path(int(np.random.default_rng().integers(1_000_000)), int(S.rand_nodes), bool(S.closed_loop), poly=S.room)
        S.wp = [[float(x), float(y)] for x, y in wp]
        S.ed_rev += 1
        S.pop("rand_err", None)
    except RuntimeError as e:
        S.rand_err = str(e).capitalize() + "."


def push_editor(wp=None, markers=None, room=None):
    """Replace the room, path and/or markers shown in the room editor (preset, random path, marker set)."""
    if room is not None:
        S.room = [[float(x), float(y)] for x, y in room]
    if wp is not None:
        S.wp = [[float(x), float(y)] for x, y in wp]
    if markers is not None:
        S.mk = [[float(v) for v in m] for m in markers]
    S.ed_rev += 1
    st.rerun()


# ====================================================================================== step 1: data
def planner():
    S.setdefault("room", [list(p) for p in DEFAULT_ROOM])
    S.setdefault("wp", [list(p) for p in PRESETS["Rectangle loop"]])
    S.setdefault("mk", default_markers())
    S.setdefault("ed_rev", 0)
    v = S.get("room_editor")                       # latest edit made in the room editor (component value)
    if v and v.get("rev") == S.ed_rev:
        S.wp, S.mk = v["wp"], v["markers"]
        S.room = v.get("room") or S.room
    wp = np.array(S.wp, float).reshape(-1, 2)
    errs, warns = validate_path(wp, poly=S.room)
    if not S.mk:
        errs = errs + ["Place at least one ArUco marker on a wall (switch the editor to 🔲 Place markers)."]
    L = path_length(wp) if len(wp) > 1 else 0.0

    left, right = st.columns([1.75, 1], gap="medium")
    with right:
        with st.container(border=True):
            st.markdown("**① Room**")
            cols = st.columns(2)
            for k, name in enumerate(ROOM_PRESETS):
                if cols[k % 2].button(f"{ROOM_ICONS.get(name, '•')}  {name}", use_container_width=True, key=f"room_{k}"):
                    room = ROOM_PRESETS[name]
                    path = (PRESETS["Rectangle loop"] if is_default_room(room) else ROOM_PATHS.get(name) or random_path(k, 5, True, poly=room))
                    push_editor(room=room, wp=path, markers=default_markers(room))
            st.caption("Or reshape it yourself in **🏠 Edit room** mode: drag corners and walls, double-click a wall to split it.")
        with st.container(border=True):
            st.markdown("**② Walking path**")
            cols = st.columns(2)
            for k, name in enumerate(PRESETS):
                if cols[k % 2].button(f"{PRESET_ICONS.get(name, '•')}  {name}", use_container_width=True, key=f"preset_{k}"):
                    push_editor(wp=fit_preset(PRESETS[name], S.room))
            st.markdown("**…or a random walk** (updates as you change these)")
            st.slider("Number of nodes", 3, 8, 5, key="rand_nodes", on_change=new_random_path,
                      help="How many corners the random path has")
            st.toggle("Loop back to the start", False, key="closed_loop", on_change=new_random_path,
                      help="Return to the start so graph SLAM can close a loop")
            st.button("🎲 Another random path", use_container_width=True, on_click=new_random_path)
            if S.get("rand_err"):
                st.warning(S.rand_err)
        with st.container(border=True):
            st.markdown("**③ Markers on the walls**")
            m = st.columns(3)
            for k, (name, sp) in enumerate(MARKER_SPACING.items()):
                if m[k].button(name, use_container_width=True, help=f"One marker about every {sp:g} m of wall"):
                    push_editor(markers=wall_markers(S.room, sp))
            a = st.columns([1.2, 1])
            n_auto = a[0].slider("Auto-place how many", 2, 12, 6, key="auto_n", label_visibility="collapsed",
                                 help="Number of markers the optimiser may use")
            if a[1].button(f"⚡ Auto-place {n_auto}", use_container_width=True,
                           help="Greedy optimiser: puts markers where every point of THIS walk sees at least two of them"):
                mk = auto_place(S.room, S.wp, n_auto)
                cs = path_coverage_stats(S.room, S.wp, mk)
                S.auto_msg = (f"Placed {len(mk)} markers: {cs['seen_any'] * 100:.0f} % of the walk sees ≥ 1 marker, "
                              f"{cs['seen_two'] * 100:.0f} % sees ≥ 2.")
                push_editor(markers=mk)
            if S.get("auto_msg"):
                st.success(S.auto_msg, icon="⚡")
            st.caption("Or click near a wall in **🔲 Place markers** mode; click a marker to set its exact position, height and ID.")
        with st.container(border=True):
            st.markdown("**④ Walk & sensor conditions**")
            speed = st.slider("Walking speed [m/s]", 0.4, 1.4, 0.8, 0.1)
            diff = st.select_slider("Sensor difficulty", list(DIFFICULTY), "Normal",
                                    help="Easy = clean sensors, markers rarely missed. Hard = noisy IMU & detections, 40 % missed markers, false detections, fast camera sway.")
            seed = st.number_input("Noise seed", 0, 9999, 0, help="Same seed + same path = identical result")
            dur = L / speed + 1.5
            blackouts = ()
            if st.toggle("Hide all markers for a while", False, help="Simulates the camera being blocked / pointed at a blank wall"):
                if dur > 8:
                    b = st.slider("Blackout window [s]", 0.0, float(round(dur, 1)),
                                  (float(round(dur * 0.35, 1)), float(round(dur * 0.35 + min(12, dur * 0.4), 1))), 0.5)
                    blackouts = ((b[0], b[1]),)
                else:
                    st.caption("The walk is too short for a blackout – make the path longer.")
        with st.container(border=True):
            st.markdown("**⑤ Repeat run** (optional)")
            reloc_map = panels.reloc_controls("plan")
        for e in errs:
            st.error(e)
        for w in warns:
            st.warning(w)
        go_btn = st.button("▶ Simulate & analyse", type="primary", disabled=bool(errs), use_container_width=True)

    with left:
        room_editor(S.wp, S.mk, S.room, S.ed_rev, speed, key="room_editor")
        with st.expander("📋 Exact coordinates"):
            c = st.columns(2)
            c[0].dataframe(pd.DataFrame(S.wp, columns=["x [m]", "y [m]"], index=pd.RangeIndex(1, len(S.wp) + 1, name="node")).round(2),
                           use_container_width=True)
            c[1].dataframe(pd.DataFrame([[int(r[0]), r[1], r[2], r[5]] for r in S.mk], columns=["ID", "x [m]", "y [m]", "height [m]"]).round(2),
                           hide_index=True, use_container_width=True)

    if go_btn:
        with st.status("Simulating the walk …", expanded=False) as stt:
            slots = {int(r[0]): tuple(float(q) for q in r[1:6]) for r in S.mk}
            cfg = SimConfig(path=[(float(x), float(y)) for x, y in wp], seed=int(seed), speed=float(speed), blackouts=blackouts,
                            slots=slots, marker_ids=tuple(sorted(slots)), room_poly=tuple(tuple(map(float, q)) for q in S.room),
                            name="My path", **DIFFICULTY[diff])
            S.ds = simulate(cfg)
            stt.update(label="Running IMU-only, VIO, anchored EKF and graph SLAM …")
        S.res = run_analysis(S.ds, DEFAULT_METHODS, reloc_map)
        S.run_info = dict(wp=wp.tolist(), speed=speed, diff=diff, seed=int(seed), blackouts=blackouts, markers=len(S.mk),
                          at=time.strftime("%H:%M:%S"))
        S.run_cfg, S.run_room, S.run_wp = cfg, [list(q) for q in S.room], wp.tolist()      # for the experiment lab
        S.pop("replay_video", None)
        st.rerun()


def dataset_picker():
    found = sorted(os.path.dirname(p) for p in glob.glob(f"{ROOT}/data/**/imu.csv", recursive=True))
    if not found:
        st.info("No datasets in the data/ folder yet. Use 'Design a path' or record/convert your own.")
        return
    pick = st.selectbox("Dataset folder", found, format_func=lambda p: os.path.relpath(p, ROOT))
    st.markdown("**Camera & sensor status**")
    ds = panels.dataset_preview(pick)
    reloc_map = panels.reloc_controls("load", has_true_map=bool(ds.map_gt))
    if st.button("▶ Load & analyse", type="primary"):
        S.ds = Dataset.load(pick)
        S.res = run_analysis(S.ds, DEFAULT_METHODS, reloc_map)
        S.run_info = dict(at=time.strftime("%H:%M:%S"), source=os.path.basename(pick))
        S.pop("run_cfg", None)
        S.pop("replay_video", None)
        st.rerun()




# ====================================================================================== step 2: results
def results():
    ds, res = S.ds, S.res
    info = S.get("run_info", {})
    rp = build_replay(ds, res["traj"], res["est_map"], 1.0, ds.meta.get("name", ""))
    table = method_table(ds, res["traj"])
    ui.section("Results", "📊", "Every estimator was run on the same " + ("simulated walk" if ds.meta.get("simulated") else "recording")
               + (" and compared against the ground truth." if ds.gt_p is not None else " (no ground truth: estimates only)."))
    with st.popover("💾 Save this dataset"):
        st.caption("Writes the camera, IMU, marker and ground-truth streams to data/<name> so the same run can be replayed later "
                   "(Load saved dataset) or shared.")
        nm = st.text_input("Folder name", ds.meta.get("name", "run").replace(" ", "_") + time.strftime("_%H%M%S"), key="save_name")
        if st.button("Save", type="primary", key="save_ds"):
            out = os.path.join(ROOT, "data", nm.strip().replace("/", "_"))
            ds.save(out)
            st.success(f"Saved to data/{os.path.basename(out)}")
    if info.get("at"):
        ui.chips([f"Run at {info['at']}", f"{len(ds.cam_t)} camera frames", f"speed {info['speed']} m/s" if "speed" in info else info.get("source", ""),
                  f"difficulty {info['diff']}" if "diff" in info else "", "with ground truth" if ds.gt_p is not None else "no ground truth"])

    ate = {n: m.get("ate_rmse_m") for n, m in table.items() if m}
    ate = {n: m["ate_rmse_m"] for n, m in table.items() if m.get("ate_rmse_m") is not None}
    if ate:
        ui.kpi_cards(ate)
        st.caption("Average position error against the true path (ATE RMSE, lower is better). The bar shows relative accuracy on a log scale.")
    elif ds.gt_p is None:
        st.info("This recording has no ground truth, so there is no error score. Trajectories and replay are still available.")
    with st.container(border=True):
        st.markdown("##### 🧠 What happened")
        for line in narrative(ds, rp, table):
            st.markdown(f"- {line}")

    t_rep, t_err, t_unc, t_head, t_cam, t_map, t_tab, t_data, t_lab = st.tabs(
        ["🎬 Replay", "📉 Error analysis", "🎯 Uncertainty", "🧭 Heading", "📷 Camera view", "🗺️ Map", "📋 Metrics",
         "🔍 Markers & sensors", "🧪 Experiment lab"])
    with t_unc:
        panels.uncertainty_tab(ds, res, rp)
    with t_head:
        panels.heading_tab(ds, res, rp)
    with t_cam:
        panels.camera_tab(ds)
    with t_lab:
        panels.lab_tab()

    with t_rep:
        st.caption("Press ▶ Play or drag the slider. Black dot = true position · coloured dots = estimates · grey wedge = camera view direction · "
                   "green dotted lines = markers detected right now · red band = no marker visible.")
        c = st.columns([3, 1, 1, 1])
        pick = c[0].multiselect("Methods shown", list(res["traj"]), list(res["traj"]), key="rp_methods")
        speed = c[1].select_slider("Speed", [0.5, 1, 2, 4], 1, key="rp_speed", format_func=lambda v: f"{v}×")
        trail = c[2].slider("Trail [s]", 1.0, 10.0, 4.0, key="rp_trail")
        gap = c[3].slider("Min. gap [s]", 0.5, 10.0, 1.0, key="rp_gap", help="Marker-free stretches at least this long are shaded red")
        if not pick:
            st.info("Select at least one method.")
        else:
            rp2 = build_replay(ds, {n: res["traj"][n] for n in pick}, res["est_map"], gap, ds.meta.get("name", ""))
            if ds.gt_p is None:
                st.warning("No ground truth in this dataset: only estimates are animated and there is no error curve.")
            st.plotly_chart(plotly_replay(rp2, trail_s=trail, speed=speed), use_container_width=True)
            nfr = len(range(0, rp2.n, max(1, round(speed * rp2.cam_rate / 20))))
            if st.button(f"🎞 Export as MP4 video  (≈ {nfr * 0.12:.0f} s to render)"):
                bar = st.progress(0.0, "Rendering video …")
                os.makedirs(f"{ROOT}/results", exist_ok=True)
                S.replay_video = render_video(rp2, f"{ROOT}/results/replay_{ds.meta.get('name') or 'run'}.mp4".replace(" ", "_"), fps=20,
                                              speed=speed, trail_s=trail, progress=lambda x: bar.progress(x, "Rendering video …"))
                bar.empty()
            vid = S.get("replay_video")
            if vid and os.path.exists(vid):
                (st.video if vid.endswith(".mp4") else st.image)(vid)
                with open(vid, "rb") as fh:
                    st.download_button("⬇ Download " + os.path.basename(vid), fh.read(), os.path.basename(vid))

    with t_err:
        if ds.gt_p is None:
            st.info("Error analysis needs ground truth, which this dataset does not have.")
        else:
            f = go.Figure()
            for n, m in rp.methods.items():
                f.add_trace(go.Scatter(x=rp.t, y=m["err"], mode="lines", name=n, line=dict(color=COLORS.get(n), width=2.5)))
            for a, b in rp.spans:
                f.add_vrect(x0=a, x1=b, fillcolor="rgba(214,39,40,.12)", line_width=0, annotation_text="no marker visible",
                            annotation_position="top left", annotation_font=dict(color="#d62728", size=11))
            top = max(np.nanmax(m["err"]) for m in rp.methods.values())
            f.update_yaxes(type="log", range=[-3, float(np.ceil(np.log10(top * 1.2)))], title="position error [m] (log scale)", gridcolor="#eef1f6")
            f.update_xaxes(title="time [s]", gridcolor="#eef1f6")
            f.update_layout(template="plotly_white", height=420, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(ui.style_fig(f), use_container_width=True)
            gs = gap_stats(rp)
            rows = {n: {"Average error with markers [m]": d["mean_with_markers"], "Average error in marker-free gaps [m]": d["mean_in_gap"],
                        "Worst error in a gap [m]": d["worst_in_gap"]} for n, d in gs.items()}
            st.markdown("**Does losing the markers hurt?**" if rp.spans else "**No marker-free gap longer than 1 s in this run.**")
            if rp.spans:
                st.dataframe(pd.DataFrame(rows).T.round(3), use_container_width=True)
            bar = go.Figure(go.Bar(x=list(ate), y=list(ate.values()), marker_color=[COLORS.get(n, "#888") for n in ate],
                                   text=[f"{v:.3f}" for v in ate.values()], textposition="outside"))
            bar.update_layout(template="plotly_white", height=330, yaxis_title="ATE RMSE [m]", yaxis_type="log", margin=dict(l=10, r=10, t=30, b=10),
                              title="Average error per method")
            st.plotly_chart(ui.style_fig(bar), use_container_width=True)

    with t_map:
        view = st.radio("View", ["Top-down", "3D"], horizontal=True)
        fig = go.Figure()
        if view == "3D":
            T3 = lambda **k: go.Scatter3d(**k)
        else:
            T3 = lambda **k: go.Scatter({q: v for q, v in k.items() if q != "z"})
        if ds.gt_p is not None:
            fig.add_trace(T3(x=ds.gt_p[:, 0], y=ds.gt_p[:, 1], z=ds.gt_p[:, 2], mode="lines", name="Ground truth", line=dict(color="black", dash="dash")))
        for n, tr in res["traj"].items():
            p = tr.p[tr.ok]
            fig.add_trace(T3(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines", name=n, line=dict(color=COLORS.get(n), width=4)))
        for lbl, mp, sym, col in [("Surveyed markers", ds.map_gt, "square", "black"), ("Estimated markers (SLAM)", res["est_map"], "x", "blue")]:
            if mp:
                P = np.array([T[:3, 3] for T in mp.values()])
                fig.add_trace(T3(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers+text", text=[str(i) for i in mp], name=lbl,
                                 marker=dict(symbol=sym, size=7 if view == "Top-down" else 5, color=col)))
        fig.update_layout(template="plotly_white", height=640, legend=dict(orientation="h", y=-0.1), margin=dict(l=10, r=10, t=10, b=10))
        if view == "3D":
            fig.update_layout(scene=dict(aspectmode="data"))
        else:
            fig.update_xaxes(title="x [m]", gridcolor="#eef1f6"); fig.update_yaxes(title="y [m]", scaleanchor="x", gridcolor="#eef1f6")
        # IMU-only can drift far outside the room; keep the view on the room
        room = np.asarray(ds.meta.get("room_poly") or (DEFAULT_ROOM if ds.meta.get("simulated") else []), float).reshape(-1, 2)
        if view == "Top-down" and len(room):
            fig.add_trace(go.Scatter(x=np.r_[room[:, 0], room[0, 0]], y=np.r_[room[:, 1], room[0, 1]], mode="lines", name="Walls",
                                     line=dict(color="#334155", width=3), hoverinfo="skip"))
        if view == "Top-down" and ds.gt_p is not None:
            lo, hi = ds.gt_p[:, :2].min(0) - 1.2, ds.gt_p[:, :2].max(0) + 1.2
            if len(room):
                lo, hi = np.minimum(lo, room.min(0) - 0.5), np.maximum(hi, room.max(0) + 0.5)
            fig.update_xaxes(range=[lo[0], hi[0]]); fig.update_yaxes(range=[lo[1], hi[1]])
        st.plotly_chart(ui.style_fig(fig), use_container_width=True)
        if res["est_map"] and st.button("💾 Save estimated marker map to results/"):
            os.makedirs(f"{ROOT}/results", exist_ok=True)
            save_map(f"{ROOT}/results/map_saved.json", res["est_map"], ds.meta.get("marker_size", 0))
            st.success("Saved results/map_saved.json — it can be used as an anchor / relocalisation map in later runs.")

    with t_tab:
        st.caption("Hover a column name for its meaning.")
        cols = ["ate_rmse_m", "ate_max_m", "rot_rmse_deg", "endpoint_drift_m", "drift_per_m", "runtime_s"]
        df = pd.DataFrame({n: {c: m.get(c) for c in cols} for n, m in table.items()}).T
        if res["est_map"] and ds.map_gt and "VIO + landmarks (graph SLAM)" in df.index:
            mm = map_metrics(res["est_map"], ds.map_gt)
            st.write(f"Graph-SLAM marker map: **{mm.get('n_markers_mapped', 0)}** markers mapped, mean position error "
                     f"**{mm.get('marker_pos_err_mean_m', float('nan')) * 100:.1f} cm**.")
        st.dataframe(df.round(3), use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(c, help=EXPLAIN[c]) for c in cols})
        if res["info"]:
            with st.expander("Graph optimisation details"):
                st.json(res["info"])

    with t_data:
        d = detection_stats(ds)
        c = st.columns(4)
        c[0].metric("Marker detections", d["n_detections"]); c[1].metric("Frames with a marker", f"{d['frames_with_marker_pct']:.0f} %")
        c[2].metric("Longest marker-free gap", f"{d['longest_marker_free_gap_s']:.1f} s")
        if "detection_success_pct" in d:
            c[3].metric("Detection success (sim)", f"{d['detection_success_pct']:.0f} %")
        st.markdown("**Detections per marker ID**")
        st.bar_chart(pd.Series(ds.obs_id).value_counts().sort_index(), height=200)
        fr = np.zeros(len(ds.cam_t)); fr[np.unique(ds.obs_frame)] = 1
        st.markdown("**Was any marker visible?** (1 = yes)")
        st.area_chart(pd.DataFrame({"marker visible": fr}, index=ds.cam_t), height=120)
        h = sensor_health(ds)
        c = st.columns(5)
        c[0].metric("IMU rate", f"{h['imu_rate_hz']:.0f} Hz", f"jitter {h['imu_jitter_ms']:.2f} ms")
        c[1].metric("Camera rate", f"{h['cam_rate_hz']:.1f} fps", f"{h['cam_dropped_frames']} dropped")
        c[2].metric("Duration", f"{h['duration_s']:.1f} s")
        c[3].metric("Cam–IMU offset", f"{h['cam_imu_time_offset_s'] * 1e3:.0f} ms")
        c[4].metric("|accel| mean", f"{h['accel_norm_mean']:.2f} m/s²", "≈9.81 ⇒ units OK")
        st.line_chart(pd.DataFrame(ds.imu_acc[::10], index=ds.imu_t[::10], columns=["ax", "ay", "az"]), height=170)
        st.line_chart(pd.DataFrame(ds.imu_gyr[::10], index=ds.imu_t[::10], columns=["gx", "gy", "gz"]), height=170)


# ====================================================================================== page
ui.hero()

with st.sidebar:
    ui.sidebar_brand()
    ui.side_heading("Data source")
    src = st.radio("Source", list(SOURCES), label_visibility="collapsed")
    st.caption(SOURCES[src])
    if "res" in S and st.button("🧹 Clear results"):
        for k in ("ds", "res", "run_info", "replay_video"):
            S.pop(k, None)
        st.rerun()
    st.divider()
    ui.legend(DEFAULT_METHODS + [RELOC])
    st.write("")
    ui.glossary()

has_res = S.get("res") is not None
ui.stepper(has_res, src)
with st.expander("🛠️  Data source" if src != "Design a path (simulate)" else "🛠️  Design the room, markers & walk", expanded=not has_res):
    {"Design a path (simulate)": planner, "Load saved dataset": dataset_picker,
     "Phone over Wi-Fi": lambda: panels.phone_wifi(run_analysis)}[src]()

if has_res:
    results()
else:
    ui.empty_state()
ui.footer()
