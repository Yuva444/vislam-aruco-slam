"""Dashboard panels added for handout §7 (capture, import, inspect markers) and the §14 extensions
(uncertainty / consistency, heading observability, experiment lab)."""
import glob
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from vislam.analysis import consistency, cov_ellipse, heading_error_deg, nees
from vislam.camera_view import frame_view
from vislam.dataset import Dataset, load_map
from vislam.diagnostics import sensor_health
from vislam.lab import SWEEPS, run_sweep, summarise
from vislam.replay import COLORS
import ui_kit as ui

S = st.session_state
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CALIB = os.path.join(ROOT, "calibration", "camera.json")
GAP_FILL = "rgba(214,39,40,.10)"


def _gaps(fig, rp, **kw):
    for a, b in rp.spans:
        fig.add_vrect(x0=a, x1=b, fillcolor=GAP_FILL, line_width=0, **kw)


def _fig_layout(fig, h=380, **kw):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.18), **kw)
    return ui.style_fig(fig)


# ====================================================================================== repeat run (E4)
def saved_maps():
    """Marker maps saved by earlier runs (graph-SLAM maps, surveyed maps)."""
    files = sorted(set(glob.glob(f"{ROOT}/results/*map*.json") + glob.glob(f"{ROOT}/data/**/map*.json", recursive=True)))
    return [f for f in files if os.path.basename(f) != "metrics.json"]


def reloc_controls(key, has_true_map=True):
    """'Repeat run' switch: also run relocalisation from an unknown start pose in a saved map.  Returns map dict or None."""
    on = st.toggle("🔁 Repeat run: relocalise in a saved map (experiment E4)", False, key=f"{key}_on",
                   help="Adds a 5th method that starts with NO idea where it is and finds its pose from the first marker it "
                        "recognises in a previously saved map.")
    if not on:
        return None
    opts = (["The room's surveyed marker map"] if has_true_map else []) + saved_maps()
    if not opts:
        st.warning("No saved map yet – run a design, open the 🗺️ Map tab and press 💾 Save, then come back.")
        return None
    pick = st.selectbox("Map to relocalise in", opts, key=f"{key}_map",
                        format_func=lambda p: p if not p.startswith("/") else os.path.relpath(p, ROOT))
    if pick.startswith("The room"):
        return "surveyed"
    try:
        return load_map(pick)
    except Exception as e:                                   # noqa: BLE001 - show any broken file to the user
        st.error(f"Could not read that map: {e}")
        return None


# ====================================================================================== data sources
@st.cache_resource(show_spinner=False)
def _load_cached(path, mtime):
    return Dataset.load(path)


def dataset_preview(path):
    """Camera / IMU status of a dataset before processing (handout §7: inspect camera and sensor status)."""
    ds = _load_cached(path, os.path.getmtime(os.path.join(path, "imu.csv")))
    h = sensor_health(ds)
    m = st.columns(5)
    m[0].metric("Duration", f"{h['duration_s']:.1f} s")
    m[1].metric("Camera", f"{h['cam_rate_hz']:.1f} fps", f"{h['cam_dropped_frames']} dropped",
                delta_color="inverse" if h["cam_dropped_frames"] else "off")
    m[2].metric("IMU", f"{h['imu_rate_hz']:.0f} Hz", f"jitter {h['imu_jitter_ms']:.2f} ms", delta_color="off")
    m[3].metric("Marker detections", len(ds.obs_id), f"{len(set(ds.obs_id.tolist()))} IDs", delta_color="off")
    ok = abs(h["accel_norm_mean"] - 9.81) < 0.6
    m[4].metric("|accel| mean", f"{h['accel_norm_mean']:.2f} m/s²", "units OK" if ok else "check units!", delta_color="normal" if ok else "inverse")
    ui.chips(["simulated" if ds.meta.get("simulated") else "real recording", "ground truth ✓" if ds.gt_p is not None else "no ground truth",
              "surveyed map ✓" if ds.map_gt else "no surveyed map", "video available ✓" if ds.meta.get("video") and os.path.exists(ds.meta["video"]) else ""])
    return ds


# ====================================================================================== result tabs
def camera_tab(ds):
    """Inspect detected markers frame by frame (handout §7: view detected markers)."""
    det_frames = np.unique(ds.obs_frame)
    c = st.columns([3, 1])
    only = c[1].toggle("Only frames with markers", True, key="cv_only", disabled=len(det_frames) == 0)
    frames = det_frames if (only and len(det_frames)) else np.arange(len(ds.cam_t))
    default = int(frames[np.argmax(np.bincount(ds.obs_frame)[frames])]) if (only and len(det_frames)) else 0
    f = c[0].select_slider("Frame", options=frames.tolist(), value=default, key="cv_frame",
                           format_func=lambda k: f"#{k} · t = {ds.cam_t[k]:.2f} s")
    img, dets, kind = frame_view(ds, int(f))
    cols = st.columns([2.2, 1])
    cols[0].image(img, use_container_width=True,
                  caption=("Frame from the recording, detector re-run: outline, ID, distance and marker axes (x red, y green, z blue)"
                           if kind == "video" else "Simulated camera view rebuilt from the logged marker poses (no real images in a simulation)"))
    with cols[1]:
        st.markdown(f"**{len(dets)} marker(s) detected**")
        if dets:
            df = pd.DataFrame(dets).rename(columns={"id": "ID", "distance_m": "distance [m]", "angle_deg": "view angle [°]", "reproj_px": "reproj. error [px]"})
            st.dataframe(df.round(2), hide_index=True, use_container_width=True)
            st.caption("View angle 0° = looking straight at the marker. Pose noise grows with distance and with oblique angles.")
        per_id = pd.Series(ds.obs_id).value_counts().sort_index()
        st.markdown("**Detections per marker over the run**")
        st.bar_chart(per_id, height=170)


def uncertainty_tab(ds, res, rp):
    """±3σ bands, NEES consistency test and covariance ellipses (extension: uncertainty visualisation)."""
    trs = {n: t for n, t in res["traj"].items() if t.pos_cov is not None}
    if not trs:
        st.info("None of the methods in this run keeps a covariance.")
        return
    names = list(trs)
    pick = st.radio("Method", names, index=names.index("VIO + anchors (EKF)") if "VIO + anchors (EKF)" in names else 0,
                    horizontal=True, key="unc_method")
    tr = trs[pick]
    sig = np.sqrt(np.clip(np.diagonal(tr.pos_cov, axis1=1, axis2=2), 0, None))
    if ds.gt_p is not None:
        st.markdown("**Is the filter honest about its own error?** Each axis' error should stay inside the ±3σ band ~99 % of the time.")
        e = tr.p - ds.gt_p
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05)
        col = COLORS.get(pick, "#2563eb")
        for k, ax in enumerate("xyz"):
            fig.add_trace(go.Scatter(x=np.r_[rp.t, rp.t[::-1]], y=np.r_[3 * sig[:, k], -3 * sig[::-1, k]], fill="toself",
                                     fillcolor="rgba(79,70,229,.13)", line=dict(width=0), name="±3σ (filter)", showlegend=k == 0,
                                     hoverinfo="skip"), k + 1, 1)
            fig.add_trace(go.Scatter(x=rp.t, y=e[:, k], line=dict(color=col, width=2), name="actual error", showlegend=k == 0), k + 1, 1)
            fig.update_yaxes(title_text=f"{ax} error [m]", row=k + 1, col=1)
            inside = np.nanmean(np.abs(e[:, k]) <= 3 * sig[:, k]) * 100
            fig.add_annotation(text=f"{inside:.0f} % inside", xref="x domain", yref=f"y{'' if k == 0 else k + 1} domain",
                               x=0.99, y=0.95, showarrow=False, font=dict(size=11, color="#334155"), bgcolor="rgba(255,255,255,.8)")
        for a, b in rp.spans:
            fig.add_vrect(x0=a, x1=b, fillcolor=GAP_FILL, line_width=0)
        fig.update_xaxes(title_text="time [s]", row=3, col=1)
        st.plotly_chart(_fig_layout(fig, 560), use_container_width=True)

        rows = []
        for n, t in trs.items():
            c = consistency(t, ds)
            if c:
                rows.append({"Method": n, "mean NEES (ideal 3)": c["mean_nees"], "inside 95 % band": f"{c['inside_band'] * 100:.0f} %", "Verdict": c["verdict"]})
        if rows:
            st.markdown("**NEES consistency test** (normalised estimation error squared, 3 degrees of freedom)")
            st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True)
            c = consistency(tr, ds)
            q = nees(tr, ds)
            f2 = go.Figure(go.Scatter(x=rp.t, y=q, line=dict(color=COLORS.get(pick, "#2563eb"), width=1.6), name="NEES"))
            f2.add_hrect(y0=c["band"][0], y1=c["band"][1], fillcolor="rgba(16,185,129,.12)", line_width=0,
                         annotation_text="95 % band of a consistent filter", annotation_position="top left")
            f2.add_hline(y=3, line_dash="dot", line_color="#10b981")
            _gaps(f2, rp)
            qf = q[np.isfinite(q) & (q > 0)]
            lo_y = np.log10(max(1e-3, min(np.percentile(qf, 1), c["band"][0]) / 2)) if len(qf) else -2
            hi_y = np.log10(max(np.percentile(qf, 99.5), c["band"][1]) * 3) if len(qf) else 2
            f2.update_yaxes(type="log", title="NEES", range=[lo_y, hi_y]); f2.update_xaxes(title="time [s]")
            st.plotly_chart(_fig_layout(f2, 300, showlegend=False), use_container_width=True)
            st.caption("Mean NEES ≫ 3 means the covariance is too small for the error the filter really makes – typically because "
                       "of model errors it does not know about (VO scale error, correlated PnP noise, linearisation). In the report, "
                       "this is the honest answer to 'how much should I trust the uncertainty?'.")
    else:
        st.info("No ground truth: only the filter's own uncertainty can be shown.")
    st.markdown("**Where is the estimate uncertain?** 3σ position ellipses along the estimated path")
    c = st.columns([1, 3])
    every = c[0].select_slider("Ellipse every", [0.5, 1.0, 2.0, 3.0], 1.0, format_func=lambda v: f"{v:g} s", key="unc_every")
    scale = c[0].select_slider("Exaggerate", [1, 2, 5, 10, 20], 1, format_func=lambda v: f"×{v}", key="unc_scale",
                               help="Ellipses of a good fix are a few cm – exaggerate to see their shape")
    fig = go.Figure()
    if rp.room:
        R = np.asarray(rp.room)
        fig.add_trace(go.Scatter(x=np.r_[R[:, 0], R[0, 0]], y=np.r_[R[:, 1], R[0, 1]], mode="lines", line=dict(color="#334155", width=2), name="walls"))
    if ds.gt_p is not None:
        fig.add_trace(go.Scatter(x=ds.gt_p[:, 0], y=ds.gt_p[:, 1], mode="lines", line=dict(color="black", dash="dash"), name="ground truth"))
    fig.add_trace(go.Scatter(x=tr.p[tr.ok, 0], y=tr.p[tr.ok, 1], mode="lines", line=dict(color=COLORS.get(pick), width=3), name=pick))
    step = max(1, int(round(every * rp.cam_rate)))
    xs, ys = [], []
    for k in range(0, len(tr.p), step):
        if tr.ok[k] and np.isfinite(tr.pos_cov[k]).all():
            el = cov_ellipse(tr.pos_cov[k][:2, :2], 3.0 * scale) + tr.p[k, :2]
            xs += list(el[:, 0]) + [None]; ys += list(el[:, 1]) + [None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#4f46e5", width=1.3), fill="none", name=f"3σ ellipse ×{scale}"))
    mp = ds.map_gt or res.get("est_map") or {}
    if mp:
        P = np.array([np.asarray(T)[:3, 3] for T in mp.values()])
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode="markers", marker=dict(symbol="square", size=9, color="#111827"), name="markers"))
    fig.update_yaxes(scaleanchor="x", title="y [m]"); fig.update_xaxes(title="x [m]")
    c[1].plotly_chart(_fig_layout(fig, 520), use_container_width=True)


def heading_tab(ds, res, rp):
    """Heading (yaw) error over time: what markers make observable (handout §15 'how markers alter observability')."""
    errs = {n: heading_error_deg(t, ds) for n, t in res["traj"].items()}
    if all(v is None for v in errs.values()):
        st.info("This dataset has no heading ground truth (tape-measured positions only), so the heading error cannot be shown.")
        return
    st.markdown("**Heading error over time.** Gravity tells the IMU which way is *down*, so roll and pitch stay bounded – but "
                "nothing tells it which way is *north*. Heading (yaw) is **unobservable** for IMU/VIO and drifts with the gyro bias. "
                "A single marker gives a full 6-DoF pose, which makes heading observable and pulls it back.")
    fig = go.Figure()
    for n, e in errs.items():
        if e is not None and n != "IMU only":
            fig.add_trace(go.Scatter(x=rp.t, y=e, name=n, line=dict(color=COLORS.get(n), width=2.4)))
    show_imu = st.toggle("Also show IMU only", False, key="hd_imu")
    if show_imu and errs.get("IMU only") is not None:
        fig.add_trace(go.Scatter(x=rp.t, y=errs["IMU only"], name="IMU only", line=dict(color=COLORS.get("IMU only"), width=1.5, dash="dot")))
    _gaps(fig, rp, annotation_text="no marker", annotation_position="top left", annotation_font=dict(color="#d62728", size=10))
    fig.add_hline(y=0, line_color="#94a3b8")
    fig.update_yaxes(title="heading error [°]"); fig.update_xaxes(title="time [s]")
    st.plotly_chart(_fig_layout(fig, 400), use_container_width=True)
    rows = []
    for n, e in errs.items():
        if e is not None and np.isfinite(e).any():
            a = np.abs(e[np.isfinite(e)])
            rows.append({"Method": n, "RMS heading error [°]": float(np.sqrt(np.mean(a ** 2))), "Worst [°]": float(a.max()),
                         "At the end [°]": float(a[-1])})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True)
    st.caption("Graph SLAM with unknown markers fixes heading only *relative to the markers it mapped*: if it saw them with a "
               "heading error, that error is baked into the map. Known (surveyed) anchors remove it.")


def lab_tab():
    """Parameter sweeps on the current design (extensions: sparse vs dense markers, robustness, failure rates)."""
    cfg = S.get("run_cfg")
    if cfg is None:
        st.info("The experiment lab re-simulates *your* design many times. Design a room & walk and press **▶ Simulate & analyse** first.")
        return
    st.markdown("Pick one factor; the lab re-simulates your room, walk and marker layout for every value with several noise seeds "
                "and runs the estimators, so you see the trend *and* the spread.")
    c = st.columns([2.2, 1, 1.6, 1])
    kind = c[0].selectbox("What to vary", list(SWEEPS), format_func=lambda k: f"{SWEEPS[k]['label']} – {SWEEPS[k]['question']}", key="lab_kind")
    seeds = c[1].slider("Seeds per value", 1, 6, 3, key="lab_seeds")
    methods = c[2].multiselect("Methods", ["VIO", "VIO + anchors (EKF)", "VIO + landmarks (graph SLAM)"], ["VIO", "VIO + anchors (EKF)"], key="lab_methods")
    fail = c[3].number_input("Failure if ATE > [m]", 0.05, 5.0, 0.3, 0.05, key="lab_fail")
    n_runs = len(SWEEPS[kind]["values"]) * seeds
    est = n_runs * (0.15 + 0.9 * ("VIO + landmarks (graph SLAM)" in methods))
    if st.button(f"🧪 Run sweep ({n_runs} simulations, ≈ {max(1, est):.0f} s)", type="primary", disabled=not methods):
        bar = st.progress(0.0, "Starting …")
        df = run_sweep(cfg, kind, S.run_room, S.run_wp, seeds=tuple(range(seeds)), methods=methods, fail_m=fail,
                       progress=lambda x, t: bar.progress(x, t))
        bar.empty()
        S.setdefault("lab", {})[kind] = df
    df = S.get("lab", {}).get(kind)
    if df is None:
        return
    sm = summarise(df)
    sw = SWEEPS[kind]
    fig = go.Figure()
    for m, g in sm.groupby("method"):
        col = COLORS.get(m, "#7c3aed" if "OFF" in m else "#64748b")
        fig.add_trace(go.Scatter(x=g["value"], y=g["ate_mean"], error_y=dict(type="data", array=g["ate_std"].fillna(0), thickness=1.2),
                                 mode="lines+markers", name=m, line=dict(color=col, width=3, dash="dash" if "OFF" in m else None), marker=dict(size=9)))
    fig.update_xaxes(title=f"{sw['label']} [{sw['unit']}]"); fig.update_yaxes(title="ATE RMSE [m] (mean ± std over seeds)", type="log")
    cc = st.columns([1.6, 1])
    cc[0].plotly_chart(_fig_layout(fig, 400, title=sw["question"]), use_container_width=True)
    fb = go.Figure()
    for m, g in sm.groupby("method"):
        fb.add_trace(go.Bar(x=g["value"].astype(str), y=g["fail_rate"] * 100, name=m, marker_color=COLORS.get(m, "#7c3aed" if "OFF" in m else "#64748b")))
    fb.update_yaxes(title="failure rate [%]", range=[0, 105]); fb.update_xaxes(title=f"{sw['label']} [{sw['unit']}]")
    cc[1].plotly_chart(_fig_layout(fb, 400, title=f"Runs with ATE > {df.attrs.get('fail', fail):g} m", barmode="group"), use_container_width=True)
    for line in lab_findings(kind, sm):
        st.markdown(f"- {line}")
    with st.expander("Table"):
        st.dataframe(sm.round(3), hide_index=True, use_container_width=True)
    st.download_button("⬇ Download all runs (CSV)", df.to_csv(index=False), f"sweep_{kind}.csv", "text/csv")


def lab_findings(kind, sm):
    """Plain-language findings for the report, computed from the sweep summary."""
    out = []
    piv = sm.pivot(index="value", columns="method", values="ate_mean")
    vals = piv.index.tolist()
    anc = "VIO + anchors (EKF)"
    if anc in piv:
        a = piv[anc]
        out.append(f"**{anc}**: {a.iloc[0] * 100:.1f} cm at {vals[0]} → {a.iloc[-1] * 100:.1f} cm at {vals[-1]} "
                   f"(best {a.min() * 100:.1f} cm at {a.idxmin()}).")
        if "VIO" in piv:
            gain = (1 - a / piv["VIO"]) * 100
            out.append(f"Markers cut the VIO error by {gain.min():.0f}–{gain.max():.0f} % across the sweep.")
    if kind == "markers" and anc in piv:
        a = piv[anc]
        knee = next((v for v in vals if a[v] <= a.min() * 1.15), vals[-1])
        out.append(f"Diminishing returns: about **{knee} markers** already reach within 15 % of the best error for this room and walk.")
    if kind == "blackout" and anc in piv and "VIO" in piv:
        cross = next((v for v in vals if piv[anc][v] >= 0.9 * piv["VIO"][v]), None)
        out.append(f"Once the blackout reaches ~{cross} s the anchored filter is barely better than VIO – the gap drifts at the VIO rate."
                   if cross is not None else "Even the longest blackout keeps the anchored filter clearly ahead – it snaps back when markers return.")
    if kind == "outliers":
        off = [m for m in piv if "OFF" in m]
        if off and anc in piv:
            out.append(f"At {vals[-1]} false detections per frame, χ² gating keeps the error at {piv[anc].iloc[-1] * 100:.1f} cm versus "
                       f"{piv[off[0]].iloc[-1] * 100:.1f} cm without it.")
    if kind == "speed" and anc in piv:
        out.append("Faster walking means fewer frames per metre and larger inter-frame motion – compare the slope of the two curves.")
    fails = sm[sm.fail_rate > 0]
    if len(fails):
        worst = fails.sort_values("fail_rate").iloc[-1]
        out.append(f"Highest failure rate: {worst.fail_rate * 100:.0f} % for {worst.method} at {worst.value}.")
    else:
        out.append("No run failed at this threshold.")
    return out


# ====================================================================================== phone over Wi-Fi (§4.3)
@st.cache_resource(show_spinner=False)
def _hub(port, dashboard_port):
    from phone_hub import PhoneHub
    return PhoneHub(port, os.path.join(ROOT, "raw"), dashboard_port=dashboard_port).start()


def _qr_svg(url):
    import io
    import segno
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=6, border=2, dark="#0b1120", light="#ffffff")
    return buf.getvalue().decode()


def _device(ua):
    for key, name in (("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android phone"), ("Macintosh", "Mac"), ("Windows", "Windows PC")):
        if key in (ua or ""):
            return name
    return "browser"


def phone_wifi(run_analysis):
    """Phone records camera + IMU and is controlled from either side; the laptop processes (handout §4.3)."""
    import base64
    hub = _hub(8600, int(st.get_option("server.port") or 8501))
    if hub.error:
        port_busy = any(w in hub.error for w in ("Address already in use", "WinError 10048", "Errno 48", "Errno 98"))
        st.error(f"The phone link could not start: {hub.error}"
                 + (" — another dashboard is already using port 8600: use that one, or close it and reload this page."
                    if port_busy else ""))
        if st.button("↻ Try again"):
            _hub.clear()
            st.rerun()
        return
    c = st.columns([1, 1.7], gap="large")
    with c[0]:
        st.markdown(f'<div style="background:#fff;border:1px solid #e4e9f2;border-radius:18px;padding:12px;text-align:center">'
                    f'<img style="width:100%;max-width:240px" src="data:image/svg+xml;base64,{base64.b64encode(_qr_svg(hub.url).encode()).decode()}"/>'
                    f'<div style="font-family:JetBrains Mono,monospace;font-weight:700;font-size:1.02rem;margin-top:4px">{hub.url}</div></div>',
                    unsafe_allow_html=True)
    with c[1]:
        st.markdown("**Connect the phone (once per session)**")
        st.markdown(
            "1. Put the phone and this laptop on the **same Wi-Fi** network.\n"
            "2. Scan the QR code with the phone camera (or type the address).\n"
            "3. The phone warns *“connection not private”* – the laptop made its own certificate. Tap **Show details → visit this "
            "website** (iPhone) or **Advanced → Proceed** (Android).\n"
            "4. Tap **Connect camera & sensors** and allow camera and motion access.\n"
            "5. Start/stop from the phone **or** with the buttons below – the recording comes to this laptop automatically.")
        st.caption("Camera and IMU are timestamped on the phone's own clock, so no shake synchronisation is needed. "
                   "Hold the phone upright (portrait) with the rear camera forward, and keep it still for 3 s after starting.")
    def live():
        ok = hub.connected
        stt = hub.phone_state if ok else {}
        rec = bool(stt.get("recording"))
        a, rate = hub.imu_window()
        m = st.columns(5)
        m[0].metric("Phone", f"🟢 {_device(hub.ua)}" if ok else "⚪ not connected")
        m[1].metric("Recording", f"🔴 {stt.get('elapsed', 0):.0f} s" if rec else "–")
        m[2].metric("IMU stream", f"{rate:.0f} Hz" if ok and rate else "–")
        m[3].metric("Preview", f"{hub.preview_fps():.1f} fps" if ok and hub.preview_fps() else "–")
        m[4].metric("Markers in view", ", ".join(map(str, hub.preview_ids)) if ok and time.time() - hub.preview_t < 2 and hub.preview_ids else "–")
        b = st.columns([2, 1, 1])
        name = b[0].text_input("Recording name", time.strftime("phone_%Y%m%d_%H%M"), key="wifi_name", label_visibility="collapsed",
                               disabled=rec)
        if b[1].button("● Start on phone", type="primary", use_container_width=True, disabled=not ok or rec or not stt.get("sensors")):
            hub.send("start", name)
        if b[2].button("■ Stop on phone", use_container_width=True, disabled=not rec):
            hub.send("stop")
        if ok and not stt.get("sensors"):
            st.info("Phone connected – tap **Connect camera & sensors** on the phone to enable recording.")
        up = {k: v for k, v in hub.uploads.items() if v["total"] and v["done"] < v["total"]}
        for k, v in up.items():
            st.progress(v["done"] / v["total"], f"Receiving '{k}': {v['done'] / 1e6:.1f} / {v['total'] / 1e6:.1f} MB")
        cc = st.columns([1.2, 1])
        if hub.preview_jpg is not None and time.time() - hub.preview_t < 5:
            cc[0].image(hub.preview_jpg, caption="Live phone camera – the laptop detects markers in it", use_container_width=True)
        else:
            cc[0].caption("No live camera picture yet.")
        if len(a) > 5:
            t = a[:, 0] - a[-1, 0]
            f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
            f.add_trace(go.Scatter(x=t, y=np.linalg.norm(a[:, 1:4], axis=1), line=dict(color="#2563eb", width=1.6), name="|accel| m/s²"), 1, 1)
            f.add_trace(go.Scatter(x=t, y=np.linalg.norm(a[:, 4:7], axis=1), line=dict(color="#f97316", width=1.6), name="|gyro| °/s"), 2, 1)
            f.update_yaxes(title_text="|a| m/s²", row=1, col=1); f.update_yaxes(title_text="|ω| °/s", row=2, col=1)
            f.update_xaxes(title_text="seconds ago", row=2, col=1)
            cc[1].plotly_chart(_fig_layout(f, 300, showlegend=False), use_container_width=True)
        with cc[1].expander("Link log"):
            st.write("\n".join(f"`{t}` {m}" for t, m in list(hub.events)[:12]) or "–")
    st.markdown("#### 📡 Live from the phone")
    st.fragment(live, run_every=0.7)()

    st.markdown("#### 📥 Recordings received")
    recs = hub.recordings()
    if not recs:
        st.caption("Nothing received yet. Recordings appear here as soon as the phone finishes sending them.")
        return
    pick = st.selectbox("Recording", recs, format_func=lambda r: f"{r['name']} · {r.get('duration_s') or 0:.0f} s · "
                        f"{r['n_imu']} IMU samples @ {r['imu_rate_hz']:.0f} Hz", key="wifi_pick")
    m = st.columns(4)
    m[0].metric("Video", f"{(os.path.getsize(pick['video']) / 1e6):.1f} MB" if pick.get("video") else "missing")
    m[1].metric("IMU", f"{pick['imu_rate_hz']:.0f} Hz", f"{pick['n_imu']} samples", delta_color="off")
    m[2].metric("Clock offset", f"{pick['time_offset_s'] * 1e3:+.0f} ms", "same phone clock", delta_color="off")
    m[3].metric("Format", (pick.get("mime") or "?").split("/")[-1])
    c = st.columns([1.4, 1, 1])
    opts = (["Calibrated (calibration/camera.json)"] if os.path.exists(CALIB) else []) + ["Approximate (not calibrated)"]
    cal = c[0].radio("Camera model", opts, key="wifi_cal",
                     help="Calibrate the phone camera once with scripts/calibrate_camera.py for real accuracy; the approximate "
                          "model (~65° field of view) is fine to try the link.")
    msize = c[1].number_input("Marker size [m]", 0.05, 1.0, 0.18, 0.01, key="wifi_ms")
    gt = c[2].file_uploader("Optional gt.csv", type=["csv"], key="wifi_gt")
    reloc = reloc_controls("wifi", has_true_map=False)
    if st.button("⚙️ Build dataset & analyse", type="primary", disabled=not pick.get("video")):
        args = _build_args(pick, cal.startswith("Approx"), msize, gt)
        with st.spinner("Detecting markers, computing visual odometry and building the dataset …"):
            p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))      # Windows consoles default to cp1252
        S.wifi_log = (p.returncode, p.stdout + p.stderr)
        out = os.path.join(ROOT, "data", pick["name"])
        if p.returncode == 0:
            S.ds = Dataset.load(out)
            S.res = run_analysis(S.ds, ["IMU only", "VIO", "VIO + anchors (EKF)", "VIO + landmarks (graph SLAM)"], reloc)
            S.run_info = dict(at=time.strftime("%H:%M:%S"), source=pick["name"])
            S.pop("run_cfg", None)
            st.rerun()
    if S.get("wifi_log"):
        code, log = S.wifi_log
        if code != 0:
            st.error("Building the dataset failed – the log says why.")
        with st.expander("Import log", expanded=code != 0):
            st.code(log[-6000:] or "(no output)")


def _build_args(rec, approximate, marker_size, gt_upload):
    from phone_hub import import_args, write_approx_calib
    calib = write_approx_calib(rec) if approximate else CALIB
    gt = None
    if gt_upload is not None:
        gt = os.path.join(rec["folder"], "gt.csv")
        with open(gt, "wb") as fh:
            fh.write(gt_upload.getbuffer())
    return import_args(rec, calib, marker_size, os.path.join(ROOT, "data", rec["name"]), sys.executable, gt)
