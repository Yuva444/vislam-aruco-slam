"""Import a recording made with third-party phone apps (a video + a 3-axis IMU logger) into a replayable Dataset.

Why: the pipeline needs synchronised camera + IMU streams.  A phone already contains both sensors, and apps such as
Sensor Logger or phyphox export the IMU as CSV.  This module turns those two loose files into the dataset format
of vislam/dataset.py.  Only the *glue* is new; detection (aruco.py), VO (vo.py) and estimation are unchanged.

What it handles
  * CSV column discovery (Sensor Logger, phyphox, generic "time,x,y,z") and automatic time-unit detection
  * accelerometer and gyroscope logged on separate clocks -> one uniform IMU stream
  * units (g -> m/s^2, deg/s -> rad/s), sign convention of gravity, phone axes -> body frame (x fwd, y left, z up)
  * per-frame video timestamps (phones record variable frame rate)
  * camera <-> IMU clock offset from a start-of-recording shake (coarse search over +-60 s, then fine refinement)
  * a marker-based check that the gyro axes agree with the camera (the #1 cause of divergence)
"""
import atexit
import itertools
import os
import re
import shutil
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd

from .calibration import estimate_time_offset
from .dataset import Dataset
from .geometry import Exp, Log

G = 9.80665
# body axes (x fwd, y left, z up) written in phone axes (x right, y up the screen, z out of the screen).
# The rear camera looks along -z_phone.  The default T_BC of the repo then needs no change.
MOUNTS = {"portrait": "-z,-x,y", "landscape-left": "-z,y,x", "landscape-right": "-z,-y,-x"}


# ----------------------------------------------------------------------------------------- reading IMU CSVs
def _col(cols, pattern):
    for c in cols:
        if re.search(pattern, str(c).strip().lower()):
            return c
    return None


def _unit_scale(t):
    """Seconds per tick: pick the scale that makes the median sample spacing a plausible 5 Hz - 2 kHz."""
    dt = float(np.median(np.diff(t)))
    for s in (1.0, 1e-3, 1e-6, 1e-9):
        if 5e-4 <= dt * s <= 0.2:
            return s
    raise ValueError(f"cannot infer the time unit (median spacing {dt})")


def read_sensor_csv(path):
    """One 3-axis sensor file -> (t [s], xyz (N,3)).  x/y/z are found by column NAME, so 'time,seconds_elapsed,z,y,x'
    (Sensor Logger) and 'Time (s),Acceleration x (m/s^2),...' (phyphox) both work."""
    df = pd.read_csv(path)
    cols = list(df.columns)
    tc = _col(cols, r"^seconds_elapsed$") or _col(cols, r"^time") or _col(cols, r"time")
    axes = [_col(cols, rf"(^|[^a-z]){a}([^a-z]|$)") for a in "xyz"]
    if tc is None or None in axes:
        raise ValueError(f"{path}: need a time column and x/y/z columns, found {cols}")
    t, xyz = df[tc].to_numpy(float), df[axes].to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(xyz).all(1)
    t, xyz = t[ok], xyz[ok]
    order = np.argsort(t, kind="stable")
    t, xyz = t[order], xyz[order]
    keep = np.r_[True, np.diff(t) > 0]                      # drop duplicated timestamps
    t, xyz = t[keep], xyz[keep]
    return t * _unit_scale(t), xyz


def resample_imu(t_a, acc, t_g, gyr, rate=None):
    """Accelerometer and gyroscope have their own timestamps -> one uniform stream.  Returns t (from 0), acc, gyr, rate."""
    if rate is None:
        rate = float(np.clip(round(1.0 / np.median(np.diff(t_a))), 50, 400))
    lo, hi = max(t_a[0], t_g[0]), min(t_a[-1], t_g[-1])
    if hi - lo < 5.0:
        raise ValueError("accelerometer and gyroscope overlap by < 5 s - are both files from the same recording?")
    t = np.arange(lo, hi, 1.0 / rate)
    f = lambda tt, v: np.column_stack([np.interp(t, tt, v[:, j]) for j in range(3)])
    return t - lo, f(t_a, acc), f(t_g, gyr), rate


# ------------------------------------------------------------------------------- phone axes -> body frame
def parse_axes_map(spec):
    """'portrait' | '-z,-x,y' -> 3x3 rotation M with  v_body = M @ v_phone  (each token = one body axis in phone axes)."""
    toks = MOUNTS.get(spec, spec).replace(" ", "").lower().split(",")
    if len(toks) != 3:
        raise ValueError(f"axes map needs 3 comma-separated tokens, got {spec!r}")
    M = np.zeros((3, 3))
    for i, tok in enumerate(toks):
        axis = tok.lstrip("+-")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"bad axis token {tok!r}")
        M[i, "xyz".index(axis)] = -1.0 if tok.startswith("-") else 1.0
    if not np.isclose(np.linalg.det(M), 1.0):
        raise ValueError(f"axes map {spec!r} is a mirror image (det = {np.linalg.det(M):+.0f}); flip one sign")
    return M


def axes_map_to_str(M):
    out = []
    for row in np.rint(M).astype(int):
        j = int(np.flatnonzero(row)[0])
        out.append(("-" if row[j] < 0 else "") + "xyz"[j])
    return ",".join(out)


def normalise_imu(t, acc_p, gyr_p, M, acc_unit="auto", gyro_unit="rad", still_s=2.0, zero_gyro_bias=True):
    """Phone-frame raw samples -> body-frame specific force [m/s^2] and angular rate [rad/s].

    Assumes the first `still_s` seconds are stationary (the capture protocol asks for this).
    Returns acc, gyr, info (info['warnings'] lists everything that looks wrong)."""
    n = max(10, int(still_s / np.median(np.diff(t))))
    warn = []
    gravity_free = looks_gravity_free(acc_p)
    if gravity_free:
        warn.append("the accelerometer file looks like LINEAR acceleration (gravity already removed, |a| ~ 0): use the file "
                    "that includes gravity (Sensor Logger: TotalAcceleration.csv, or --session to pick it automatically)")
    norm0 = float(np.linalg.norm(acc_p[:n].mean(0)))
    if acc_unit == "auto":
        acc_unit = "g" if 0.7 < norm0 < 1.3 else "ms2"
    acc = (acc_p * (G if acc_unit == "g" else 1.0)) @ M.T
    gyr = (gyr_p * (np.pi / 180 if gyro_unit == "deg" else 1.0)) @ M.T
    m = acc[:n].mean(0)
    sign = 1.0
    if abs(m[2]) > 0.7 * np.linalg.norm(m):
        sign = -1.0 if m[2] < 0 else 1.0                    # iOS-style loggers report gravity with the opposite sign
    else:
        warn.append("gravity is not along body-z during the first seconds: wrong --mount, or the phone was not held "
                    "still/upright at the start (the axes check after import will tell which)")
    acc = acc * sign
    if gyro_unit == "rad" and np.percentile(np.linalg.norm(gyr, axis=1), 99) > 15.0:
        warn.append("gyro values look like deg/s (99th percentile > 15 'rad/s'): try --gyro-unit deg")
    m = acc[:n].mean(0)
    if abs(np.linalg.norm(m) - G) > 0.6:
        warn.append(f"|accel| while still = {np.linalg.norm(m):.2f} m/s^2 (expected 9.81): check --acc-unit")
    gstd = float(np.linalg.norm(gyr[:n].std(0)))
    bias = gyr[:n].mean(0)
    if gstd > 0.05:
        warn.append(f"gyro not still in the first {still_s:.0f} s (std {gstd:.3f} rad/s); gyro bias was not removed")
    elif zero_gyro_bias:
        gyr = gyr - bias
    info = {"acc_unit": acc_unit, "acc_sign": sign, "still_accel_norm": float(np.linalg.norm(m)),
            "still_gravity_body": m.tolist(), "gyro_bias_rad_s": bias.tolist(), "gyro_still_std": gstd,
            "gyro_bias_removed": bool(zero_gyro_bias and gstd <= 0.05), "gravity_free": gravity_free,
            "warnings": warn}
    return acc, gyr, info


# ------------------------------------------------------------------ Sensor Logger session folders (Android / iOS)
def looks_gravity_free(acc_p, thr=0.5):
    """True if an accelerometer stream is LINEAR acceleration (gravity removed): a phone that has gravity in the signal
    reads ~1 (g) or ~9.8 (m/s^2) all the time, so its median |a| is far above `thr`."""
    return bool(np.median(np.linalg.norm(acc_p, axis=1)) < thr)


def resolve_session_dir(path):
    """A Sensor Logger export given as a folder or as the .zip it was shared as -> the folder holding the CSV files."""
    path = str(path)
    if os.path.isfile(path) and path.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp(prefix="phone_session_")
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)
        path = tmp
    if not os.path.isdir(path):
        raise FileNotFoundError(f"session not found: {path}")
    for root, _, files in os.walk(path):                       # the CSVs may sit one folder down inside the zip
        if "Gyroscope.csv" in files or "GyroscopeUncalibrated.csv" in files:
            return root
    raise FileNotFoundError(f"{path}: no Gyroscope.csv found - is this a Sensor Logger export?")


def find_session_files(folder):
    """Non-empty known sensor files in a session folder -> {name without .csv: path}."""
    names = ("TotalAcceleration", "Accelerometer", "AccelerometerUncalibrated", "Gravity", "Gyroscope",
             "GyroscopeUncalibrated", "Orientation")
    out = {}
    for n in names:
        p = os.path.join(str(folder), n + ".csv")
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            out[n] = p
    return out


def read_session_metadata(folder):
    """Metadata.csv of a Sensor Logger export -> device, platform, app version, recording epoch [ms], sample rates.
    (The device id is deliberately not copied.)"""
    p = os.path.join(str(folder), "Metadata.csv")
    if not os.path.isfile(p):
        return {}
    row = pd.read_csv(p).iloc[0]
    out = {}
    for key, col in (("device", "device name"), ("platform", "platform"), ("app_version", "appVersion"),
                     ("recording_time", "recording time"), ("timezone", "recording timezone"),
                     ("sensors", "sensors"), ("sample_rate_ms", "sampleRateMs")):
        if col in row.index and pd.notna(row[col]):
            out[key] = str(row[col])
    if "recording epoch time" in row.index and pd.notna(row["recording epoch time"]):
        out["epoch_ms"] = float(row["recording epoch time"])
    return out


def load_session_acc(folder):
    """Accelerometer WITH gravity from a session folder -> (t [s], xyz, label).  Order of preference:
    TotalAcceleration.csv > Accelerometer.csv (if it contains gravity, e.g. iOS in g) >
    Accelerometer.csv (linear) + Gravity.csv > AccelerometerUncalibrated.csv."""
    f = find_session_files(folder)
    if "TotalAcceleration" in f:
        t, a = read_sensor_csv(f["TotalAcceleration"])
        return t, a, "TotalAcceleration.csv"
    if "Accelerometer" in f:
        t, a = read_sensor_csv(f["Accelerometer"])
        if not looks_gravity_free(a):
            return t, a, "Accelerometer.csv"
        if "Gravity" in f:                                      # linear acceleration + gravity = specific force
            tg, g = read_sensor_csv(f["Gravity"])
            keep = (t >= tg[0]) & (t <= tg[-1])
            gi = np.column_stack([np.interp(t[keep], tg, g[:, j]) for j in range(3)])
            return t[keep], a[keep] + gi, "Accelerometer.csv + Gravity.csv (linear acceleration + gravity)"
    if "AccelerometerUncalibrated" in f:
        t, a = read_sensor_csv(f["AccelerometerUncalibrated"])
        if not looks_gravity_free(a):
            return t, a, "AccelerometerUncalibrated.csv"
    raise FileNotFoundError(f"{folder}: no accelerometer file that includes gravity (looked for TotalAcceleration.csv, "
                            f"Accelerometer.csv with gravity, Accelerometer.csv + Gravity.csv). Enable 'Total "
                            f"Acceleration' in the logger or pass --acc explicitly.")


def load_session_gyro(folder):
    f = find_session_files(folder)
    for n in ("Gyroscope", "GyroscopeUncalibrated"):
        if n in f:
            t, g = read_sensor_csv(f[n])
            return t, g, n + ".csv"
    raise FileNotFoundError(f"{folder}: no Gyroscope.csv")


def imu_epoch0(meta, t_a, t_g):
    """Unix time [s] of IMU time 0 (the first sample of the uniform stream made by resample_imu), or None.
    Lets photos/videos that carry a Unix timestamp be placed on the IMU clock."""
    if "epoch_ms" not in meta:
        return None
    return meta["epoch_ms"] * 1e-3 + max(float(t_a[0]), float(t_g[0]))


def still_times_on_imu_clock(folder, epoch0):
    """Camera/<unix ms>.jpg stills of a session -> [(path, t on the IMU clock [s])].  These are photos, not video."""
    cam = os.path.join(str(folder), "Camera")
    out = []
    if epoch0 is None or not os.path.isdir(cam):
        return out
    for n in sorted(os.listdir(cam)):
        m = re.fullmatch(r"(\d{12,})\.(jpe?g|png)", n.lower())
        if m:
            out.append((os.path.join(cam, n), int(m.group(1)) * 1e-3 - epoch0))
    return out


def motion_summary(t, gyr, shake_thr=1.0):
    """How much the phone moved: duration, peak/99th-percentile |gyro| and whether an opening shake exists.
    Synchronisation with the video needs a shake; the experiment itself needs motion."""
    w = np.linalg.norm(gyr, axis=1)
    return {"duration_s": float(t[-1] - t[0]), "gyro_max": float(w.max()), "gyro_p99": float(np.percentile(w, 99)),
            "has_shake": suggest_trim(t, gyr, thr=shake_thr) is not None}


# --------------------------------------------------------------------------------------------- video clock
def video_frame_times(video):
    """Per-frame presentation timestamps [s].  Phone video is variable frame rate, so f/fps is wrong.
    Falls back to f/fps (flag False) if the container gives no usable timestamps."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts = []
    while cap.grab():
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) * 1e-3)
    cap.release()
    ts = np.array(ts)
    ok = len(ts) > 2 and bool(np.all(np.diff(ts) > 0))
    return (ts if ok else np.arange(len(ts)) / fps), ok


def video_motion_energy(video, times, max_seconds=40.0, size=(160, 90)):
    """Image-change rate per frame pair (a cheap proxy for |angular rate|), at the pair's mid-time."""
    cap = cv2.VideoCapture(video)
    prev, tm, e = None, [], []
    for k, t in enumerate(times):
        if t - times[0] > max_seconds:
            break
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            dt = t - times[k - 1]
            tm.append(0.5 * (t + times[k - 1]))
            e.append(float(np.abs(g - prev).mean() / dt))
        prev = g
    cap.release()
    e = np.convolve(np.array(e), np.ones(3) / 3, mode="same")
    return np.array(tm), e


# --------------------------------------------------------------------------------------- clock synchronisation
def coarse_offset(t_cam, e_cam, t_imu, w_imu, max_lag=60.0, rate=50.0, min_overlap=8.0):
    """Lag d maximising corr(e_cam(t), w_imu(t + d)) over +-max_lag.  Camera time + d = IMU time.
    Returns (d, score, confidence); confidence = peak minus the best peak further than 1 s away."""
    grid = np.arange(t_cam[0], t_cam[-1], 1.0 / rate)
    a = np.interp(grid, t_cam, e_cam)
    lags = np.arange(-max_lag, max_lag, 1.0 / rate)
    score = np.full(len(lags), -1.0)
    for k, d in enumerate(lags):
        g2 = grid + d
        v = (g2 >= t_imu[0]) & (g2 <= t_imu[-1])
        if v.sum() < min_overlap * rate:
            continue
        x, y = a[v], np.interp(g2[v], t_imu, w_imu)
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        score[k] = np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std())
    j = int(np.argmax(score))
    far = np.abs(lags - lags[j]) > 1.0
    return float(lags[j]), float(score[j]), float(score[j] - score[far].max()) if far.any() else 0.0


def sync_video_to_imu(video, frame_t, t_imu, gyr, max_lag=60.0):
    """Estimate d (camera time + d = IMU time) from the opening shake.  Returns dict(offset, score, confidence)."""
    tm, e = video_motion_energy(video, frame_t)
    w = np.linalg.norm(gyr, axis=1)
    d0, s0, conf = coarse_offset(tm, e, t_imu, w, max_lag)
    d1, s1 = estimate_time_offset(t_imu, w, tm + d0, e, max_lag=0.25, rate=200.0)   # existing fine estimator
    return {"offset": d0 + d1, "score": s1, "confidence": conf, "coarse": d0}


def suggest_trim(t_imu, gyr, search_s=25.0, thr=1.0, margin=1.5):
    """End of the opening shake (gyro > thr rad/s inside the first search_s) + margin, or None."""
    w = np.linalg.norm(gyr, axis=1)
    hot = np.flatnonzero((t_imu < t_imu[0] + search_s) & (w > thr))
    return float(t_imu[hot[-1]] + margin) if len(hot) else None


# --------------------------------------------------------------------- do the gyro axes agree with the camera?
def rotation_pairs(ds, span_s=0.4, min_angle=0.15):
    """Rotation of the platform over ~span_s seen two ways, both as body-frame rotation vectors [rad]:
    from the SAME marker in two frames (camera) and from the integrated gyro.  Longer spans than one frame make the
    marker-PnP rotation noise small compared with the signal.  Returns (phi_cam (N,3), phi_gyro (N,3))."""
    obs, R_BC = ds.obs_by_frame(), ds.T_BC[:3, :3]
    k = max(2, int(round(span_s / np.median(np.diff(ds.cam_t)))))
    pc, pg = [], []
    for f in sorted(obs):
        if f + k not in obs:
            continue
        a, b = dict(obs[f]), dict(obs[f + k])
        common = set(a) & set(b)
        if not common:
            continue
        i = min(common, key=lambda m: np.linalg.norm(a[m][:3, 3]))                # nearest marker: best pose
        phi_c = R_BC @ Log(a[i][:3, :3] @ b[i][:3, :3].T)                           # camera f -> f+k, as body vector
        j0, j1 = np.searchsorted(ds.imu_t, [ds.cam_t[f], ds.cam_t[f + k]])
        if j1 - j0 < 2:
            continue
        R = np.eye(3)
        for j in range(j0, j1):
            R = R @ Exp(ds.imu_gyr[j] * (ds.imu_t[min(j + 1, len(ds.imu_t) - 1)] - ds.imu_t[j]))
        phi_g = Log(R)
        if np.linalg.norm(phi_c) > min_angle and np.linalg.norm(phi_g) > min_angle:
            pc.append(phi_c); pg.append(phi_g)
    return np.array(pc).reshape(-1, 3), np.array(pg).reshape(-1, 3)


def _cos(u, v):
    return np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)


def check_axes(ds, current_map=None):
    """Do gyro and camera agree on how the platform rotated?  If not, search the 24 axis permutations for the
    correction that fixes it.  `current_map` = the 3x3 phone->body matrix used at import; if given, the result holds
    'corrected_axes_map', the --axes-map string to re-import with."""
    pc, pg = rotation_pairs(ds)
    if len(pc) < 8:
        return {"n": int(len(pc)), "verdict": "not enough rotation seen through markers to check the axes "
                                              "(rotate the phone more while a marker is in view)"}
    cur = float(np.median(_cos(pc, pg)))
    best, best_cos = np.eye(3), cur
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            C = np.zeros((3, 3))
            for i, (p_, s_) in enumerate(zip(perm, signs)):
                C[i, p_] = s_
            if np.linalg.det(C) < 0:
                continue
            c = float(np.median(_cos(pc, pg @ C.T)))
            if c > best_cos + 1e-6:
                best, best_cos = C, c
    ratio = float(np.median(np.linalg.norm(pc, axis=1) / np.linalg.norm(pg, axis=1)))
    out = {"n": int(len(pc)), "median_cos": cur, "scale_cam_over_gyro": ratio, "best_correction": best,
           "best_cos": best_cos}
    if cur > 0.8 and 0.7 < ratio < 1.4:
        out["verdict"] = "OK: gyro axes and scale agree with the camera"
    elif cur > 0.8:
        out["verdict"] = f"axes OK but the rotation scale is off (camera/gyro = {ratio:.2f}): check units and the time sync"
    elif best_cos > 0.8:
        out["verdict"] = "axes mismatch: a consistent mapping exists, re-import with the corrected --axes-map"
        if current_map is not None:
            out["corrected_axes_map"] = axes_map_to_str(best @ current_map)
    else:
        out["verdict"] = "no consistent mapping found: time sync is probably wrong, or too few good marker views"
    return out


# ------------------------------------------------------------------------------------------------- assembling
def assemble_dataset(imu_t, acc, gyr, cam_t, obs_frame, obs_id, obs_T, vo_f, vo_v, meta, t_start=0.0):
    """Clip every stream to the common time window (and to >= t_start on the IMU clock), rebase to t = 0 and renumber
    the camera frames.  Returns (Dataset, t0, f0): t0 = removed time, f0 = index of the first kept video frame."""
    t0 = max(float(imu_t[0]), float(cam_t[0]), float(t_start))
    t1 = min(float(imu_t[-1]), float(cam_t[-1]))
    fr = np.flatnonzero((cam_t >= t0) & (cam_t <= t1))
    if len(fr) < 10:
        raise ValueError("fewer than 10 camera frames inside the IMU window - check the time offset / --trim-start")
    f0, f1 = int(fr[0]), int(fr[-1])
    ki = (imu_t >= t0) & (imu_t <= t1)
    km = (obs_frame >= f0) & (obs_frame <= f1)
    kv = (vo_f >= f0) & (vo_f <= f1)
    ds = Dataset(imu_t[ki] - t0, acc[ki], gyr[ki], cam_t[f0:f1 + 1] - t0, obs_frame[km] - f0, obs_id[km], obs_T[km],
                 vo_f[kv] - f0, vo_v[kv], dict(meta))
    return ds, t0, f0
