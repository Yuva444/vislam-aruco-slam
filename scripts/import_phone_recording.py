"""Turn a phone recording made with third-party apps (video file + IMU CSVs) into a replayable dataset.

  python scripts/import_phone_recording.py --video raw/E1/video.mp4 --session raw/E1/Test-1-2026-12-04_11-39-19.zip \
      --calib calibration/camera.json --marker-size 0.18 --out data/room_E1_simple_r1 \
      [--mount portrait|landscape-left|landscape-right | --axes-map=-z,-x,y] [--gt gt.csv] [--map-gt map_gt.json]

--session takes a Sensor Logger export (folder or the .zip) and picks the right files itself (TotalAcceleration.csv =
accelerometer WITH gravity, Gyroscope.csv).  Without Sensor Logger pass --acc and --gyro instead.  The Camera/ folder of
such an export holds periodic still photos, not a video: record the experiment video separately and pass it as --video.

Capture protocol (docs/PHONE_CAPTURE.md): hold still ~3 s, shake the phone ~3 s while the camera sees a textured scene,
hold still again, then do the experiment.  gt.csv = t,x,y,z with t in VIDEO seconds (tape-measured waypoints are fine)."""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vislam.aruco import ArucoDetector, detect_video
from vislam.dataset import load_map
from vislam.geometry import T_BC_DEFAULT
from vislam.phone_import import (read_sensor_csv, resample_imu, parse_axes_map, axes_map_to_str, normalise_imu,
                                 video_frame_times, sync_video_to_imu, suggest_trim, assemble_dataset, check_axes,
                                 resolve_session_dir, read_session_metadata, load_session_acc, load_session_gyro,
                                 imu_epoch0, still_times_on_imu_clock, motion_summary)
from vislam.vo import direction_vo

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--video", required=True); ap.add_argument("--calib", required=True, help="calibration/camera.json")
ap.add_argument("--session", help="Sensor Logger export (folder or .zip): picks the accelerometer-with-gravity and gyro files")
ap.add_argument("--acc", help="accelerometer CSV WITH gravity (Sensor Logger: TotalAcceleration.csv); overrides --session")
ap.add_argument("--gyro", help="gyroscope CSV; overrides --session")
ap.add_argument("--marker-size", type=float, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--mount", default="portrait", choices=["portrait", "landscape-left", "landscape-right"],
                help="how the phone was held (rear camera facing forward)")
ap.add_argument("--axes-map", help="override --mount, e.g. '-z,-x,y' (body axes written in phone axes)")
ap.add_argument("--acc-unit", default="auto", choices=["auto", "g", "ms2"]); ap.add_argument("--gyro-unit", default="rad", choices=["rad", "deg"])
ap.add_argument("--imu-rate", type=float, help="resample rate [Hz]; default = native accelerometer rate (50-400)")
ap.add_argument("--time-offset", type=float, help="camera->IMU clock offset [s]; skips the automatic shake synchronisation")
ap.add_argument("--sync-max-lag", type=float, default=60.0, help="search range [s] for the automatic synchronisation")
ap.add_argument("--trim-start", type=float, default=0.0, help="drop everything before this time on the IMU clock (e.g. the shake)")
ap.add_argument("--dict", default="DICT_4X4_50"); ap.add_argument("--vo", choices=["none", "direction"], default="direction")
ap.add_argument("--gt"); ap.add_argument("--map-gt"); ap.add_argument("--annotate", action="store_true")
a = ap.parse_args()

if not a.session and not (a.acc and a.gyro):
    ap.error("give --session <Sensor Logger folder or zip>, or both --acc and --gyro")
if not os.path.isfile(a.video):
    sys.exit(f"ERROR: video not found: {os.path.abspath(a.video)} (the Camera/ folder of a Sensor Logger export holds "
             f"only still photos - record the video with a camera app and pass its path)")
cal = json.load(open(a.calib)); K, dist = np.array(cal["K"]), np.array(cal["dist"])
M = parse_axes_map(a.axes_map or a.mount)
os.makedirs(a.out, exist_ok=True)

# ---- IMU: two files, two clocks -> one body-frame stream
sdir, smeta = None, {}
if a.session:
    sdir = resolve_session_dir(a.session); smeta = read_session_metadata(sdir)
if a.acc:
    t_a, acc_p = read_sensor_csv(a.acc); acc_label = os.path.basename(a.acc)
else:
    t_a, acc_p, acc_label = load_session_acc(sdir)
if a.gyro:
    t_g, gyr_p = read_sensor_csv(a.gyro); gyr_label = os.path.basename(a.gyro)
else:
    t_g, gyr_p, gyr_label = load_session_gyro(sdir)
print(f"IMU files: accel <- {acc_label} | gyro <- {gyr_label}"
      + (f" | {smeta.get('device', '?')} ({smeta.get('platform', '?')}, Sensor Logger {smeta.get('app_version', '?')})" if smeta else ""))
epoch0 = imu_epoch0(smeta, t_a, t_g)
t_imu, acc_p, gyr_p, rate = resample_imu(t_a, acc_p, t_g, gyr_p, a.imu_rate)
acc, gyr, info = normalise_imu(t_imu, acc_p, gyr_p, M, a.acc_unit, a.gyro_unit)
if info["gravity_free"]:
    sys.exit(f"ERROR: {acc_label} is linear acceleration (gravity already removed, |a| ~ 0). Use the accelerometer that "
             f"includes gravity: Sensor Logger's TotalAcceleration.csv (--session picks it automatically).")
print(f"IMU: {len(t_imu)} samples @ {rate:.0f} Hz, {t_imu[-1]:.1f} s | accel {info['acc_unit']} sign {info['acc_sign']:+.0f} | "
      f"|a| still = {info['still_accel_norm']:.2f} | gyro bias removed: {info['gyro_bias_removed']}")
for w in info["warnings"]:
    print("  WARNING:", w)

ms = motion_summary(t_imu, gyr)
print(f"motion: {ms['duration_s']:.0f} s, peak gyro {ms['gyro_max']:.2f} rad/s, opening shake: {'yes' if ms['has_shake'] else 'NO'}")
if ms["gyro_max"] < 0.5 and a.time_offset is None:
    sys.exit("ERROR: the phone hardly moved (peak gyro < 0.5 rad/s), so there is nothing to synchronise the video with and "
             "no motion to estimate. Record again following docs/PHONE_CAPTURE.md (3 s still, 3 s shake, 2 s still, experiment) "
             "or pass --time-offset if you know the clock offset.")
if not ms["has_shake"] and a.time_offset is None:
    print("  WARNING: no opening shake (gyro > 1 rad/s in the first 25 s): the automatic synchronisation will be unreliable.")
if sdir:
    stills = still_times_on_imu_clock(sdir, epoch0)
    if stills:
        print(f"note: Camera/ holds {len(stills)} still photo(s) at t = {', '.join(f'{t:.1f}' for _, t in stills)} s on the IMU clock. "
              f"Stills are not video - the pipeline needs --video; the stills can only serve camera calibration.")

# ---- camera clock and synchronisation
frame_t, has_pts = video_frame_times(a.video)
if len(frame_t) < 10:
    sys.exit(f"ERROR: could not read frames from {a.video} (phones often record HEVC: re-encode with "
             f"`ffmpeg -i in.mp4 -c:v libx264 -crf 18 -an out.mp4`)")
print(f"video: {len(frame_t)} frames, {frame_t[-1] - frame_t[0]:.1f} s, "
      f"{'container timestamps' if has_pts else 'WARNING: no usable frame timestamps, assuming constant fps'}")
sync = {}
if a.time_offset is None:
    sync = sync_video_to_imu(a.video, frame_t, t_imu, gyr, a.sync_max_lag)
    offset = sync["offset"]
    print(f"sync: offset {offset:+.3f} s (fine score {sync['score']:.2f}, coarse peak margin {sync['confidence']:.2f})")
    if sync["score"] < 0.5 or sync["confidence"] < 0.15:
        print("  WARNING: synchronisation looks unreliable. Make sure the recording starts with a clear shake in a "
              "textured scene, or pass --time-offset by hand.")
else:
    offset = a.time_offset

# ---- detection and VO on the full video, then clip to the common window
det = ArucoDetector(K, dist, a.marker_size, a.dict)
_, fr, ids, Ts = detect_video(a.video, det, frame_t, f"{a.out}/annotated.mp4" if a.annotate else None)
vo_f, vo_v = (np.zeros(0, int), np.zeros((0, 3)))
if a.vo == "direction":
    vo_f, vo_v = direction_vo(a.video, K, dist, T_BC_DEFAULT)
hint = suggest_trim(t_imu, gyr)
if a.trim_start == 0 and hint is not None:
    print(f"hint: opening shake ends at about t = {hint:.1f} s on the IMU clock; consider --trim-start {hint:.1f} so the "
          f"shake is not integrated as motion")
meta = {"name": os.path.basename(a.out.rstrip("/\\")), "simulated": False, "T_BC": T_BC_DEFAULT.tolist(),
        "marker_size": a.marker_size, "vo_kind": "direction", "cam_imu_offset_s": float(offset), "K": K.tolist(),
        "dist": dist.tolist(), "imu_rate": float(rate),
        "source": {"kind": "phone", "mount": a.axes_map or a.mount, "axes_map": axes_map_to_str(M), "imu": info,
                   "sync": {k: float(v) for k, v in sync.items()}, "trim_start_s": a.trim_start,
                   "files": {"accel": acc_label, "gyro": gyr_label}, "session": smeta, "motion": ms}}
ds, t0, f0 = assemble_dataset(t_imu, acc, gyr, frame_t + offset, fr, ids, Ts, vo_f, vo_v, meta, a.trim_start)
ds.meta["video"], ds.meta["video_frame0"] = os.path.abspath(a.video), int(f0)     # lets the dashboard show the frames
if a.map_gt:
    ds.map_gt = load_map(a.map_gt)
if a.gt:
    g = pd.read_csv(a.gt)
    tv = frame_t[f0:f0 + len(ds.cam_t)]                         # GT times are read off the video
    ds.gt_p = np.column_stack([np.interp(tv, g["t"], g[c]) for c in ("x", "y", "z")])
    ds.gt_R = np.tile(np.eye(3), (len(ds.cam_t), 1, 1))         # placeholder only
    ds.meta["gt_has_rotation"] = False
ds.save(a.out)
print(f"{a.out}: {len(ds.cam_t)} frames, {len(ds.obs_id)} detections, {len(ds.imu_t)} IMU samples, {len(ds.vo_frame)} VO rows")

# ---- do the gyro axes agree with what the camera saw?
chk = check_axes(ds, M)
print("axes check:", chk["verdict"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in chk.items()
                                      if k in ("n", "median_cos", "scale_cam_over_gyro", "corrected_axes_map")})
