"""What the camera saw in one frame: detected ArUco markers drawn with their outline, ID, distance and 3D axes.

Real recordings: the frame is read from the dataset's video and the detector is re-run on it.
Simulated runs: there are no images, so a synthetic view is rendered from the logged marker poses (T_CM) with a
generic pinhole camera, which shows exactly what the estimator received."""
import os
import cv2
import numpy as np

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

SIM_K = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])        # ~77° horizontal FOV (simulator detects within 70°)
SIM_SIZE = (640, 480)


def _marker_corners(size):
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


def _project(K, Pc):
    uv = (K @ Pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def _draw_axes(img, K, T, length, dist=None):
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    cv2.drawFrameAxes(img, K, np.zeros(5) if dist is None else dist, rvec, T[:3, 3].reshape(3, 1), length, 2)


def _label(img, text, org, color=(255, 255, 255), bg=(17, 24, 39)):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x = int(np.clip(org[0], 2, img.shape[1] - w - 10))
    y = int(np.clip(org[1], h + 8, img.shape[0] - b - 2))
    cv2.rectangle(img, (x, y - h - 6), (x + w + 8, y + b), bg, -1)
    cv2.putText(img, text, (x + 4, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def synthetic_view(ds, frame):
    """RGB image of the simulated camera view at `frame` with every logged detection drawn."""
    w, h = SIM_SIZE
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (236, 240, 245)
    cv2.rectangle(img, (0, h // 2 + 60), (w, h), (214, 220, 228), -1)                # floor (camera held 1.5 m up)
    size = float(ds.meta.get("marker_size", 0.18))
    C = _marker_corners(size)
    dets = []
    for f, i, T in zip(ds.obs_frame, ds.obs_id, ds.obs_T):
        if f != frame:
            continue
        Pc = (T[:3, :3] @ C.T).T + T[:3, 3]
        if (Pc[:, 2] <= 0.05).any():
            continue
        uv = _project(SIM_K, Pc).astype(np.int32)
        cv2.fillPoly(img, [uv], (20, 20, 20))
        inner = (T[:3, :3] @ (C * 0.5).T).T + T[:3, 3]
        cv2.fillPoly(img, [_project(SIM_K, inner).astype(np.int32)], (245, 245, 245))
        cv2.polylines(img, [uv], True, (34, 197, 94), 2, cv2.LINE_AA)
        _draw_axes(img, SIM_K, T, size * 0.8)
        d = float(np.linalg.norm(T[:3, 3]))
        _label(img, f"ID {int(i)}  {d:.2f} m", uv[0] + np.array([0, -6]))
        dets.append(dict(id=int(i), distance_m=d, angle_deg=_view_angle(T)))
    if not dets:
        _label(img, "no marker detected in this frame", (14, 30), (254, 202, 202), (127, 29, 29))
    return img, dets


def _view_angle(T):
    """Angle between the camera's line of sight and the marker normal [deg] (0 = head-on)."""
    n = T[:3, 2]
    v = -T[:3, 3] / np.linalg.norm(T[:3, 3])
    return float(np.degrees(np.arccos(np.clip(abs(n @ v), -1, 1))))


def real_view(ds, frame, dictionary="DICT_4X4_50"):
    """RGB frame from the recording with the detector re-run on it.  None if the video is not available."""
    vid = ds.meta.get("video")
    if not vid or not os.path.exists(vid) or "K" not in ds.meta:
        return None, []
    from .aruco import ArucoDetector
    cap = cv2.VideoCapture(vid)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ds.meta.get("video_frame0", 0)) + int(frame))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        return None, []
    K, dist = np.array(ds.meta["K"]), np.array(ds.meta.get("dist", np.zeros(5)))
    det = ArucoDetector(K, dist, float(ds.meta.get("marker_size", 0.18)), dictionary)
    dets = det.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    out = []
    for d in dets:
        cv2.polylines(bgr, [d["corners"].astype(np.int32)], True, (94, 197, 34), 3, cv2.LINE_AA)
        _draw_axes(bgr, K, d["T_CM"], float(ds.meta.get("marker_size", 0.18)) * 0.8, dist)
        dd = float(np.linalg.norm(d["T_CM"][:3, 3]))
        _label(bgr, f"ID {d['id']}  {dd:.2f} m  reproj {d['reproj_px']:.1f}px", d["corners"][0] + np.array([0, -8]))
        out.append(dict(id=d["id"], distance_m=dd, angle_deg=_view_angle(d["T_CM"]), reproj_px=d["reproj_px"]))
    if not dets:
        _label(bgr, "no marker detected in this frame", (14, 34), (254, 202, 202), (127, 29, 29))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), out


def frame_view(ds, frame):
    """Real frame if the recording's video is available, else the synthetic view.  Returns (rgb, detections, kind)."""
    if not ds.meta.get("simulated"):
        img, dets = real_view(ds, frame)
        if img is not None:
            return img, dets, "video"
    img, dets = synthetic_view(ds, frame)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), dets, "synthetic"
