"""Pull checkerboard frames out of a phone VIDEO for camera calibration.

Record the calibration video with the SAME app, resolution, zoom and stabilisation setting as the experiment videos
(intrinsics change with all of them), moving the board through the frame at different distances and tilts.

  python scripts/extract_calib_frames.py raw/calib.mp4 --out calibration/img --board 9 6
  python scripts/calibrate_camera.py "calibration/img/*.jpg" --board 9 6 --square-mm 25"""
import argparse, os
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--out", default="calibration/img")
ap.add_argument("--board", type=int, nargs=2, default=[9, 6], help="INNER corners (cols rows)")
ap.add_argument("--every", type=int, default=5, help="test every Nth frame"); ap.add_argument("--max", type=int, default=30)
ap.add_argument("--min-shift-px", type=float, default=25.0, help="skip views too similar to the last saved one")
ap.add_argument("--min-sharpness", type=float, default=60.0, help="Laplacian variance; rejects motion blur")
a = ap.parse_args()
if not os.path.isfile(a.video):
    raise SystemExit(f"video not found: {os.path.abspath(a.video)}\n  create the folder / pass the full path (quote it if it has spaces)")
os.makedirs(a.out, exist_ok=True)
cap, last, n, f = cv2.VideoCapture(a.video), None, 0, 0
flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
while n < a.max:
    ok, img = cap.read()
    if not ok:
        break
    f += 1
    if f % a.every:
        continue
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(g, cv2.CV_64F).var() < a.min_sharpness:
        continue
    found, c = cv2.findChessboardCorners(g, tuple(a.board), flags)
    if not found:
        continue
    c = c.reshape(-1, 2)
    if last is not None and np.linalg.norm(c - last, axis=1).mean() < a.min_shift_px:
        continue
    cv2.imwrite(f"{a.out}/calib_{n:03d}.jpg", img)
    last, n = c, n + 1
print(f"saved {n} views to {a.out} (frame size {img.shape[1]}x{img.shape[0]})")
if n < 15:
    print("WARNING: fewer than 15 views; record more of the board at varied distances/tilts (need >= 8, aim for 15-25).")
