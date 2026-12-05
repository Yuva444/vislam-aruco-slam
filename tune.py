import sys, copy, numpy as np
from dataclasses import replace
sys.path.insert(0, ".")
from vislam.dataset import Dataset
from vislam.pipeline import run_filter
from vislam.ekf import EKFConfig
folder, STILL = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
ds = Dataset.load(folder)
m = ds.imu_t - ds.imu_t[0] < STILL                       # the still seconds at the start of the dataset
bias = ds.imu_gyr[m].mean(0)
scale = 9.81 / np.linalg.norm(ds.imu_acc[m].mean(0))
print(f"still window {STILL} s: gyro bias {np.round(bias, 4)} rad/s | accel scale {scale:.4f}")
fx = copy.copy(ds); fx.imu_gyr = ds.imu_gyr - bias; fx.imu_acc = ds.imu_acc * scale
noisy = EKFConfig(acc_n=0.1, gyr_n=0.01, acc_rw=0.01, gyr_rw=1e-3)
def stats(tr):
    ok = np.isfinite(tr.p).all(1) & np.isfinite(ds.gt_p).all(1)
    e = np.linalg.norm(tr.p[ok] - ds.gt_p[ok], axis=1)
    return f"RMSE {np.sqrt((e**2).mean()):8.2f} m | max {e.max():8.2f} m | end {e[-1]:8.2f} m"
runs = [("as imported, default settings", ds, EKFConfig()),
        ("bias+scale fixed, default settings", fx, EKFConfig()),
        ("bias+scale fixed, gate off", fx, replace(EKFConfig(), gate=False)),
        ("bias+scale fixed, noisier IMU model", fx, noisy),
        ("bias+scale fixed, noisier IMU + gate off", fx, replace(noisy, gate=False))]
for name, d, cfg in runs:
    tr = run_filter(d, ds.map_gt, True, init_from_marker=True, cfg=cfg)
    print(f"Reloc | {name:42s} | {stats(tr)}")
tr = run_filter(fx, None, True, cfg=noisy); print(f"VIO   | {'bias+scale fixed, noisier IMU model':42s} | {stats(tr)}")