"""Tests for importing third-party phone recordings (video + IMU CSV)."""
import numpy as np
import pandas as pd
import pytest
from vislam.sim import simulate, SimConfig
from vislam.phone_import import (read_sensor_csv, resample_imu, parse_axes_map, axes_map_to_str, normalise_imu,
                                 coarse_offset, check_axes, assemble_dataset, G)


def test_sensor_logger_columns_are_found_by_name(tmp_path):
    t = np.arange(0, 2, 0.01)
    pd.DataFrame({"time": (1.7e18 + t * 1e9).astype(np.int64), "seconds_elapsed": t,
                  "z": 3 * np.ones_like(t), "y": 2 * np.ones_like(t), "x": np.ones_like(t)}).to_csv(tmp_path / "a.csv", index=False)
    tt, xyz = read_sensor_csv(tmp_path / "a.csv")
    assert np.allclose(np.median(np.diff(tt)), 0.01) and np.allclose(xyz[0], [1, 2, 3])   # x,y,z despite file order z,y,x


def test_phyphox_columns_and_millisecond_time(tmp_path):
    t = np.arange(0, 2000, 10.0)                                            # ms
    pd.DataFrame({"Time (ms)": t, "Acceleration x (m/s^2)": 0.1, "Acceleration y (m/s^2)": 0.2,
                  "Acceleration z (m/s^2)": 9.8, "Absolute acceleration (m/s^2)": 9.8}).to_csv(tmp_path / "p.csv", index=False)
    tt, xyz = read_sensor_csv(tmp_path / "p.csv")
    assert np.isclose(tt[-1], 1.99) and np.allclose(xyz[0], [0.1, 0.2, 9.8])


def test_axes_map_parsing_and_roundtrip():
    M = parse_axes_map("portrait")
    assert np.allclose(M @ [0, 0, 1], [-1, 0, 0])                           # phone z (out of screen) -> body -x
    assert axes_map_to_str(M) == "-z,-x,y"
    for bad in ("x,y", "x,y,y", "x,y,-z"):                                  # wrong length, singular, mirror image
        with pytest.raises(ValueError):
            parse_axes_map(bad)


@pytest.mark.parametrize("sign", [1.0, -1.0])                               # Android / iOS-style gravity sign
def test_still_phone_in_g_units_ends_up_z_up_in_m_s2(sign):
    t = np.arange(0, 6, 0.01)
    acc_p = np.tile([0.0, sign * 1.0, 0.0], (len(t), 1))                    # upright portrait: gravity along phone y, in g
    gyr_p = np.tile([0.01, -0.02, 0.005], (len(t), 1))
    acc, gyr, info = normalise_imu(t, acc_p, gyr_p, parse_axes_map("portrait"))
    assert np.allclose(acc[0], [0, 0, G], atol=1e-6) and np.abs(gyr).max() < 1e-9   # gyro bias removed while still
    assert not info["warnings"]


def test_resample_two_clocks_to_one_uniform_stream():
    ta, tg = np.arange(0, 10, 0.011), np.arange(0.3, 10.3, 0.009)
    t, acc, gyr, rate = resample_imu(ta, np.c_[ta, ta, ta], tg, np.c_[tg, tg, tg])
    assert np.allclose(np.diff(t), 1 / rate) and np.allclose(acc[:, 0], t + 0.3, atol=1e-6)


def test_coarse_offset_finds_a_large_clock_difference():
    rng = np.random.default_rng(0)
    t_c = np.arange(0, 30, 1 / 30)
    burst = lambda t: np.exp(-((t - 6) / 1.2) ** 2) * np.abs(np.sin(2 * np.pi * 1.5 * t)) + 0.3 * np.exp(-((t - 17) / 2) ** 2)
    t_i = np.arange(0, 60, 0.01)
    d = -12.34                                                              # IMU log started 12 s after the video
    w = burst(t_i - d) + 0.01 * rng.standard_normal(len(t_i))
    got, score, conf = coarse_offset(t_c, burst(t_c), t_i, np.abs(w))
    assert abs(got - d) < 0.05 and score > 0.9 and conf > 0.1


def test_axes_check_ok_and_detects_permuted_gyro():
    ds = simulate(SimConfig(path="L", laps=1, seed=0))
    ok = check_axes(ds, np.eye(3))
    assert ok["verdict"].startswith("OK") and ok["median_cos"] > 0.9
    ds.imu_gyr = ds.imu_gyr[:, [1, 2, 0]]                                   # a mis-mapped phone
    bad = check_axes(ds, np.eye(3))
    assert bad["median_cos"] < 0.3 and bad["corrected_axes_map"] == "z,x,y"


def test_assemble_clips_to_common_window_and_renumbers_frames():
    ds = simulate(SimConfig(path="L", laps=1, seed=0))
    cam_t = ds.cam_t + 1.0                                                  # camera clock is 1 s ahead on the IMU clock
    out, t0, f0 = assemble_dataset(ds.imu_t, ds.imu_acc, ds.imu_gyr, cam_t, ds.obs_frame, ds.obs_id, ds.obs_T,
                                   ds.vo_frame, ds.vo_vec, {}, t_start=0.0)
    assert np.isclose(t0, 1.0) and f0 == 0 and out.cam_t[0] == 0 and out.imu_t[0] == 0
    assert out.cam_t[-1] <= out.imu_t[-1] + 1e-9
    out2, t0b, f0b = assemble_dataset(ds.imu_t, ds.imu_acc, ds.imu_gyr, cam_t, ds.obs_frame, ds.obs_id, ds.obs_T,
                                      ds.vo_frame, ds.vo_vec, {}, t_start=3.0)       # drop the first 2 s of video
    assert f0b > 0 and out2.obs_frame.min() >= 0 and out2.obs_frame.max() < len(out2.cam_t)


def test_dataset_roundtrip_without_vo(tmp_path):
    from vislam.dataset import Dataset
    ds = simulate(SimConfig(path="L", laps=1, seed=0))
    ds.vo_frame, ds.vo_vec = np.zeros(0, int), np.zeros((0, 3))
    ds.save(str(tmp_path / "d"))
    assert len(Dataset.load(str(tmp_path / "d")).vo_frame) == 0
