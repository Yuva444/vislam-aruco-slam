"""Tests for importing a Sensor Logger (Android/iOS) export folder or zip: file choice, linear-vs-total acceleration,
epoch alignment of the Camera/ stills, motion check."""
import zipfile
import numpy as np
import pandas as pd
import pytest
from vislam.phone_import import (resolve_session_dir, find_session_files, read_session_metadata, load_session_acc,
                                 load_session_gyro, imu_epoch0, still_times_on_imu_clock, motion_summary,
                                 looks_gravity_free, normalise_imu, parse_axes_map, G)

EPOCH_MS = 1_796_384_359_358


def _csv(path, t, x, y, z, rate_hz=100):
    # Sensor Logger writes: time (ns, Unix), seconds_elapsed, then the axes in the order z, y, x
    pd.DataFrame({"time": (EPOCH_MS * 1e6 + t * 1e9).astype(np.int64), "seconds_elapsed": t, "z": z, "y": y, "x": x}
                 ).to_csv(path, index=False)


def make_session(folder, still=True, stills=("1796384370105.jpg",)):
    """Upright portrait phone (gravity along phone +y), Android style: Accelerometer.csv is LINEAR acceleration."""
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(0.15, 12.0, 0.01)
    n = len(t)
    rng = np.random.default_rng(1)
    lin = 0.02 * rng.standard_normal((n, 3))
    grav = np.tile([-0.07, 9.80, -0.20], (n, 1))
    _csv(folder / "Accelerometer.csv", t, lin[:, 0], lin[:, 1], lin[:, 2])
    _csv(folder / "Gravity.csv", t, grav[:, 0], grav[:, 1], grav[:, 2])
    tot = lin + grav
    _csv(folder / "TotalAcceleration.csv", t + 0.06, tot[:, 0], tot[:, 1], tot[:, 2])
    w = 0.01 * rng.standard_normal((n, 3))
    if not still:
        w[400:600] += 4.0 * np.sin(2 * np.pi * 2 * t[400:600])[:, None]       # a shake
    _csv(folder / "Gyroscope.csv", t + 0.02, w[:, 0], w[:, 1], w[:, 2])
    (folder / "Annotation.csv").write_text("")                                  # Sensor Logger writes an empty one
    pd.DataFrame([{"version": 3, "device name": "TestPhone", "recording epoch time": EPOCH_MS, "recording time": "x",
                   "recording timezone": "Asia/Kolkata", "platform": "android", "appVersion": "1.70",
                   "device id": "SECRET-ID", "sensors": "Accelerometer|Gyroscope", "sampleRateMs": "10|10",
                   "standardisation": False, "platform version": 35}]).to_csv(folder / "Metadata.csv", index=False)
    cam = folder / "Camera"
    cam.mkdir(exist_ok=True)
    for s in stills:
        (cam / s).write_bytes(b"jpg")
    return folder


def test_total_acceleration_is_preferred_and_columns_found_by_name(tmp_path):
    d = make_session(tmp_path / "s")
    t, a, label = load_session_acc(d)
    assert label == "TotalAcceleration.csv" and not looks_gravity_free(a)
    assert abs(np.linalg.norm(a, axis=1).mean() - 9.8) < 0.1 and a[:, 1].mean() > 9                 # y = up the screen
    tg, g, gl = load_session_gyro(d)
    assert gl == "Gyroscope.csv" and g.shape[1] == 3


def test_linear_acceleration_plus_gravity_is_the_fallback(tmp_path):
    d = make_session(tmp_path / "s")
    (d / "TotalAcceleration.csv").unlink()
    t, a, label = load_session_acc(d)
    assert "Gravity.csv" in label and abs(np.median(np.linalg.norm(a, axis=1)) - 9.8) < 0.1


def test_linear_only_session_is_refused_with_a_useful_message(tmp_path):
    d = make_session(tmp_path / "s")
    (d / "TotalAcceleration.csv").unlink(); (d / "Gravity.csv").unlink()
    with pytest.raises(FileNotFoundError, match="includes gravity"):
        load_session_acc(d)


def test_gravity_free_file_is_flagged_by_normalise_imu(tmp_path):
    d = make_session(tmp_path / "s")
    from vislam.phone_import import read_sensor_csv
    t, lin = read_sensor_csv(d / "Accelerometer.csv")
    acc, gyr, info = normalise_imu(t, lin, np.zeros_like(lin), parse_axes_map("portrait"))
    assert info["gravity_free"] and "TotalAcceleration" in info["warnings"][0]
    t, tot = read_sensor_csv(d / "TotalAcceleration.csv")
    acc, gyr, info = normalise_imu(t, tot, np.zeros_like(tot), parse_axes_map("portrait"))
    assert not info["gravity_free"] and not info["warnings"] and abs(acc[0, 2] - 9.8) < 0.2         # gravity along body z


def test_zip_and_nested_folder_are_resolved(tmp_path):
    d = make_session(tmp_path / "Test-1")
    zp = tmp_path / "Test-1.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in d.rglob("*"):
            if f.is_file():
                z.write(f, "Test-1/" + str(f.relative_to(d)))                                       # one folder down
    got = resolve_session_dir(zp)
    assert "Gyroscope" in find_session_files(got) and "TotalAcceleration" in find_session_files(got)
    assert "Annotation" not in find_session_files(got)                                              # empty files are ignored
    with pytest.raises(FileNotFoundError):
        resolve_session_dir(tmp_path / "nope.zip")


def test_metadata_keeps_epoch_but_not_the_device_id(tmp_path):
    m = read_session_metadata(make_session(tmp_path / "s"))
    assert m["device"] == "TestPhone" and m["platform"] == "android" and m["epoch_ms"] == EPOCH_MS
    assert "SECRET-ID" not in str(m)


def test_stills_are_placed_on_the_imu_clock(tmp_path):
    d = make_session(tmp_path / "s", stills=("1796384370105.jpg", "notes.txt"))
    m = read_session_metadata(d)
    t_a, _, _ = load_session_acc(d); t_g, _, _ = load_session_gyro(d)
    e0 = imu_epoch0(m, t_a, t_g)
    assert np.isclose(e0, EPOCH_MS * 1e-3 + max(t_a[0], t_g[0]))
    (path, t), = still_times_on_imu_clock(d, e0)                                                     # notes.txt ignored
    assert path.endswith("1796384370105.jpg") and np.isclose(t, 1796384370.105 - e0)
    assert still_times_on_imu_clock(d, None) == []


def test_motion_summary_tells_a_still_recording_from_one_with_a_shake(tmp_path):
    for still in (True, False):
        d = make_session(tmp_path / f"s{still}", still=still)
        tg, g, _ = load_session_gyro(d)
        ms = motion_summary(tg - tg[0], g)
        assert ms["has_shake"] is (not still) and (ms["gyro_max"] < 0.5) is still
