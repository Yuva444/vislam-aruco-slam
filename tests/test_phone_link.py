"""Phone over Wi-Fi: a fake phone talks to the real HTTPS hub (live frames, IMU, remote start/stop, upload), and the
received recording is turned into a dataset by scripts/import_phone_recording.py."""
import json
import os
import shutil
import ssl
import subprocess
import sys
import urllib.request

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from phone_hub import PhoneHub, import_args, write_approx_calib, write_recording   # noqa: E402
from vislam.dataset import Dataset                                                   # noqa: E402

try:
    import cryptography  # noqa: F401
    HAVE_CERT_TOOL = True
except ImportError:
    HAVE_CERT_TOOL = shutil.which("openssl") is not None
pytestmark = pytest.mark.skipif(not HAVE_CERT_TOOL, reason="needs the cryptography package (or openssl) for the certificate")
CTX = ssl._create_unverified_context()          # the phone accepts the self-signed certificate once; so does the test


def _req(url, data=None, ctype="application/json"):
    body = data if isinstance(data, (bytes, type(None))) else json.dumps(data).encode()
    r = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(r, context=CTX, timeout=30) as resp:
        raw = resp.read()
    return json.loads(raw) if resp.headers.get("Content-Type", "").startswith("application/json") else raw


def _scene(marker, k, w=480, h=640):
    """A portrait camera frame with one ArUco marker drifting across a textured wall."""
    rng = np.random.default_rng(0)
    img = (rng.integers(150, 230, (h, w, 3))).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    m = cv2.cvtColor(cv2.resize(marker, (150, 150), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    pad = cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x, y = 60 + k, 200 + k // 2
    img[y:y + pad.shape[0], x:x + pad.shape[1]] = pad
    return img


def test_fake_phone_end_to_end(tmp_path):
    hub = PhoneHub(port=0, raw_dir=str(tmp_path / "raw")).start()
    assert hub.error is None, hub.error
    base = f"https://127.0.0.1:{hub.port}"
    try:
        assert b"VISLAM-ArUco" in _req(base + "/")
        p = _req(base + "/poll")
        assert hub.connected and "cmd_id" in p
        marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 3, 120)
        ok, jpg = cv2.imencode(".jpg", _scene(marker, 0))
        assert _req(base + "/frame", jpg.tobytes(), "image/jpeg")["markers"] == [3]     # laptop detects the marker live
        hub.send("start", "my run!")
        p2 = _req(base + "/poll")
        assert p2["cmd"] == "start" and p2["name"] == "my_run_" and p2["cmd_id"] == p["cmd_id"] + 1

        # the phone records: 4 s of video, IMU from 0.5 s before the first frame, all on the phone clock
        vid = tmp_path / "v.mp4"
        vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 640))
        for k in range(120):
            vw.write(_scene(marker, k))
        vw.release()
        t_v0 = 100.0
        t = np.arange(t_v0 - 0.5, t_v0 + 5.0, 0.01)
        rng = np.random.default_rng(1)
        acc = np.column_stack([np.zeros_like(t), np.full_like(t, 9.81), np.zeros_like(t)]) + rng.normal(0, 0.02, (len(t), 3))
        gamma = np.where(t > t_v0 + 2.5, 15 * np.sin(2 * np.pi * (t - t_v0)), 0.0)            # turn after 2.5 s still
        rows = np.column_stack([t, acc, np.zeros_like(t), np.zeros_like(t), gamma]).tolist()  # t, ax ay az, alpha beta gamma
        assert _req(base + "/imu", rows[:50])["ok"]
        assert hub.imu_window()[1] > 50
        _req(base + "/state", {"recording": True, "sensors": True})
        assert any("recording started" in m for _, m in hub.events)
        name = "phone_test"
        assert _req(base + f"/upload?kind=video&ext=mp4&name={name}", vid.read_bytes(), "video/mp4")["ok"]
        r = _req(base + f"/upload?kind=imu&name={name}", {"t_video0": t_v0, "samples": rows, "mime": "video/mp4",
                                                             "width": 480, "height": 640, "duration_s": 4.0})
        assert r["n_imu"] == len(t) and abs(r["imu_rate_hz"] - 100) < 1
    finally:
        hub.stop()

    rec = next(x for x in hub.recordings() if x["name"] == name)
    assert abs(rec["time_offset_s"] - 0.5) < 1e-6 and rec["video"].endswith("video.mp4")
    out = tmp_path / "ds"
    cmd = import_args(rec, write_approx_calib(rec), 0.18, str(out), sys.executable)
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert p.returncode == 0, p.stdout + p.stderr
    ds = Dataset.load(str(out))
    assert len(ds.obs_id) > 50 and set(ds.obs_id.tolist()) == {3}
    assert abs(np.linalg.norm(ds.imu_acc[:50].mean(0)) - 9.81) < 0.2         # gravity found, phone axes -> body axes
    assert ds.meta["video"] == rec["video"]


def test_write_recording_orders_axes(tmp_path):
    rows = [[10.0 + 0.01 * k, 0.1, 9.8, 0.2, 30.0, 10.0, 20.0] for k in range(300)]   # alpha=z, beta=x, gamma=y
    meta = write_recording(str(tmp_path), {"t_video0": 10.5, "samples": rows})
    g = np.loadtxt(tmp_path / "gyroscope.csv", delimiter=",", skiprows=1)
    assert np.allclose(g[0, 1:], [10.0, 20.0, 30.0])                              # written as x, y, z
    assert np.isclose(meta["time_offset_s"], 0.5) and np.isclose(g[0, 0], -0.5)


def test_certificate_is_made_without_openssl(tmp_path, monkeypatch):
    """Windows has no openssl command: the certificate must come from the cryptography package."""
    pytest.importorskip("cryptography")
    import phone_hub
    monkeypatch.setattr(phone_hub, "CERT_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", "")                                   # no openssl (or anything else) on the PATH
    cert, key = phone_hub.ensure_cert("192.168.1.23")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)                                   # a valid pair the server can use
    from cryptography import x509
    c = x509.load_pem_x509_certificate(open(cert, "rb").read())
    ips = [str(i) for i in c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)]
    assert "192.168.1.23" in ips
