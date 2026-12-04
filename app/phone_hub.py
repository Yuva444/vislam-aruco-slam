"""Phone <-> laptop over Wi-Fi (handout §4.3, phone-laptop hybrid).

The laptop runs a small HTTPS server.  The phone opens https://<laptop-ip>:8600 in its browser; the page (app/phone/
index.html) records the rear camera with MediaRecorder and the IMU with the DeviceMotion API, streams a low-rate
preview and live IMU to the laptop, can be started/stopped from either side, and uploads the full-quality video + IMU
when the recording stops.  Camera and IMU are timestamped on the SAME phone clock, so they need no shake-sync.

HTTPS is required because phone browsers only give camera and motion sensors to secure pages; a self-signed
certificate is created on first use (the phone shows a one-time warning that has to be accepted)."""
import collections
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PAGE = os.path.join(HERE, "phone", "index.html")
CERT_DIR = os.path.join(ROOT, ".certs")
SAFE = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def lan_ip():
    """The laptop's address on the local network (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _make_cert_python(ip, cert, key):
    """Self-signed certificate with the `cryptography` package (works on Windows, macOS and Linux)."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "VISLAM-ArUco phone link")])
    now = datetime.datetime.now(datetime.timezone.utc)
    san = x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip)), x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                                       x509.DNSName("localhost")])
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
         .not_valid_after(now + datetime.timedelta(days=825)).add_extension(san, critical=False)
         .sign(k, hashes.SHA256()))
    with open(key, "wb") as fh:
        fh.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()))
    with open(cert, "wb") as fh:
        fh.write(c.public_bytes(serialization.Encoding.PEM))


def ensure_cert(ip):
    """Self-signed certificate for this IP (re-made when the laptop's IP changes).

    Made in Python with `cryptography`; falls back to the `openssl` command (macOS / Linux) if the package is missing."""
    os.makedirs(CERT_DIR, exist_ok=True)
    cert, key = os.path.join(CERT_DIR, f"cert_{ip}.pem"), os.path.join(CERT_DIR, f"key_{ip}.pem")
    if os.path.exists(cert) and os.path.exists(key):
        return cert, key
    try:
        _make_cert_python(ip, cert, key)
    except ImportError:
        if shutil.which("openssl") is None:
            raise RuntimeError("cannot create the HTTPS certificate: install the 'cryptography' package "
                               "(run setup.bat / setup.sh again, or: python -m pip install cryptography)") from None
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                        "-days", "825", "-subj", "/CN=VISLAM-ArUco phone link",
                        "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost"],
                       check=True, capture_output=True)
    return cert, key


def clean_name(name):
    name = "".join(c if c in SAFE else "_" for c in (name or "").strip())[:60]
    return name or time.strftime("phone_%Y%m%d_%H%M%S")


def approx_K(w, h, fov_long_deg=65.0):
    """Phone main camera guess: ~65° across the long side of the image."""
    f = (max(w, h) / 2) / np.tan(np.radians(fov_long_deg / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def write_recording(folder, imu_doc):
    """imu.json uploaded by the phone -> accelerometer.csv, gyroscope.csv (time relative to the video start) and
    phone_meta.json with the camera->IMU clock offset that scripts/import_phone_recording.py expects."""
    S = np.asarray(imu_doc["samples"], float).reshape(-1, 7)
    S = S[np.isfinite(S).all(1)]
    t_v0 = float(imu_doc["t_video0"])
    r = S[:, 0] - t_v0                                            # seconds relative to the video's first frame
    order = np.argsort(r, kind="stable")
    r, S = r[order], S[order]
    keep = np.r_[True, np.diff(r) > 0]
    r, S = r[keep], S[keep]
    hdr = "time,x,y,z"
    np.savetxt(os.path.join(folder, "accelerometer.csv"), np.column_stack([r, S[:, 1:4]]), delimiter=",", header=hdr, comments="", fmt="%.6f")
    # DeviceMotion rotationRate: alpha = about z, beta = about x, gamma = about y, in deg/s
    np.savetxt(os.path.join(folder, "gyroscope.csv"), np.column_stack([r, S[:, 5], S[:, 6], S[:, 4]]), delimiter=",", header=hdr, comments="", fmt="%.6f")
    rate = float(1.0 / np.median(np.diff(r))) if len(r) > 2 else 0.0
    meta = {k: imu_doc.get(k) for k in ("user_agent", "mime", "width", "height", "t_video0", "duration_s", "facing")}
    meta.update(n_imu=int(len(r)), imu_rate_hz=rate, imu_span_s=float(r[-1] - r[0]) if len(r) else 0.0,
                time_offset_s=float(-r[0]) if len(r) else 0.0, received_unix=time.time())
    with open(os.path.join(folder, "phone_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def write_approx_calib(rec):
    """Approximate camera model for an uncalibrated phone, sized to the decoded video frames."""
    cap = cv2.VideoCapture(rec["video"])
    ok, img = cap.read()
    cap.release()
    h, w = img.shape[:2] if ok else (rec.get("height") or 1280, rec.get("width") or 720)
    path = os.path.join(rec["folder"], "approx_camera.json")
    with open(path, "w") as fh:
        json.dump({"K": approx_K(w, h).tolist(), "dist": [0, 0, 0, 0, 0], "image_size": [w, h], "approximate": True}, fh, indent=1)
    return path


def import_args(rec, calib, marker_size, out, python="python", gt=None):
    """Command that turns a received recording into a dataset with scripts/import_phone_recording.py."""
    args = [python, os.path.join(ROOT, "scripts", "import_phone_recording.py"), "--video", rec["video"],
            "--acc", os.path.join(rec["folder"], "accelerometer.csv"), "--gyro", os.path.join(rec["folder"], "gyroscope.csv"),
            "--calib", calib, "--marker-size", str(marker_size), "--out", out,
            "--mount", "portrait", "--gyro-unit", "deg", "--time-offset", f"{rec['time_offset_s']:.6f}"]
    return args + (["--gt", gt] if gt else [])


class PhoneHub:
    """Shared state between the HTTPS server thread(s) and the dashboard."""

    def __init__(self, port=8600, raw_dir=None, marker_size=0.18, dictionary="DICT_4X4_50", dashboard_port=8501):
        self.port, self.ip = port, lan_ip()
        self.raw_dir = raw_dir or os.path.join(ROOT, "raw")
        self.marker_size, self.dictionary, self.dashboard_port = marker_size, dictionary, dashboard_port
        self.lock = threading.Lock()
        self.last_seen, self.ua, self.phone_state = 0.0, "", {}
        self.preview_jpg, self.preview_t, self.preview_ids, self.frame_times = None, 0.0, [], collections.deque(maxlen=30)
        self.imu = collections.deque(maxlen=4000)                # live samples (t, ax, ay, az, gx, gy, gz)
        self.cmd_id, self.cmd, self.cmd_name = 0, None, ""
        self.events = collections.deque(maxlen=40)
        self.uploads = {}                                        # name -> progress dict
        self.error, self.server, self.thread = None, None, None
        self._det, self._det_size = None, None

    # ------------------------------------------------------------------ server
    @property
    def url(self):
        return f"https://{self.ip}:{self.port}/"

    def start(self):
        try:
            cert, key = ensure_cert(self.ip)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            self.server = ThreadingHTTPServer(("0.0.0.0", self.port), _handler(self))
            self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
            self.server.daemon_threads = True
            self.port = self.server.server_address[1]             # port=0 -> the OS picked a free one (tests)
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            self.log(f"listening on {self.url}")
        except Exception as e:                                   # noqa: BLE001 - shown in the dashboard
            self.error = f"{type(e).__name__}: {e}"
        return self

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    def log(self, msg):
        self.events.appendleft((time.strftime("%H:%M:%S"), msg))

    # ------------------------------------------------------------------ dashboard side
    @property
    def connected(self):
        return time.time() - self.last_seen < 3.0

    def send(self, cmd, name=""):
        with self.lock:
            self.cmd_id += 1
            self.cmd, self.cmd_name = cmd, clean_name(name) if cmd == "start" else self.cmd_name
        self.log(f"laptop → phone: {cmd}" + (f" '{self.cmd_name}'" if cmd == "start" else ""))

    def preview_fps(self):
        ft = list(self.frame_times)
        return (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 2 and ft[-1] > ft[0] else 0.0

    def imu_window(self, seconds=6.0):
        with self.lock:
            a = np.array(self.imu, float).reshape(-1, 7)
        if len(a) == 0:
            return a, 0.0
        a = a[a[:, 0] >= a[-1, 0] - seconds]
        rate = (len(a) - 1) / (a[-1, 0] - a[0, 0]) if len(a) > 2 and a[-1, 0] > a[0, 0] else 0.0
        return a, rate

    def recordings(self):
        out = []
        if os.path.isdir(self.raw_dir):
            for n in sorted(os.listdir(self.raw_dir), reverse=True):
                p = os.path.join(self.raw_dir, n, "phone_meta.json")
                if os.path.exists(p):
                    m = json.load(open(p))
                    vids = [f for f in os.listdir(os.path.dirname(p)) if f.startswith("video.")]
                    out.append(dict(name=n, folder=os.path.dirname(p), video=os.path.join(os.path.dirname(p), vids[0]) if vids else None, **m))
        return out

    # ------------------------------------------------------------------ phone side
    def on_frame(self, jpg):
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return []
        h, w = img.shape[:2]
        if self._det is None or self._det_size != (w, h):
            from vislam.aruco import ArucoDetector
            self._det, self._det_size = ArucoDetector(approx_K(w, h), None, self.marker_size, self.dictionary), (w, h)
        dets = self._det.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        self._det.draw(img, dets)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            self.preview_jpg = enc.tobytes() if ok else jpg
            self.preview_t = time.time()
            self.preview_ids = sorted({d["id"] for d in dets})
            self.frame_times.append(time.time())
        return self.preview_ids


def _handler(hub):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):                          # keep the terminal quiet
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self, limit=64 * 1024 * 1024):
            n = int(self.headers.get("Content-Length", 0))
            if n > limit:
                raise ValueError("body too large")
            return self.rfile.read(n)

        def _seen(self):
            hub.last_seen = time.time()
            hub.ua = self.headers.get("User-Agent", hub.ua)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                with open(PAGE, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            if u.path == "/poll":
                self._seen()
                with hub.lock:
                    return self._send(200, {"cmd_id": hub.cmd_id, "cmd": hub.cmd, "name": hub.cmd_name,
                                            "markers": hub.preview_ids if time.time() - hub.preview_t < 2 else [],
                                            "dashboard": f"http://{hub.ip}:{hub.dashboard_port}/"})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/frame":
                    self._seen()
                    return self._send(200, {"markers": hub.on_frame(self._body(8 * 1024 * 1024))})
                if u.path == "/imu":
                    self._seen()
                    rows = json.loads(self._body())
                    with hub.lock:
                        hub.imu.extend(rows)
                    return self._send(200, {"ok": True})
                if u.path == "/state":
                    self._seen()
                    st = json.loads(self._body())
                    if st.get("recording") != hub.phone_state.get("recording"):
                        hub.log("phone: recording started" if st.get("recording") else "phone: recording stopped")
                    hub.phone_state = st
                    return self._send(200, {"ok": True})
                if u.path == "/upload":
                    self._seen()
                    name, kind = clean_name(q.get("name")), q.get("kind", "")
                    folder = os.path.join(hub.raw_dir, name)
                    os.makedirs(folder, exist_ok=True)
                    if kind == "video":
                        ext = {"mp4": ".mp4", "webm": ".webm", "quicktime": ".mov"}.get(q.get("ext", "webm"), ".webm")
                        n = int(self.headers.get("Content-Length", 0))
                        hub.uploads[name] = {"total": n, "done": 0}
                        with open(os.path.join(folder, "video" + ext), "wb") as fh:
                            left = n
                            while left > 0:
                                chunk = self.rfile.read(min(1 << 20, left))
                                if not chunk:
                                    break
                                fh.write(chunk)
                                left -= len(chunk)
                                hub.uploads[name]["done"] = n - left
                        hub.log(f"received video for '{name}' ({n / 1e6:.1f} MB)")
                        return self._send(200, {"ok": True, "bytes": n})
                    if kind == "imu":
                        meta = write_recording(folder, json.loads(self._body()))
                        hub.log(f"received IMU for '{name}' ({meta['n_imu']} samples @ {meta['imu_rate_hz']:.0f} Hz)")
                        return self._send(200, {"ok": True, **{k: meta[k] for k in ("n_imu", "imu_rate_hz")}})
                return self._send(404, {"error": "not found"})
            except Exception as e:                           # noqa: BLE001 - report to the phone page
                hub.log(f"error on {u.path}: {e}")
                return self._send(400, {"error": str(e)})
    return H
