# VISLAM-ArUco: Visual-Inertial SLAM with Fiducial Landmark Anchors

IE415 Control of Autonomous Systems, course project.

A person carries a phone (camera and motion sensors) through a room with printed ArUco markers on the walls. The
system estimates the walk, builds a map of the markers, and uses repeated marker sightings to correct drift, close
loops and relocalise, while still tracking when no marker is visible.

Why it matters: GPS does not work indoors. Paper markers cost very little and can turn a warehouse, hospital corridor,
museum or lab into a positioned space (staff guidance, asset tracking, robot relocalisation after a power cycle,
inspection-route logging).

**Scope of the numbers in this repository: simulation only.** Every quantitative result below comes from the built-in
simulator (`vislam/sim.py`), whose noise levels are our assumptions. The real-data tools (live phone link, importers,
calibration) are implemented and tested; real-room experiments are in progress.

## Contents

1. [What it does](#what-it-does)
2. [Quick start](#quick-start)
3. [Using the dashboard](#using-the-dashboard)
4. [Live phone demo over Wi-Fi](#live-phone-demo-over-wi-fi)
5. [Working with real recordings](#working-with-real-recordings)
6. [Results](#results)
7. [How it works](#how-it-works)
8. [Repository layout](#repository-layout)
9. [Course requirements](#course-requirements)
10. [Roadmap](#roadmap)
11. [The team](#the-team)
12. [Troubleshooting](#troubleshooting)

## What it does

| Feature | Description |
|---|---|
| Estimation | Error-state EKF (position, velocity, attitude, IMU biases) fusing 200 Hz IMU, visual odometry and 6-DoF marker poses, with chi-squared outlier gating. Written from scratch. |
| Mapping | Sparse robust factor-graph SLAM over keyframes and marker poses. Loop closure through re-observed marker IDs. Maps are saved as JSON. |
| Relocalisation | A later run started from an unknown position finds itself from the first marker it recognises in a saved map. |
| Room designer | Draw any room (L/T/U shapes, corridors, two rooms with a doorway), place markers on the walls, draw the walk, and see marker coverage. |
| Live phone link | The phone records camera and IMU on one clock, streams a live preview with detected markers, and uploads the recording to the laptop. |
| Analysis | Replay, error over time, uncertainty bands, NEES consistency, heading observability, camera view, metrics. |
| Experiment lab | Re-simulates a design over many seeds while varying marker count, blackout length, walking speed or false detections. |
| Auto marker placement | Optimiser that places N markers so every point of the walk sees at least two. |

Four methods are compared on the same data:

| Method | Uses | Role |
|---|---|---|
| IMU only | motion sensors | baseline: shows how fast dead-reckoning drifts |
| VIO | IMU and camera motion | baseline: no markers |
| VIO + anchors (EKF) | plus a surveyed marker map | markers as known reference points |
| VIO + landmarks (graph SLAM) | plus an unknown marker map | builds the map while walking |

Relocalisation is used for repeat runs.

## Quick start

Requires Python 3.10 or newer. No hardware is needed to try everything in simulation.

### 1. Get the code

```bash
git clone https://github.com/Yuva444/vislam-aruco-slam.git
cd vislam-aruco-slam
```

### 2. Install (once)

Windows:

```bat
setup.bat
.venv\Scripts\activate
```

macOS / Linux:

```bash
chmod +x setup.sh demo.sh
./setup.sh
source .venv/bin/activate
```

This creates a private `.venv` and installs everything in `requirements.txt`. The first run needs internet.

### 3. Run the dashboard

```bash
streamlit run app/dashboard.py
```

On Windows use `streamlit run app\dashboard.py`. The browser opens `http://localhost:8501`.

### 4. Check that everything works (optional)

```bash
python -m pytest -q
./demo.sh            # Windows: demo.bat. Runs the tests, renders an example replay, opens the dashboard
```

When you open a new terminal, activate the environment first (`.venv\Scripts\activate` or
`source .venv/bin/activate`). Otherwise you get `command not found: streamlit`.

## Using the dashboard

Choose a data source in the sidebar:

| Source | Use it to |
|---|---|
| Design a path (simulate) | Try ideas without hardware: shape a room, place markers, draw the walk, simulate and analyse |
| Phone over Wi-Fi | Record with your phone and process on the laptop (see the next section) |
| Load saved dataset | Analyse any dataset in `data/` (shows camera and IMU status before processing) |

### Step 1: design the room, markers and walk

The room editor has three modes:

| Mode | What you can do |
|---|---|
| Edit room | Drag a corner or a wall. Double-click a wall to cut out a section (alcoves, L/T/U shapes). Double-click a corner to remove it. |
| Edit path | Drag a node, click the line to add a bend, click empty floor to extend the path, double-click a node to delete it. Loop, Reverse, Clear and Undo (Ctrl+Z) are available. |
| Place markers | Click near a wall to add a marker, drag it along the walls, click a marker to set its exact position, height and ID. |

The side panel has room presets (6 x 5 m, 10 x 7 m hall, L/T/U rooms, corridor, two rooms with a doorway), walk
presets, a random walk, marker sets (dense, normal, sparse) and Auto-place N. Turn on Marker coverage to see where
markers can be seen; parts of the walk with no marker in range are drawn red. Walls block the view, as in the
simulation.

Then set walking speed, sensor difficulty (Easy, Normal, Hard), noise seed and an optional marker blackout, and press
"Simulate & analyse".

### Step 2: explore the results

| Tab | Shows |
|---|---|
| Replay | Time-synchronised animation of every method with the camera view cone and detected markers; export to MP4 |
| Error analysis | Position error over time, with marker-free stretches shaded |
| Uncertainty | Error against the filter's 3-sigma band, NEES consistency test, 3-sigma ellipses on the map |
| Heading | Why VIO heading drifts and markers fix it |
| Camera view | Any frame with detected markers: outline, ID, distance, viewing angle, 3D axes |
| Map | Top-down and 3D trajectories, surveyed and estimated markers, save the map for repeat runs |
| Metrics | ATE, worst error, heading error, end drift, drift per metre, runtime, marker-map error |
| Markers & sensors | Detections per marker, IMU and camera rates, time offset, units check |
| Experiment lab | Parameter sweeps over several seeds with error bars, failure rates and CSV export |

"Save this dataset" (above the results) stores the run in `data/` so it can be replayed or shared.

Recordings without ground truth (typical for live phone data) still give trajectories, replay and map. The accuracy
cards (ATE) are shown only when the true path is known.

## Live phone demo over Wi-Fi

The phone is the camera and IMU and also a remote control; the laptop does the processing. Camera and IMU are stamped
on the same phone clock, so no synchronisation shake is needed. The laptop runs a small HTTPS server on port 8600 and
the phone opens a web page, so nothing is installed on the phone.

### A. Put the phone and laptop on one network

Use one of the following.

**Option 1: phone hotspot (recommended on campus Wi-Fi).** Campus and guest Wi-Fi usually block devices from reaching
each other, so the phone cannot reach the laptop. A hotspot avoids that.

1. Turn on the hotspot on the phone.
2. On the laptop, disconnect from every other network: unplug Ethernet, turn off any VPN, disconnect campus Wi-Fi
   (and turn off "Connect automatically" for it).
3. Join the phone hotspot from the laptop.
4. In Command Prompt run `ipconfig`. There should be one adapter with an IPv4 address on the hotspot range. It often
   starts with `192.168.43.` (Android) or `172.20.10.` (iPhone), but some phones use other ranges such as `10.x.x.x`.
   What matters is that it is not your old campus address.
5. Stop the dashboard (`Ctrl+C`) and start it again. The laptop address is read only once at startup, so a stale
   address is the most common reason for a timeout.

**Option 2: the laptop is the hotspot (most reliable).** Some phones cannot reach clients of their own hotspot.

1. On Windows go to Settings, Network & Internet, Mobile hotspot, and turn it on (no internet needed).
2. Join that network from the phone.
3. Restart the dashboard. The laptop address will be `192.168.137.1`.

**Option 3: normal home or office Wi-Fi.** Connect both devices to the same router. This works if the router does not
isolate clients.

### B. Connect the phone

1. Start the dashboard and choose "Phone over Wi-Fi". It shows a QR code and a link such as `https://10.18.92.217:8600`.
2. Open that link in the laptop's own browser first. If the phone page loads there, the server is working.
3. On the phone, scan the QR code (or type the link) in Chrome (Android) or Safari (iPhone, iOS 14.5 or newer). Keep
   `https://` and `:8600`.
4. Accept the one-time security warning (the laptop made its own certificate). iPhone: Show Details, then visit this
   website. Android: Advanced, then Proceed.
5. Tap "Connect camera & sensors" and allow camera and motion access. On iPhone also enable Settings, Safari,
   Motion & Orientation Access.
6. The phone shows "laptop linked" and the dashboard shows the live picture with markers outlined.

On Windows, when Python asks about the firewall, tick "Private networks". Also set the Wi-Fi connection's network
profile to Private (Settings, Network & Internet, Wi-Fi, the network, Network profile type).

### C. Record a run

1. Hold the phone upright (portrait) with the rear camera facing where you walk.
2. Press Start (on the phone or on the laptop) and hold still for 3 seconds. This lets the system estimate gyro bias
   and gravity.
3. Walk the path and keep markers in view where you can. Both screens show the marker IDs being seen.
4. Press Stop. Video and IMU upload automatically; wait for "Sent".
5. On the laptop open "Recordings received", choose the camera model (calibrated or Approximate), set the marker size,
   and press "Build dataset & analyse".

## Working with real recordings

| Step | Command |
|---|---|
| Print markers (print at 100 %, then measure the black square) | `python scripts/generate_markers.py --ids 0-7 --size-mm 180` |
| Extract calibration frames from a checkerboard video | `python scripts/extract_calib_frames.py ...` |
| Calibrate the camera (aim for RMS below 0.5 px) | `python scripts/calibrate_camera.py "calibration/img/*.jpg"` |
| Import a phone recording made with Sensor Logger | `python scripts/import_phone_recording.py --video raw/E1/video.mp4 --session raw/E1/export.zip --calib calibration/camera.json --marker-size 0.18 --out data/room_E1_simple_r1` |
| Build a dataset from a video and an IMU CSV | `python scripts/make_dataset.py --video ... --imu ... --calib calibration/camera.json --marker-size 0.18 --out data/room_run1` |
| Run all methods on one dataset | `python scripts/run_pipeline.py --dataset data/sim_closed_loop --out results/demo` |
| Replay video and HTML | `python scripts/make_replay.py --simulate E2 --out results/replay_E2.mp4 --html results/replay_E2.html` |
| Five experiments in simulation (5 seeds) | `python experiments/run_experiments.py --seeds 5` (writes `results/RESULTS.md`) |
| Five experiments on real recordings | `python experiments/run_real_experiments.py` (writes `results/real/RESULTS_REAL.md`) |

Calibrate the phone camera once for real accuracy. Until then choose "Approximate" in the dashboard.

More detail: `docs/PHONE_CAPTURE.md`, `docs/DATA_COLLECTION.md`, and `data/README.md` (dataset format and folder naming).

## Results

Five experiments, 5 seeds each, mean and standard deviation of the average position error (ATE RMSE). Lower is better.
Full tables are in `results/RESULTS.md`.

| Experiment | IMU only | VIO | VIO + anchors (EKF) | VIO + landmarks (graph SLAM) |
|---|---|---|---|---|
| E1 simple L path | 1.88 +/- 0.87 m | 12.3 +/- 6.8 cm | 4.1 +/- 1.4 cm | 9.5 +/- 3.2 cm |
| E2 12 s marker loss | 25.0 +/- 12.5 m | 13.5 +/- 1.9 cm | 6.0 +/- 1.9 cm | 11.9 +/- 1.5 cm |
| E3 closed loop | 25.0 +/- 12.5 m | 11.8 +/- 1.6 cm | 3.8 +/- 0.8 cm | 7.2 +/- 2.1 cm |
| E5 difficult (fast, noisy, sparse, false detections) | 12.4 +/- 7.4 m | 14.8 +/- 2.5 cm | 9.4 +/- 2.4 cm | 14.1 +/- 2.0 cm |

E4 (repeat run): relocalising in the map saved in E3 gives 9.3 cm, found 3 s after the first marker becomes visible,
versus 1.57 m for VIO started from a wrongly assumed pose.

Extended analysis:

| Study | Finding |
|---|---|
| Heading (E3) | RMS heading error: VIO 2.4 deg, anchors 0.26 deg, graph SLAM 1.4 deg. Markers make heading observable. |
| Consistency (NEES, ideal 3) | Anchored EKF 3.0 +/- 2.0: right on average, with a large run-to-run spread. |
| Number of markers | Anchored error 9.2 cm (2 markers) to 5.5 cm (8 markers); saturates beyond about 6 to 8 in a 30 m2 room. |
| Marker blackout | Anchored error 4.5 cm (none) to 12.0 cm (12 s), equal to VIO: after about 12 s without markers the anchors no longer help. |
| False detections (10 % per frame) | 5.0 cm with chi-squared gating against 9.6 cm without. |
| Two rooms with a doorway | Anchors 8.3 cm, relocalisation 9.0 cm, VIO 38 cm, graph SLAM 36 cm (no loop to close). |
| Auto-placement vs even spacing (4 markers) | Same coverage, but 8.5 cm against 6.2 cm: visibility count alone is not the right objective. |

Findings, including where it fails:

1. Surveyed markers (anchors) bound the error. Unknown markers (landmarks) inherit the drift of the walk that mapped
   them, so graph SLAM beats VIO clearly only when a loop closes.
2. During a blackout the error grows at the VIO drift rate (about 1 % of distance) and snaps back at the next marker.
   IMU-only diverges within seconds.
3. Chi-squared gating halves the error under false detections, but it also rejects correct markers when the pose is
   badly wrong, so relocalisation must reset the pose rather than filter it.
4. Graph-SLAM orientation can be worse than VIO at oblique viewing angles (PnP rotation noise, IPPE ambiguity).
5. Sparse, noisy, fast conditions (E5: markers in only 16 % of frames) remove most of the benefit of landmarks.

## How it works

```mermaid
flowchart LR
  subgraph Phone["Phone (Wi-Fi) or simulator"]
    CAM[Camera frames + timestamps]
    IMU[IMU: accel, gyro]
  end
  CAM --> ARU["ArUco detection + PnP<br/>T_CM"]
  CAM --> VO["Visual odometry<br/>velocity / direction"]
  IMU --> EKF["Error-state EKF<br/>p v R b_a b_g"]
  VO --> EKF
  ARU -->|"anchor update<br/>(known map)"| EKF
  EKF -->|VIO keyframes| G["Factor graph<br/>poses + marker landmarks"]
  ARU -->|marker factors / loop closure| G
  G --> MAP[(Marker map JSON)]
  MAP -->|relocalise / anchor| EKF
  EKF --> UI["Dashboard: map, trajectory, diagnostics"]
  G --> UI
```

- Frames: world W (z up), body B (x forward, y left, z up), camera C (OpenCV convention), marker M (z out of the face).
  A detection gives `T_CM`. With a known marker, `T_WB = T_WM * T_CM^-1 * T_BC^-1`. A new marker is mapped as
  `T_WM = T_WB * T_BC * T_CM`.
- EKF: 15-dimensional error state, IMU propagation, sequential Joseph-form updates from marker poses (noise grows
  with distance), VO velocity or direction, and a chi-squared(6) = 22.46 gate.
- Graph SLAM: keyframes every 0.5 s and 6-DoF marker poses. VIO odometry factors (with inflated covariance because VO
  errors are correlated) and marker factors with a Huber loss, solved by sparse trust-region least squares.
- Observability: VIO cannot observe absolute position or heading; one known marker observes the full pose.

More detail: `docs/SYSTEM_DESIGN.md`.

### Implemented and reused

| Component | File | Status |
|---|---|---|
| SE(3)/SO(3) maths | `vislam/geometry.py` | written by us |
| Camera calibration, camera-IMU time offset | `vislam/calibration.py` | OpenCV `calibrateCamera` (reused); offset estimator by us |
| ArUco detection and pose | `vislam/aruco.py` | OpenCV detector and IPPE PnP (reused); reprojection gating by us |
| Monocular VO | `vislam/vo.py` | KLT and essential matrix (OpenCV) |
| Error-state EKF | `vislam/ekf.py` | from scratch |
| Landmark graph SLAM | `vislam/graph.py` | from scratch, on SciPy least squares |
| Pipeline, relocalisation | `vislam/pipeline.py` | written by us |
| Metrics, NEES, heading analysis | `vislam/metrics.py`, `vislam/analysis.py` | written by us |
| Simulator, rooms, occlusion | `vislam/sim.py`, `vislam/paths.py` | written by us |
| Marker placement, experiment lab | `vislam/placement.py`, `vislam/lab.py` | written by us |
| Phone importers | `vislam/phone_import.py`, `scripts/import_phone_recording.py` | written by us |
| Phone to laptop Wi-Fi link | `app/phone_hub.py`, `app/phone/index.html` | written by us |
| Dashboard and room editor | `app/` | Streamlit and Plotly (reused); all pages, editor and panels by us |

No SLAM library is used as a black box; the markers are inside the estimator (EKF updates and graph factors).

## Repository layout

```
vislam/        core library: geometry, ekf, graph, pipeline, aruco, calibration, vo, metrics, analysis,
               sim, paths, placement, lab, camera_view, phone_import, replay, report, viz
app/           dashboard.py (entry point), panels.py, ui_kit.py, room_editor/ (interactive editor),
               phone_hub.py and phone/ (live Wi-Fi link)
scripts/       generate_markers, calibrate_camera, extract_calib_frames, import_phone_recording,
               make_dataset, run_pipeline, simulate_dataset, generate_sim_suite, make_replay, record_webcam
experiments/   run_experiments.py (E1-E5 simulated), run_real_experiments.py (E1-E5 on real recordings)
data/          datasets (simulated sim_*; real recordings go in room_E*_r*)
results/       tables (RESULTS.md, metrics.json), figures, saved marker maps
docs/          SYSTEM_DESIGN, DATA_COLLECTION, PHONE_CAPTURE, MID_EVAL_STATUS
markers/       printable ArUco markers (DICT_4X4_50, IDs 0-7)
calibration/   camera.json goes here after calibration
raw/           raw recordings (phone uploads land here)
tests/         unit and integration tests
```

## Course requirements

| Handout requirement | Where |
|---|---|
| Camera and IMU acquisition, timestamps, synchronisation | Live phone link (common clock); importers with shake sync and variable-frame-rate timestamps |
| Camera calibration | `scripts/calibrate_camera.py` |
| Marker detection, ID, pose | `vislam/aruco.py`; Camera view tab |
| Continuous trajectory (also without markers) | EKF with IMU and VO |
| Construct or load a marker map | Graph SLAM map, save it in the Map tab, load it for anchors or relocalisation |
| Trajectory relative to the map | Replay and Map tabs |
| Repeated observations: correction, loop closure, relocalisation | EKF anchor updates, graph loop closure, repeat run |
| Baseline comparison | IMU only and VIO against marker-based methods |
| Quantitative evaluation | E1-E5, metrics, experiment lab |
| User-facing build | Dashboard: start/stop, status, save/load, process, view markers, map, diagnostics |
| Extensions | Factor-graph optimisation, EKF fusion, sparse vs dense markers, optimal placement, uncertainty visualisation, robustness to false detections, automatic map saving and relocalisation, multi-room |

## Roadmap

- Real-room versions of E1-E5 with the live phone link and a calibrated camera.
- Tape-measured ground truth for real runs, so accuracy numbers appear for live data.
- Native Android recorder (Kotlin, Camera2): 1080p at 30 fps video and 200 Hz IMU stamped on one hardware clock,
  writing Sensor Logger style CSVs. The importer needs two small additions (a frame-time file, and skipping the shake
  sync when the clock is shared).
- iOS recorder with the same output format.

## The team

This project was built by two people, Yuva and MJ Gajera. Both worked on the problem formulation, the system design and
the testing. After that, each led a different part of the system: Yuva led the estimation core and the experiments, and
MJ led real-world capture and the user interface.

### Yuva (GitHub: Yuva444)

- Estimation core: error-state EKF, landmark graph SLAM, pipeline and relocalisation, visual odometry, geometry
  (`ekf.py`, `graph.py`, `pipeline.py`, `vo.py`, `geometry.py`).
- Vision and calibration: ArUco detection and pose, camera calibration, camera-IMU time offset (`aruco.py`,
  `calibration.py`, `scripts/calibrate_camera.py`).
- Simulation and evaluation: simulator, sensor noise models, occlusion, metrics (`sim.py`, `metrics.py`).
- All demo experiments: design and execution of E1-E5, the simulated suite with repeats, the batch scripts, results
  tables and figures, the replay video, and the written findings (`experiments/`, `scripts/generate_sim_suite.py`,
  `results/`, `data/sim_*`).
- Real-data support: dataset format and folder naming, the real-experiment batch script
  (`experiments/run_real_experiments.py`), handling of runs without ground-truth heading.
- First version of the dashboard and replay; pipeline, geometry, ArUco, replay and real-support tests; the
  continuous-integration workflow and setup scripts.
- Documentation: system design, data-collection protocol, mid-evaluation status, results write-up.

### MJ Gajera (GitHub: MjGajera777)

- Live phone link: HTTPS phone-to-laptop link, QR code, live marker preview, remote start/stop, automatic upload
  (`app/phone_hub.py`, `app/phone/index.html`).
- Dashboard: redesigned interface, interactive room, path and marker editor, marker coverage view, camera view, panels
  and UI kit (`app/`, `vislam/camera_view.py`).
- Room and path generation: L/T/U rooms, corridors, two rooms with a doorway, custom markers (`paths.py`, extensions
  to `sim.py`).
- Phone recordings: importers and Sensor Logger session support, calibration frame extraction from checkerboard
  videos, printable markers (`phone_import.py`, `scripts/import_phone_recording.py`,
  `scripts/extract_calib_frames.py`).
- Analysis and tools: heading and uncertainty analysis, interactive experiment lab, automatic marker placement
  (`analysis.py`, `lab.py`, `placement.py`).
- Tests for the phone link, phone import, custom markers and extensions.
- Documentation: phone capture guide, this README, setup and Wi-Fi troubleshooting.

### In short

- Shared: understanding the handout, the architecture (simulate first, then go real), reviewing each other's changes,
  and testing.
- Yuva owns the evidence. Every number in the Results section comes from the experiments Yuva designed and ran.
- MJ owns how people use it: everything that involves a real phone, a real recording or a user on the dashboard.

The full per-commit record is in the repository history (`git log`).

## Troubleshooting

Setup and running:

| Problem | Fix |
|---|---|
| `command not found: streamlit` | Activate the environment first: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`), or run `.venv/bin/streamlit run app/dashboard.py` |
| `permission denied: ./setup.sh` (macOS) | `chmod +x setup.sh demo.sh`. If the folder came from a download or chat app, also run `xattr -dr com.apple.quarantine .` |
| "Port 8501 is not available" | Another dashboard is running. Stop it with `Ctrl+C` in its terminal |
| The dashboard does not show code changes | Stop it with `Ctrl+C` and start it again |
| Results page shows `TypeError: '<' not supported between instances of 'NoneType'` | The recording has no ground truth. Use a version of `app/dashboard.py` that builds accuracy cards only when ATE values exist |

Live phone link:

| Problem | Fix |
|---|---|
| Phone says the site "took too long to respond" | Phone and laptop are not on the same network. Follow "Put the phone and laptop on one network": disconnect from all other networks, check `ipconfig`, then restart the dashboard |
| The QR address still shows an old IP (for example a campus `10.200...`) | The address is read once at startup. Join the hotspot, then stop the dashboard and start it again |
| Phone cannot open the QR address | Check that both devices are on the same network. Allow Python through the firewall (Windows: tick Private networks; macOS: System Settings, Network, Firewall). Set the Windows Wi-Fi profile to Private |
| Works on the laptop (`https://localhost:8600`) but not on the phone | The phone cannot reach its own hotspot clients, or the network isolates devices. Use the laptop as the hotspot (`192.168.137.1`) |
| Phone says "Could not start the sensors" | Open the page with `https://`. On iPhone enable Settings, Safari, Motion & Orientation Access |
| Certificate error from the laptop | Re-run `setup.bat` or `setup.sh` so the `cryptography` package is installed |
| Browser warns the connection is not secure | Expected: the laptop makes its own certificate. Accept it once (Advanced, Proceed / Show Details, visit this website) |

Results on real data:

| Problem | Fix |
|---|---|
| Estimate diverges on real data | Check the phone was upright in portrait and held still for 3 s at the start. Check that the accelerometer magnitude is about 9.81 m/s2 in the Markers & sensors tab. Calibrate the camera |
| No accuracy numbers on a live recording | Normal without ground truth. Add measured positions to get ATE |
| Very few markers detected | Check that the marker size in the dashboard matches the printed black square, print at 100 % scale, and improve the lighting |
