# Capturing with a phone and third-party apps (no dedicated sensors)

A phone already has the camera and the IMU the project needs. Use any logger app that exports CSV with a time column
and x/y/z columns for the **accelerometer including gravity** (not "linear acceleration"; in Sensor Logger that is
`TotalAcceleration.csv`, not `Accelerometer.csv`) and the **gyroscope**
(Sensor Logger, phyphox, ...). Check the app's export format once: the importer finds `x`, `y`, `z` and the time column
by name and detects the time unit, but it cannot guess a sensor that is not exported.

## Sensor Logger export (Android and iOS)
Sensor Logger shares one zip per recording. Pass it straight to the importer with `--session` (folder or `.zip`); the files
are picked for you:

| File in the zip | Used? | Why |
|---|---|---|
| `TotalAcceleration.csv` | **yes** (accelerometer) | m/s², **includes gravity** = the specific force the EKF needs |
| `Accelerometer.csv` | only if it contains gravity, or together with `Gravity.csv` | on Android this one is *linear* acceleration (gravity removed, \|a\| ~ 0): using it alone makes the importer stop with an error |
| `Gyroscope.csv` | **yes** | rad/s, found by column name (`time,seconds_elapsed,z,y,x`) |
| `Metadata.csv` | yes | device, app version, recording epoch (device id is not copied) |
| `Camera/<unix ms>.jpg` | **no, not a video** | Sensor Logger's camera sensor saves a still photo every `sampleRateMs` (10 s by default). Record the experiment **video with a normal camera app** and pass it as `--video`; the stills only help for camera calibration |

The IMU clock starts at the first sample; the importer prints where each still lies on that clock. The video is
synchronised to the IMU from the opening **shake**, so the shake step below is not optional: a recording in which the phone
hardly moves (peak gyro < 0.5 rad/s) is rejected with a message instead of producing a meaningless result.

```bash
python scripts/import_phone_recording.py --video raw/E1/video.mp4 --session raw/E1/Test-1-2026-12-04_11-39-19.zip \
    --calib calibration/camera.json --marker-size 0.18 --out data/room_E1_simple_r1 --trim-start 9
```
Without Sensor Logger use `--acc` (accelerometer **with** gravity) and `--gyro` as below.

## One-time setup
1. **Camera settings** (same for calibration and every experiment): fixed zoom 1x, video stabilisation OFF, focus locked
   if possible, same resolution (1080p is plenty), same orientation.
2. **Calibration video**: film a checkerboard (printed, or shown on a screen: measure one square in mm) for ~30 s, tilting
   it and varying the distance. Then
   `python scripts/extract_calib_frames.py raw/calib.mp4 --out calibration/img --board 9 6`
   `python scripts/calibrate_camera.py "calibration/img/*.jpg" --board 9 6 --square-mm 25` (target RMS < 0.5 px).
   `--board` is the number of **inner corners** (cols rows), not squares, and must match the board you film; at least 8
   (better 15-25) views at different tilts and distances are needed.

## Every recording
1. Start the IMU logger, then start the video (if the logger stops in the background, use the settings that keep it running,
   or use a second phone/laptop for video; the IMU file must cover the whole video).
2. **Hold still 3 s** (gravity alignment and gyro bias), **shake 3 s** pointing at a textured scene (clock
   synchronisation), **hold still 2 s**, then do the experiment (markers in view at the start for relocalisation).
3. Hold the phone the same way throughout (`--mount portrait` = upright, rear camera forward).

## Import and check
```bash
python scripts/import_phone_recording.py --video raw/E1/video.mp4 --acc raw/E1/Accelerometer.csv \
    --gyro raw/E1/Gyroscope.csv --calib calibration/camera.json --marker-size 0.18 \
    --out data/room_E1_simple_r1 --trim-start 9 --gt raw/E1/gt.csv --map-gt data/room_map/map_gt.json
python scripts/run_pipeline.py --dataset data/room_E1_simple_r1 --out results/room_E1 --map data/room_map/map_gt.json --reloc
```
Read the printed lines before trusting any result:
* `sync: ... score` should be >= 0.5 and the margin >= 0.15, otherwise pass `--time-offset` by hand.
* `axes check: OK` means the gyro agrees with the rotation the camera saw through the markers. If it reports a mismatch it
  prints `corrected_axes_map`: re-import with `--axes-map=<that string>`.
* `--trim-start` removes the opening shake so it is not integrated as motion (the importer prints a suggestion).
* `--gt` times are **video seconds**; tape-measured waypoints are fine.

## Known limits
The IMU sits a few centimetres from the camera and `T_BC` has zero translation. Phone IMU noise is larger than the
simulator's: tune `EKFConfig` (`acc_n`, `gyr_n`, ...) from a still recording (Allan variance). Rolling shutter and motion
blur are not modelled.
