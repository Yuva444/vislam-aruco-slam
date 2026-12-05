# Real-data experiment results (mean ± std over repeated runs; std = 0 for a single run)

## E3_closed_loop

Detection: {'frames_with_marker_pct': 28.17531305903399, 'longest_marker_free_gap_s': 13.80666663, 'n_detections': 316}

| Method | ATE RMSE [m] | End drift [m] | Drift/m | Loop residual [m] | Marker err [m] |
|---|---|---|---|---|---|
| IMU only | 584.217 ± 0.000 | 1457.308 ± 0.000 | 343.047 ± 0.000 | 1457.058 ± 0.000 | – |
| VIO | 1330.157 ± 0.000 | 3196.029 ± 0.000 | 752.338 ± 0.000 | 3196.730 ± 0.000 | – |
| VIO + anchors (EKF) | 22.695 ± 0.000 | 17.486 ± 0.000 | 4.116 ± 0.000 | 17.121 ± 0.000 | – |
| VIO + landmarks (graph SLAM) | 1322.385 ± 0.000 | 3196.029 ± 0.000 | 752.338 ± 0.000 | 3196.730 ± 0.000 | 250.966 ± 0.000 |
