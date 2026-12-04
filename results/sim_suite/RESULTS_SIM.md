# SIMULATED (not real-world) experiment results (mean ± std over repeated runs; std = 0 for a single run)

## E1_simple_path

Detection: {'frames_with_marker_pct': 90.79754601226993, 'longest_marker_free_gap_s': 0.20000000000000018, 'n_detections': 162, 'detection_success_pct': 91.52542372881356}

| Method | ATE RMSE [m] | Rot RMSE [deg] | End drift [m] | Drift/m | Marker err [m] |
|---|---|---|---|---|---|
| IMU only | 2.343 ± 0.558 | 1.457 ± 0.332 | 5.004 ± 1.362 | 0.896 ± 0.244 | – |
| VIO | 0.172 ± 0.081 | 1.137 ± 0.667 | 0.249 ± 0.095 | 0.045 ± 0.017 | – |
| VIO + anchors (EKF) | 0.047 ± 0.017 | 0.685 ± 0.062 | 0.019 ± 0.014 | 0.003 ± 0.002 | – |
| VIO + landmarks (graph SLAM) | 0.118 ± 0.035 | 2.128 ± 0.152 | 0.187 ± 0.035 | 0.034 ± 0.006 | 0.140 ± 0.030 |

## E2_marker_loss

Detection: {'frames_with_marker_pct': 44.905660377358494, 'longest_marker_free_gap_s': 12.05, 'n_detections': 266, 'detection_success_pct': 48.18840579710145}

| Method | ATE RMSE [m] | Rot RMSE [deg] | End drift [m] | Drift/m | Loop residual [m] | Marker err [m] |
|---|---|---|---|---|---|---|
| IMU only | 27.412 ± 8.160 | 1.165 ± 0.322 | 60.823 ± 17.186 | 2.773 ± 0.783 | 60.829 ± 17.186 | – |
| VIO | 0.143 ± 0.004 | 2.889 ± 1.129 | 0.205 ± 0.073 | 0.009 ± 0.003 | 0.205 ± 0.073 | – |
| VIO + anchors (EKF) | 0.060 ± 0.014 | 0.439 ± 0.019 | 0.018 ± 0.002 | 0.001 ± 0.000 | 0.025 ± 0.007 | – |
| VIO + landmarks (graph SLAM) | 0.125 ± 0.010 | 2.647 ± 0.953 | 0.184 ± 0.091 | 0.008 ± 0.004 | 0.183 ± 0.091 | 0.148 ± 0.053 |

## E3_closed_loop

Detection: {'frames_with_marker_pct': 83.01886792452831, 'longest_marker_free_gap_s': 0.9499999999999993, 'n_detections': 489, 'detection_success_pct': 88.58695652173913}

| Method | ATE RMSE [m] | Rot RMSE [deg] | End drift [m] | Drift/m | Loop residual [m] | Marker err [m] |
|---|---|---|---|---|---|---|
| IMU only | 27.412 ± 8.160 | 1.165 ± 0.322 | 60.823 ± 17.186 | 2.773 ± 0.783 | 60.829 ± 17.186 | – |
| VIO | 0.105 ± 0.018 | 1.321 ± 0.695 | 0.163 ± 0.016 | 0.007 ± 0.001 | 0.161 ± 0.014 | – |
| VIO + anchors (EKF) | 0.039 ± 0.009 | 0.349 ± 0.063 | 0.046 ± 0.006 | 0.002 ± 0.000 | 0.046 ± 0.004 | – |
| VIO + landmarks (graph SLAM) | 0.056 ± 0.009 | 1.623 ± 0.343 | 0.057 ± 0.032 | 0.003 ± 0.001 | 0.054 ± 0.027 | 0.050 ± 0.003 |

## E4_relocalisation

Detection: {'frames_with_marker_pct': 58.91891891891892, 'longest_marker_free_gap_s': 3.0, 'n_detections': 126, 'detection_success_pct': 68.47826086956522}

| Method | ATE RMSE [m] | Rot RMSE [deg] | End drift [m] | Drift/m | Reloc time [s] |
|---|---|---|---|---|---|
| Relocalisation (map + EKF) | 0.092 ± 0.005 | 2.102 ± 0.417 | 0.095 ± 0.008 | 0.014 ± 0.001 | 3.000 ± 0.000 |
| VIO | 1.160 ± 0.588 | 41.148 ± 21.494 | 0.893 ± 0.148 | 0.134 ± 0.022 | – |

## E5_difficult

Detection: {'frames_with_marker_pct': 23.35164835164835, 'longest_marker_free_gap_s': 2.0500000000000003, 'n_detections': 85, 'detection_success_pct': 54.140127388535035}

| Method | ATE RMSE [m] | Rot RMSE [deg] | End drift [m] | Drift/m | Loop residual [m] | Marker err [m] |
|---|---|---|---|---|---|---|
| IMU only | 12.496 ± 2.103 | 3.092 ± 0.977 | 27.590 ± 5.868 | 1.265 ± 0.269 | 27.599 ± 5.864 | – |
| VIO | 0.175 ± 0.009 | 3.127 ± 0.981 | 0.197 ± 0.015 | 0.009 ± 0.001 | 0.204 ± 0.013 | – |
| VIO + anchors (EKF) | 0.101 ± 0.022 | 1.312 ± 0.539 | 0.070 ± 0.015 | 0.003 ± 0.001 | 0.069 ± 0.021 | – |
| VIO + landmarks (graph SLAM) | 0.154 ± 0.008 | 3.976 ± 0.491 | 0.183 ± 0.003 | 0.008 ± 0.000 | 0.190 ± 0.001 | 0.208 ± 0.001 |
