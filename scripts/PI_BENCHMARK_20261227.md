# Camera detector comparison · 27 December 2026

## Accuracy on the Mac mini

All three saved replay cases were downloaded and checked against their recorded SHA-256 hashes. Four reviewed frames qualified. The runner accepts a case if every label has its own match at IoU ≥ 0.30. It groups cars with trucks and allows extra predictions.

| Case | YOLO11n | YOLO26n NCNN | YOLO26s NCNN |
|---|---|---|---|
| Streetlight, 0 and 1.975 seconds | No detections | No detections | No detections |
| Overnight pair, 65.539 seconds | Missed both | Missed both, predicted car | Both matched, extra person box and car |
| Vehicle image | Missed | Matched as truck | Matched as truck |
| Cases passed | 1/3 | 2/3 | 3/3 |

### Additional camera 101 validation

The separate camera 101 sample has 26 scored frames and 4 uncertain frames excluded. Its 16 approximate person labels were AI-reviewed with help from previous predictions. These are person appearances across images. The project benchmark uses one-to-one person matches at IoU ≥ 0.50. Unmatched predictions can include localization errors and duplicate boxes. They do not measure alerts sent.

| Configuration | Matched | Missed | Unmatched person predictions |
|---|---:|---:|---:|
| YOLO11n live, 35% | 8 | 8 | 9 |
| YOLO26n, 15% | 10 | 6 | 17 |
| YOLO26s, 15% | 14 | 2 | 3 |
| YOLO26n, 25% | 9 | 7 | 13 |
| YOLO26s, 25% | 14 | 2 | 0 |
| YOLO26n, 35% | 9 | 7 | 10 |
| YOLO26s, 35% | 13 | 3 | 0 |
| YOLO26n, 45% | 9 | 7 | 3 |
| YOLO26s, 45% | 13 | 3 | 0 |

All configurations requested 960 pixels. The two NCNN models used the same CLAHE contrast enhancement and square padding. YOLO11n used the current 35% threshold without CLAHE, with square padding in the runner and default padding for the separate validation and Pi timing. The threshold sweep filtered existing predictions. A separate test set is needed to confirm any threshold choice.

## Raspberry Pi 5 · 2 GB

The tests used the camera application's prediction function in a separate low-priority process with the live service still running. Each model saw the same Ultralytics bus.jpg resized to 480 × 544. Three warmups preceded 20 timed predictions per model. Timing includes preprocessing and postprocessing and excludes camera decoding, motion gating and queue delays. Each peak memory value covers the benchmark process. One run per model under varying load gives indicative performance only. N used an FP16 export and S used the installed full-precision export. Both NCNN weight files matched the Mac copies by SHA-256.

### Timing results

The second pass ran in reverse order with three warmups and 12 predictions per model. Six samples from the camera preview had the same hash, so this represents a single repeated preview resized to 480 × 544. The camera test used nice +4 with passive OpenMP waiting. The bus test used nice +15. I briefly suspended and resumed the first bus baseline during diagnostics, so its throughput and tail latency are unreliable. Use the camera pass for comparisons.

| Input | Model | FPS | Median ms | 95th percentile ms | CPU % | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Camera | YOLO11n | 0.26 | 3624 | 5460 | 139 | 498 |
| Camera | Nano | 1.34 | 714 | 925 | 120 | 506 |
| Camera | Small | 0.42 | 1812 | 4399 | 96 | 564 |
| Bus | YOLO11n (interrupted) | 0.18 | 3243 | 13914 | 99 | 488 |
| Bus | Nano | 1.15 | 850 | 1033 | 147 | 484 |
| Bus | Small | 0.52 | 1893 | 2135 | 142 | 602 |

CPU is process CPU time relative to elapsed prediction time, with 100% representing one core. Both camera workers were ready after the benchmark. The additional process competed with the existing detector, and these results cannot predict throughput when replacing it. The live detector and camera settings were left unchanged.

## Overnight motion sequence on the Mac mini

For an equal-input comparison, the 119 motion timestamps from the previous full overnight replay were converted to frame indices using OpenCV's reported frame rate. Each model processed the same frames offline. During seconds 63–72, 14 samples qualified. Person boxes centered near the car (x 298–339, y 75–150) appeared on 5 of those frames for YOLO11n, 6 for Nano and 10 for Small at the tested defaults. At 25% for Small, 9 frames still had a person in that area. These are positive frames, not counts of distinct people. This diagnostic region was chosen after viewing the clip. No model predicted a person on the 105 sampled frames outside the time window. The fixed schedule excludes real-world queue drops and cannot establish how many alerts the Pi would send.

### Would the overnight person alert qualify?

I fed the stored predictions through the current PriorityAreaGate in capture order with the overnight full-scene setting. YOLO11n and Nano first qualified at 66.66 seconds. Small qualified at 66.13 seconds. These offsets refer to the capture time of the confirming frame. Actual delivery would take longer.

To check sensitivity to lost samples I kept every second, third or fourth motion frame and tried each starting offset. Counts below show how many offsets resulted in an alert. This deliberately simple stress test does not reproduce queue scheduling.

| Frames kept | YOLO11n | Nano | Small |
|---|---:|---:|---:|
| Every frame | 1/1 | 1/1 | 1/1 |
| Every second | 2/2 | 2/2 | 2/2 |
| Every third | 1/3 | 1/3 | 3/3 |
| Every fourth | 0/4 | 0/4 | 3/4 |
