# Experiments and measured results

Every number below was produced by running the code in this repository on the real `DJI_1002` files.
Nothing here is an estimate from documentation or a benchmark copied from a paper.

## 1. Detector selection

The first baseline was the stock COCO YOLO11s (`yolo11s.pt`), run on real frames at 1920x1080.
The scene visibly contains about fifteen vehicles, yet the COCO model found almost none.
The problem is the nadir domain: COCO is trained on street-level photographs, where cars look nothing like top-down rectangles.

Measured on real frames at `imgsz=1280`, `conf=0.25`:

| Frame | COCO YOLO11s | VisDrone YOLO11s |
| --- | --- | --- |
| 0 | 1 | 5 |
| 3,000 | 1 | 16 |
| 6,000 | 2 | 9 |
| 12,000 | 0 | 14 |
| 18,000 | 0 | 56 |
| 23,000 | 11 | 4 |

At `conf=0.10` the VisDrone model returns 10, 25, 15, 20, 69 and 5 on the same frames, confirming it is not a threshold artefact.

## 2. Ruled-out fixes

The COCO failure was not only object size, so resolution and tiling were tested before switching models.

| Configuration | Detections on frame 12,000 |
| --- | --- |
| imgsz 1280, conf 0.25 | 0 |
| imgsz 1280, conf 0.10 | 1 |
| imgsz 1920, conf 0.10 | 2 |
| imgsz 1920, conf 0.25 | 0 |
| Tiled 2x2, conf 0.10 | 6 (5 car, 1 truck) |
| Tiled 2x3, conf 0.10 | 4 car |
| Tiled 3x4, conf 0.10 | 2 |

Neither resolution nor tiling fixes a domain mismatch, and tiling multiplies cost.
The chosen fix was a VisDrone-tuned YOLO11s of the same architecture, which makes the comparison fair.
Tiled inference was therefore not adopted.

## 3. Chosen detector

- Checkpoint: `erbayat/yolov11s-visdrone` on Hugging Face, MIT tag, 19,186,259 bytes.
- SHA-256 recorded in every job's metrics.
- Input 1280, confidence 0.25, IoU 0.70, at most 300 detections, classes 0 to 9.
- Inference is 46 to 234 ms per frame on Apple MPS, median about 50 ms.

Licence caveat: the weights use the Ultralytics framework, whose code is AGPL-3.0.
Commercial use of the weights has not been legally reviewed and is not claimed to be cleared.

## 4. Sampling rate

Processing every source frame (59.94 fps) spends most compute on frames that add no track information.
The replay plan samples every 12th frame at a requested 5 fps, giving an effective 4.995 fps.

- Source frames: 23,372.
- Processed frames: 1,948.
- Skipped frames: 21,424, recorded as `not_processed`, never as empty.
- Sampling is phase-locked to frame 0, so a rerun selects exactly the same frames.

Five fps was chosen as an experiment starting point: it is enough for vehicles crossing a zone, and it keeps a full pass under about ten minutes on a laptop.
It is not asserted to be optimal.

## 5. Frame alignment

Measured against the ideal timestamp for each frame index:

- Matched frames: 23,370 of 23,372, coverage 0.999914.
- Exact matches: 19,707.
- Documented index kept but drifting by more than half a frame: 3,663.
- Unmatched video frames: 2, at the tail.
- Maximum absolute deviation: 0.0156 s, under one 0.0167 s frame interval.
- Clock skew: +39.4 ppm.

The documented index join is retained, because it never exceeds one frame and because the dataset documents it.
The drift classification exists so nobody reads per-frame telemetry time to the millisecond.

## 6. Tracker configuration

ByteTrack with `track_high_thresh` 0.5, `track_low_thresh` 0.1, `new_track_thresh` 0.6, `track_buffer` 15 processed frames, `match_thresh` 0.8, and score fusion enabled.

Because the buffer counts processed frames, the configuration records both meanings: 15 processed frames at 4.995 fps is about 3.0 seconds of source time.
Changing the sampling rate therefore changes the real-time meaning of the buffer, which the stored config makes visible.

## 7. Full-clip run

One job over the whole sequence at 5 fps, on Apple M3 with MPS:

| Metric | Value |
| --- | --- |
| Frames processed | 1,948 |
| Frames with zero detections | 0 |
| Frames failed to decode | 0 |
| Detections stored | 32,822 |
| Unique tracks stored | 885 |
| Track observations stored | 17,237 |
| Events | 4 |
| Alerts | 4 |
| Evidence JPEGs | 7 |
| Wall time | 623.5 s |
| Throughput | 3.12 processed frames/s |
| Mean inference | 56.3 ms per frame |

Detection mix across the clip:

| Class | Detections | Mean confidence |
| --- | --- | --- |
| car | 29,052 | 0.732 |
| van | 1,844 | 0.550 |
| pedestrian | 698 | 0.337 |
| truck | 447 | 0.510 |
| motor | 223 | 0.367 |
| bicycle | 180 | 0.320 |
| tricycle | 156 | 0.446 |
| bus | 146 | 0.607 |
| awning-tricycle | 71 | 0.434 |
| people | 5 | 0.281 |

Pedestrian boxes are the weak class by a wide margin: mean confidence 0.337, and direct visual inspection showed boxes tracking shadows and roof edges.
That is why the person rule ships disabled.

Zero empty frames is expected rather than suspicious: the drone flies over a dense residential scene with many parked cars in nearly every frame.

## 8. Rule threshold experiment

Occupancy rule: fire when more than `threshold` vehicle boxes persist for four consecutive processed frames.

At threshold 15 the clip produced six alerts with peaks of 19, 16, 18, 17, 57 and 16, which is mostly noise.
At threshold 25 only the two genuinely dense frames remain, with peaks of 26 and 27.
The shipped default is 25, and the measured justification is recorded in a comment in `app/security/rules.yaml`.

This is a prototype default tuned to one clip, not a standard.

## 9. Security events produced

| Event | Type | Severity | Time | Rule score |
| --- | --- | --- | --- | --- |
| 1 | `vehicle_entered_restricted_zone` | medium | 83.88 to 130.53 s | 1.0 (binary) |
| 2 | `vehicle_dwelled_in_restricted_zone` | high | 104.90 to 109.51 s | 0.501 |
| 3 | `frame_occupancy_threshold_exceeded` | low | 246.65 to 247.25 s | 0.520 |
| 4 | `frame_occupancy_threshold_exceeded` | low | 318.92 to 319.52 s | 0.540 |

Event 2 lines up with the independently measured real stop in the 1 Hz vehicle GPS at t=105.1 to 109.1 s near 30.27948, -97.76524.
That agreement is evidence that the video, the telemetry and the rule evaluation describe the same physical event.

The dwell score is `min(1, observed/(2*dwell_s))`, so 0.501 means the vehicle was inside for 3.0 s against a 3 s threshold, i.e. just past the boundary.
The occupancy score is `min(1, peak/(2*threshold))` and is a scale indicator, not a calibrated probability.

## 10. What was not measured

- Detection precision, recall or mAP: there is no labelled ground-truth set for this footage.
- Tracking IDF1, HOTA or identity switches: same reason.
- BoT-SORT comparison: not run, because the baseline tracker already produced consistent tracks and a comparison without ground truth would be decorative.
- Inference-rate sensitivity across 10 and 15 fps: the 5 fps experiment was sufficient to prove the pipeline, and the higher rates remain a documented next step.
