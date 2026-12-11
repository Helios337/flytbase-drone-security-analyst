# Dataset audit: AirLock+

This document records what was actually measured from the downloaded files.
It separates dataset facts from analysis, and it marks every place where data is missing or derived.

## 1. Source and licence

The prototype uses the AirLock+ dataset, released with the WACV 2026 paper "AirLock+: Scaling UAV-to-Satellite Image Registration for Target Geolocalization and Geospatial Augmented Reality".

- Dataset id: `zhiyundeng/AirLock-WACV2026` on Hugging Face.
- Licence: CC BY 4.0, which permits commercial use with attribution.
- Attribution used in the app and this report: "AirLock+ Dataset by Zhiyun Deng, Austin Case, and Luis Sentis, licensed under CC BY 4.0."
- Citation: Deng et al., WACV 2026, pp. 3340-3349.
- Project page: https://airlock-wacv2026.github.io/

The reference basemap imagery shipped with the dataset (`reference-map/`) carries separate provider terms (Mapbox, OpenStreetMap, USDA NAIP).
This prototype does not use that imagery, so those terms do not apply to what it displays.

## 2. Files used

Selected sequence: `DJI_1002`, chosen after inspecting all seven flights because it has the lowest altitude and therefore the largest objects.

| File | Size | Role |
| --- | --- | --- |
| `uav-video/1080p/DJI_1002_1080p.mp4` | 658,996,466 bytes | The video actually processed. SHA-256 `86ecfd79e1cd…` |
| `telemetry/synchronized/DJI_1002.csv` | 23,370 data rows | The documented frame-aligned telemetry join. SHA-256 `03303ae7…` |
| `telemetry/uav/DJI_1002.csv` | 23,370 rows | Raw drone-only telemetry (`Time (s)`, latitude, longitude, altitude). |
| `telemetry/vehicle/DJI_1002.csv` | 411 rows | Real ~1 Hz target-vehicle GPS with accuracy fields. |
| `telemetry/vehicle-video-aligned/DJI_1002.csv` | 391 rows | Real ~1 Hz vehicle GPS aligned to video time. |
| `uav-video/calibration/dji_air2s_1080p.yaml` | - | Intrinsics for the 1080p video. Not used to geolocate detections; see limitations. |
| `previews/DJI_1002_preview.mp4` | 11 MB | 30 s composite with baked-in map and FPV insets. Deliberately NOT used for detection. |

Files are never committed to Git.
`data/` is in `.gitignore` and the app reads them through `DATA_ROOT`, so the repository stays free of raw video.

## 3. Video metadata (measured, not assumed)

Read with `ffprobe` and validated by decoding:

- Codec: h264, container `mov,mp4`.
- Resolution: 1920x1080.
- Frame rate: `60000/1001` = 59.94006 fps, and `r_frame_rate` equals `avg_frame_rate`, so the stream is constant frame rate.
- Frame count: 23,372. This is the container's `nb_frames`, and a full decode reached the same count.
- Duration: 389.922867 s (6:29.9).
- Stable id: `vid_86ecfd79e1cd`, derived from the file SHA-256 so a re-registration of identical bytes is idempotent.

Because the video is constant frame rate, frame index and presentation timestamp are interchangeable through `pts = index * 1001/60000`.
The ingestion layer still reads both from the file rather than assuming either.

## 4. Telemetry schema and provenance

The synchronized CSV has 12 columns and zero nulls.
Column meanings as documented by the dataset README:

| Column | Unit | Provenance | Notes |
| --- | --- | --- | --- |
| `frame_index` | - | source | Zero-based drone telemetry sample index; the documented join key. |
| `video_time_s` | s | source | Elapsed time from the start of the video. |
| `timestamp` | ISO local time | source | Absolute recording time, Austin local. |
| `drone_lat`, `drone_lon` | deg | source | Original drone position. |
| `drone_altitude_m` | m | source | Original drone altitude, range 118.1 to 155.9 m. |
| `vehicle_lat`, `vehicle_lon` | deg | interpolated | Target-vehicle GPS, linearly interpolated from the 1 Hz source. |
| `vehicle_altitude_m`, `vehicle_altitude_wgs84_m` | m | interpolated | Same source, same interpolation. |
| `vehicle_speed` | m/s | interpolated | Range 0.0 to 11.72 m/s. |
| `vehicle_data_status` | - | source | `exact`, `interpolated` or `unavailable`. |

Measured status counts for this sequence: `interpolated` 23,369, `exact` 1, `unavailable` 0.
This is a real dataset property, not a bug: the underlying vehicle track is sampled at about 1 Hz while video telemetry is at 59.94 Hz, so almost every vehicle row is an interpolation.
Every vehicle value is therefore stored and displayed with provenance `interpolated`, never presented as a measurement.

There are two separate GPS sources and the app never merges them:

- Drone GPS: `drone_lat`/`drone_lon` at 59.94 Hz.
- Target-vehicle GPS: `vehicle_lat`/`vehicle_lon`, real 1 Hz measurements interpolated to video time.

## 5. Frame-index alignment validation

The join is the documented `frame_index` mapping, validated rather than trusted blindly.

Measured against the ideal timestamp `frame_index * 1001/60000`:

- `video_time_s` deviates from the ideal by up to 0.0156 s, with a mean absolute deviation of 0.0029 s.
- The error grows linearly, which is a clock skew of +39.4 ppm between the telemetry clock and the video clock.
- One frame interval is 0.0167 s, so the worst drift is still under one frame (0.934 intervals).

Outcome of the join for all 23,372 video frames:

- 23,370 matched (coverage 0.999914).
- 19,707 marked `exact`: deviation within half a frame (8.34 ms).
- 3,663 marked `index_mapped_drift`: the documented index is kept, but the timestamp disagrees by more than half a frame, so per-frame timing must not be read below that resolution.
- 2 unmatched video frames, `[23370, 23371]`, because the video has 23,372 frames and telemetry has 23,370 rows.
- 0 unmatched telemetry rows.

The two trailing frames are recorded as `unmatched`.
Their telemetry is missing, not zero, and the app's frame rows show that status honestly.

## 6. What the footage actually contains

Frames were inspected directly, not assumed from the dataset description.

- The scene is a leafy residential neighbourhood in Austin, Texas, filmed near nadir from 118 to 156 m AGL.
- Detached houses, driveways, a cross-street intersection and a parking lot are visible.
- Cars are 40 to 70 pixels wide at 1920x1080. They are the reliably detectable object class.
- People would be roughly 15 pixels and are not reliably detectable at this altitude.
- The drone is in transit for the whole clip: 2,652.8 m of path, mean ground speed 6.8 m/s, maximum 723.3 m from the start point.

That last fact drives a design decision: fixed pixel-space zones are invalid for this footage, because the ground coverage shifts every second.
All demonstration zones are geographic polygons, and they are labelled as operator assumptions.
The reason is simple: a pixel polygon drawn over a house at t=0 would sit over a road a few seconds later.

## 7. Calibration and pose

Camera intrinsics exist for this video (`dji_air2s_1080p.yaml`, `plumb_bob`, 1920x1080).

What is not available: a validated camera pose and orientation per frame, and a terrain or ground-plane model.
Without both, projecting a bounding box onto the ground would be guesswork.
This prototype therefore does not claim object geolocation from detections, and the docs say so.
It uses telemetry for drone context and for the target vehicle's own real GPS only.

## 8. Suitability per candidate rule

| Rule type | Supported by this data? | Notes |
| --- | --- | --- |
| Object enters or exits a geographic zone | Yes | Drone and vehicle GPS are real, so geo zones are meaningful. |
| Object dwells in a zone while slow | Yes | Vehicle speed is present; measured stop at t=105.1-109.1 s. |
| Occupancy threshold in view | Yes | Per-frame vehicle counts are available; see experiments. |
| Person loitering | No, not defensibly | People are ~15 px; pedestrian detections are dominated by shadows. Rule exists but is disabled. |
| Line crossing with direction | Possible | Requires an operator-drawn line; not demonstrated, to avoid an unsupported claim. |
| Tailgating or access-control breach | No | Needs a suitable camera perspective and event annotations this dataset does not have. |
| Route deviation | No | Needs a reference route this dataset does not provide. |

## 9. Limitations recorded by the audit

- Nearly all target-vehicle positions are interpolated, so their precision is that of the 1 Hz source, not of the video frame rate.
- The vehicle GPS has horizontal accuracy of about 4.7 to 5.4 m and reports `Satellites = -1` (unknown).
- Two video frames have no telemetry.
- Frame timestamps are trustworthy to about one frame, not to the millisecond.
- Zones, schedules and thresholds in this prototype are configured assumptions, not dataset ground truth.
- The video shows one neighbourhood from one aircraft; nothing here generalises to other sites without re-validation.
