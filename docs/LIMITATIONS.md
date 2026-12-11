# Limitations

Each limitation below is measured or structurally grounded, not a disclaimer boilerplate.

## 1. Pedestrian detection is not trustworthy on this footage

People are roughly 15 pixels tall at 118 to 156 m AGL.
The VisDrone detector produces pedestrian boxes of about 8x20 px on tree shadows and roof edges, with confidence up to 0.65.
The `person_observed_in_frame` rule is therefore present but disabled by default, and the docs and dashboard state that pedestrian boxes include false positives.

Consequence: no person-related security claim (loitering, intrusion, tailgating) is demonstrated on this data.

## 2. Target-vehicle GPS is mostly interpolated

The underlying vehicle track is about 1 Hz while video telemetry is 59.94 Hz.
Only 1 of 23,369 vehicle samples is marked `exact` in the source file; the rest are interpolated.
The app keeps that provenance and displays it, but the true precision of a vehicle position is that of the 1 Hz source, with about 4.7 to 5.4 m horizontal accuracy.

## 3. Object geolocation is not claimed

Camera intrinsics exist, but a validated per-frame camera pose and a terrain model do not.
Projecting a bounding box to the ground would be guesswork, so the system does not claim where a detected object is on the ground.
It shows the drone position and the target vehicle's own GPS instead.

## 4. No detector or tracker accuracy metrics

There is no labelled ground-truth set for this sequence, so reporting precision, recall, mAP, IDF1 or HOTA would mean inventing numbers.
The experiments record what was measured: detection counts on sampled real frames, a direct visual inspection, and a documented comparison between the COCO baseline and the VisDrone model.
A small manually annotated evaluation set is the next step before any metric is published.

## 5. The flight is a transit, so pixel-space zones are meaningless

The drone travels 2.65 km at a mean 6.8 m/s.
A pixel polygon drawn at the start drifts off its physical location within seconds.
Zones are therefore geographic, and they are operator assumptions, not dataset ground truth.

## 6. Thresholds are prototype defaults, not standards

Dwell time, speed gate, occupancy threshold and cooldowns were chosen to match observable events in this clip.
They are recorded in `app/security/rules.yaml` and are configurable, with the measured justification in comments.
They are not industry standards and are not presented as such.

## 7. One sequence, one site

Only `DJI_1002` was processed end to end.
Nothing here is evidence of behaviour on other flights, other sites or other cameras.

## 8. Tracker serial numbers are not identities

ByteTrack serials are short-lived association ids scoped to one tracker session in one video.
No re-identification across gaps or videos is implemented or claimed.

## 9. Frames without telemetry exist

Two trailing video frames have no telemetry row.
They are recorded as unmatched, and the app never fabricates values for them.
Frame timing is trustworthy to about one frame interval, not to the millisecond, because of a measured +39.4 ppm clock skew.

## 10. Container inference is CPU only

Docker Compose runs the detector on CPU.
The MPS path is a local convenience and is not exercised inside the container.
Throughput in the container will be lower than the local measurements.

The compose file builds and runs on this machine.
The image was built and smoke-tested: migrations applied, the mounted dataset registered, and a short container job succeeded on CPU (`3 frames, 39 detections, 10 tracks, 1 event`).
The Debian sources in the image are rewritten from HTTP to HTTPS because this host blocks plain HTTP.
Throughput in the container will be lower than the local MPS measurements, and full-clip container timing was not measured.

## 11. The agent is a retrieval interface, not an analyst

The deterministic provider answers from stored rows and refuses to guess.
The optional LLM provider is grounded by tools and a strict prompt, but its prose can still be wrong in ways the citations expose.
Neither provider can create, modify or resolve an alert.

## 12. Detection gaps remain

On nadir frames, even the VisDrone model misses some visible vehicles and produces occasional false positives among parked cars.
The experiments report the measured counts rather than an idealised scene description.
