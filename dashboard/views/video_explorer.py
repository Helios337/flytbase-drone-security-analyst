"""Video explorer: seek to a stored frame, see stored boxes and the telemetry row."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from lib import api_get, data_uri, draw_overlay, hhmmss, page_header, pick_video, read_frame, videos_or_warn

page_header(
    "Frame explorer",
    "Real footage",
    "Any source frame with the detector's boxes, the tracks through it and the telemetry row it was joined to.",
)

videos = videos_or_warn()
video_id = pick_video(videos)
video = next(v for v in videos if v["video_id"] == video_id)

fps = float(video["fps"])
frame_count = int(video["frame_count"] or 0)

events = api_get("/api/events", video_id=video_id, limit=200)["events"]
event_labels = ["(none)"] + [
    f"event {e['event_id']}: {e['event_type']} at {e['start_pts_s']:.1f}s" for e in events
]
chosen_event = st.selectbox("Jump to event", event_labels, index=0)

if "frame_index" not in st.session_state:
    st.session_state["frame_index"] = 0
if chosen_event != "(none)":
    index = event_labels.index(chosen_event) - 1
    st.session_state["frame_index"] = int(events[index]["first_frame_index"])

col_time, col_frame = st.columns(2)
with col_time:
    seconds = st.number_input(
        "Video time (s)",
        min_value=0.0,
        max_value=max(0.0, frame_count / fps),
        value=float(st.session_state["frame_index"]) / fps,
        step=1.0,
        format="%.2f",
    )
with col_frame:
    frame_index = st.number_input(
        "Frame index",
        min_value=0,
        max_value=max(0, frame_count - 1),
        value=int(st.session_state["frame_index"]),
        step=1,
    )

if abs(seconds - float(frame_index) / fps) > 0.01:
    frame_index = int(round(seconds * fps))
st.session_state["frame_index"] = int(frame_index)

detail = api_get(f"/api/videos/{video_id}/frames/{int(frame_index)}")
frame = detail["frame"]
detections = detail["detections"]
tracks = detail["tracks"]

image = read_frame(video_id, int(frame_index))
if image is None:
    st.error(f"Could not decode source frame {frame_index}.")
else:
    overlay_items = tracks if tracks else detections
    st.image(
        data_uri(draw_overlay(image, overlay_items)),
        caption=(
            f"Frame {frame_index} at {hhmmss(frame['pts_s'])} - "
            f"{len(detections)} detections, {len(tracks)} tracked boxes. "
            "Boxes are drawn from stored database rows."
        ),
        use_container_width=True,
    )

status_col, sync_col, tel_col = st.columns(3)
status_col.metric("Inference status", frame["inference_status"])
sync_col.metric("Sync status", frame["sync_status"])
telemetry = detail["telemetry"]
if telemetry:
    tel_col.metric("Drone altitude", f"{telemetry['drone']['altitude_m']:.1f} m")
else:
    tel_col.metric("Drone altitude", "unavailable")

if frame["inference_status"] == "not_processed":
    st.warning(
        "This frame was never run through inference because the replay plan samples frames. "
        "It is not a frame where no object was detected."
    )

tab_det, tab_tracks, tab_tel = st.tabs(["Detections", "Tracks at this frame", "Telemetry row"])

with tab_det:
    if detections:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Class": d["class_name"],
                        "Confidence": round(d["confidence"], 3),
                        "x1": round(d["bbox"]["x1"], 1),
                        "y1": round(d["bbox"]["y1"], 1),
                        "x2": round(d["bbox"]["x2"], 1),
                        "y2": round(d["bbox"]["y2"], 1),
                        "Model": d["model_name"],
                    }
                    for d in detections
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Detector observations, not confirmed incidents.")
    else:
        st.caption("No detection rows stored for this frame.")

with tab_tracks:
    if tracks:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Track": t["track_id"],
                        "Class": t["class_name"],
                        "Confidence": round(t["confidence"], 3),
                        "Drone lat": t["drone_lat"],
                        "Drone lon": t["drone_lon"],
                        "Drone alt (m)": t["drone_altitude_m"],
                        "x1": round(t["bbox"]["x1"], 1),
                        "y1": round(t["bbox"]["y1"], 1),
                    }
                    for t in tracks
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Track IDs are ByteTrack association IDs, not verified identities.")
    else:
        st.caption("No tracked boxes stored at this frame.")

with tab_tel:
    if telemetry:
        drone = telemetry["drone"]
        vehicle = telemetry["vehicle"]
        st.write(
            f"Drone: {drone['lat']:.6f}, {drone['lon']:.6f}, {drone['altitude_m']:.1f} m "
            f"(provenance `{drone['provenance']}`)."
        )
        st.write(
            f"Target vehicle: {vehicle['lat']:.6f}, {vehicle['lon']:.6f}, "
            f"speed {vehicle['speed_mps']} m/s (provenance `{vehicle['provenance']}`)."
        )
        st.caption(
            "Vehicle values are the followed target's 1 Hz GPS interpolated to frame rate by the "
            "dataset authors. They are not positions of detected boxes."
        )
        st.write(f"Source row {telemetry['source_row']} in the synchronized telemetry file.")
    else:
        st.caption("No telemetry row mapped to this frame.")
