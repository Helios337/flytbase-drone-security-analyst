"""Overview: what is indexed, what was processed, what fired.

Every value on this page comes from the API. An empty index shows zeros and
instructions, never placeholder demo data.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lib import api_get, hhmmss, videos_or_warn

st.set_page_config(page_title="Drone Security Analyst", layout="wide")

st.title("Drone Security Analyst")
st.caption(
    "Evidence-grounded review of recorded drone video and recorded telemetry. "
    "Alerts come from a deterministic rule engine, not from a language model."
)

videos = videos_or_warn()
if not videos:
    st.info(
        "No video is registered. Register the configured dataset first:\n\n"
        "```\\npython -m app.worker --register\\n```"
    )
    st.stop()

video_ids = [v["video_id"] for v in videos]
selected = st.selectbox("Video", video_ids, index=0)
detail = api_get(f"/api/videos/{selected}")
counts = detail["counts"]
video = detail["video"]

left, right = st.columns([2, 1])
with left:
    st.subheader("Indexed media")
    st.write(
        f"**{video['width']}x{video['height']}**, {video['fps']:.3f} fps, "
        f"{video['frame_count']} frames, {hhmmss(video['duration_s'])} duration, "
        f"{video['size_bytes'] / 1e9:.2f} GB, codec {video['codec']}."
    )
    st.write(
        f"Dataset **{video['dataset_name']}** ({video['dataset_license']}). "
        f"Record type `{video['record_type']}`, replayed `{video['replayed']}`. "
        f"Checksum `{video['checksum_sha256'][:16]}...`"
    )
with right:
    st.subheader("Processing")
    job = detail["latest_job"]
    if job:
        st.write(f"Job `{job['job_id']}` - {job['status']} / stage `{job['stage']}`")
        st.progress(min(1.0, float(job["progress"] or 0.0)))
        metrics = job["metrics"] or {}
        if metrics:
            st.caption(
                f"{metrics.get('processed_frames', 0)} processed frames, "
                f"{metrics.get('mean_inference_ms', 'n/a')} ms mean inference, "
                f"{metrics.get('elapsed_s', 'n/a')} s elapsed"
            )
        if job.get("error"):
            st.error(job["error"])
    else:
        st.write("No processing job yet.")

st.divider()
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Frames indexed", f"{counts['frames_indexed']:,}")
col2.metric("Frames analysed", f"{counts['frames_analysed']:,}")
col3.metric("Detections", f"{counts['detections']:,}")
col4.metric("Tracks", f"{counts['tracks']:,}")
col5.metric("Events", f"{counts['events']:,}")
col6.metric("Open alerts", f"{counts['open_alerts']:,}")

st.divider()
st.subheader("Recent events")
events = api_get("/api/events", video_id=selected, limit=10)["events"]
if events:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "event": e["event_id"],
                    "type": e["event_type"],
                    "severity": e["severity"],
                    "start": f"{e['start_pts_s']:.1f}s",
                    "end": f"{e['end_pts_s']:.1f}s" if e["end_pts_s"] is not None else "",
                    "frames": f"{e['first_frame_index']}-{e['last_frame_index']}",
                    "status": e["status"],
                }
                for e in events
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
else:
    st.caption("No events stored for this video yet.")

st.subheader("Open alerts")
alerts = api_get("/api/alerts", video_id=selected, status="open", limit=10)["alerts"]
if alerts:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "alert": a["alert_id"],
                    "severity": a["severity"],
                    "event": a["event_id"],
                    "headline": a["headline"],
                }
                for a in alerts
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
else:
    st.caption("No open alerts. The rule engine raises alerts only when a rule fires.")

st.divider()
st.caption(
    "Zones are operator assumptions in geographic coordinates. Detector observations are not "
    "confirmed incidents. Track serials are association IDs, not identities. "
    "Pedestrian-class detections on nadir footage include known false positives."
)
