"""Telemetry: drone path, altitude, data quality, target-vehicle GPS with provenance."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from lib import api_get, pick_video, videos_or_warn

st.set_page_config(page_title="Telemetry", layout="wide")
st.title("Telemetry")

videos = videos_or_warn()
video_id = pick_video(videos)
video = next(v for v in videos if v["video_id"] == video_id)

st.caption(
    "Recorded telemetry, not simulated values. Drone rows come from the UAV telemetry file. "
    "Target-vehicle rows come from 1 Hz vehicle GPS interpolated to video frame rate by the "
    "dataset authors."
)

stride = st.select_slider(
    "Display sampling",
    options=[1, 5, 15, 30, 60, 120],
    value=60,
    format_func=lambda value: f"every {value} frame(s)",
)
payload = api_get(f"/api/videos/{video_id}/telemetry", stride=stride, limit=20000)
rows = payload["telemetry"]
if not rows:
    st.warning("No telemetry rows indexed for this video.")
    st.stop()

frame = pd.DataFrame(
    {
        "video_time_s": [r["video_time_s"] for r in rows],
        "frame_index": [r["frame_index"] for r in rows],
        "drone_lat": [r["drone"]["lat"] for r in rows],
        "drone_lon": [r["drone"]["lon"] for r in rows],
        "drone_alt_m": [r["drone"]["altitude_m"] for r in rows],
        "vehicle_speed": [r["vehicle"]["speed_mps"] for r in rows],
        "vehicle_provenance": [r["vehicle"]["provenance"] for r in rows],
    }
)

col1, col2, col3, col4 = st.columns([1, 1.25, 1.35, 1])
col1.metric("Rows shown", f"{len(frame):,}")
col2.metric("Drone altitude", f"{frame['drone_alt_m'].min():.0f}-{frame['drone_alt_m'].max():.0f} m")
speeds = frame["vehicle_speed"].dropna()
col3.metric(
    "Target vehicle speed",
    f"{speeds.min():.1f}-{speeds.max():.1f} m/s" if len(speeds) else "unavailable",
)
col4.metric("Video coverage", f"0-{frame['video_time_s'].max():.0f} s")

st.subheader("Drone altitude over time")
st.line_chart(frame.set_index("video_time_s")[["drone_alt_m"]], height=260)

st.subheader("Target-vehicle speed over time")
if speeds.empty:
    st.caption("No target-vehicle speed values available.")
else:
    st.line_chart(frame.set_index("video_time_s")[["vehicle_speed"]], height=260)
    provenance = ", ".join(
        f"{name}: {count:,}" for name, count in frame["vehicle_provenance"].value_counts().items()
    )
    st.caption(f"Provenance of displayed vehicle rows - {provenance}.")

st.subheader("Drone ground path")
map_rows = frame.dropna(subset=["drone_lat", "drone_lon"]).rename(
    columns={"drone_lat": "lat", "drone_lon": "lon"}
)
st.map(map_rows[["lat", "lon"]], size=6, height=420)
st.caption(
    "The drone flies a transit route rather than orbiting one property, so fixed image-space "
    "zones would drift. Rules therefore use geographic zones."
)
