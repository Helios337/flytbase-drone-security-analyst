"""Telemetry: drone path, altitude, data quality, target-vehicle GPS with provenance."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from lib import api_get, kpi_row, page_header, pick_video, videos_or_warn

page_header("Telemetry", "Real footage")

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
PAGE = 10_000  # About 3.6 MB of JSON; Vercel rejects responses over 4.5 MB.
rows = []
while True:
    page = api_get(f"/api/videos/{video_id}/telemetry", stride=stride, limit=PAGE, offset=len(rows))["telemetry"]
    rows += page
    if len(page) < PAGE:
        break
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

speeds = frame["vehicle_speed"].dropna()
kpi_row(
    [
        ("Rows shown", f"{len(frame):,}", f"every {stride} frame(s)"),
        ("Drone altitude", f"{frame['drone_alt_m'].min():.0f}-{frame['drone_alt_m'].max():.0f} m", "above take-off"),
        ("Target vehicle speed",
         f"{speeds.min():.1f}-{speeds.max():.1f} m/s" if len(speeds) else "unavailable", "interpolated 1 Hz GPS"),
        ("Video covered", f"0-{frame['video_time_s'].max():.0f} s", f"{len(rows):,} rows"),
    ]
)

st.subheader("Drone altitude")
st.line_chart(frame, x="video_time_s", y="drone_alt_m", x_label="Video time (s)", y_label="Altitude (m)",
              height=240)

st.subheader("Target-vehicle speed")
if speeds.empty:
    st.caption("No target-vehicle speed values available.")
else:
    st.line_chart(frame, x="video_time_s", y="vehicle_speed", x_label="Video time (s)", y_label="Speed (m/s)",
                  height=240)
    provenance = ", ".join(
        f"{name}: {count:,}" for name, count in frame["vehicle_provenance"].value_counts().items()
    )
    st.caption(f"Provenance of displayed vehicle rows - {provenance}.")

st.subheader("Drone ground path")
map_rows = frame.dropna(subset=["drone_lat", "drone_lon"]).rename(
    columns={"drone_lat": "lat", "drone_lon": "lon"}
)
st.map(map_rows[["lat", "lon"]], size=6, height=420, color="#5B9BF8")
st.caption(
    "The drone flies a transit route rather than orbiting one property, so fixed image-space "
    "zones would drift. Rules therefore use geographic zones."
)
