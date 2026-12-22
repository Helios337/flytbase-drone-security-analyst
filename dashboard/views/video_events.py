"""Events and alerts with the triggering rule and stored evidence frames."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pandas as pd
import streamlit as st

from lib import api_get, api_post, api_url, hhmmss, page_header, pick_video, videos_or_warn

page_header(
    "Rule events",
    "Real footage",
    "Events the deterministic rule engine raised on the real video, with the rule, zone and evidence frames behind each.",
)

videos = videos_or_warn()
video_id = pick_video(videos)

left, mid, right = st.columns(3)
with left:
    severity = st.selectbox("Severity", ["(any)", "info", "low", "medium", "high", "critical"])
with mid:
    status = st.selectbox("Event status", ["(any)", "candidate", "validating", "triggered", "active", "resolved"])
with right:
    event_type = st.selectbox(
        "Event type",
        [
            "(any)",
            "vehicle_entered_restricted_zone",
            "vehicle_dwelled_in_restricted_zone",
            "frame_occupancy_threshold_exceeded",
            "person_observed",
        ],
    )

params = {"video_id": video_id, "limit": 200}
if severity != "(any)":
    params["severity"] = severity
if status != "(any)":
    params["status"] = status
if event_type != "(any)":
    params["event_type"] = event_type
events = api_get("/api/events", **params)["events"]

if not events:
    st.info("No events match these filters. Events exist only when a configured rule fires.")
    st.stop()

table = pd.DataFrame(
    [
        {
            "Event": e["event_id"],
            "Type": e["event_type"],
            "Severity": e["severity"],
            "Start (s)": round(e["start_pts_s"], 2),
            "End (s)": round(e["end_pts_s"], 2),
            "Frames": f"{e['first_frame_index']}-{e['last_frame_index']}",
            "Status": e["status"],
        }
        for e in events
    ]
)
st.dataframe(table, hide_index=True, use_container_width=True)
st.caption(
    "Events are rows produced by the deterministic rule engine. Zones are operator assumptions, "
    "not dataset ground truth."
)

st.divider()
labels = [f"event {e['event_id']}: {e['event_type']} at {e['start_pts_s']:.1f}s" for e in events]
chosen = st.selectbox("Inspect event", labels)
event_id = int(chosen.split()[1].rstrip(":"))
detail = api_get(f"/api/events/{event_id}")
event = detail["event"]

meta_left, meta_right = st.columns(2)
with meta_left:
    st.subheader(f"Event {event_id}")
    st.write(f"**{event['event_type']}**, severity **{event['severity']}**, status **{event['status']}**")
    st.write(
        f"Time {hhmmss(event['start_pts_s'])} to {hhmmss(event['end_pts_s'])} "
        f"({event['start_pts_s']:.2f}-{event['end_pts_s']:.2f} s), "
        f"frames {event['first_frame_index']}-{event['last_frame_index']}."
    )
    st.write(f"Rule score **{event['score']:.3f}** - {event['score_definition']}")
    st.write(f"Rule explanation: {event['reason']}")
with meta_right:
    rule = detail.get("rule")
    zone = detail.get("zone")
    alert = detail.get("alert")
    if rule:
        st.write(
            f"Rule `{rule['rule_key']}` v{rule['version']} ({rule['rule_type']}, "
            f"severity {rule['severity']}, {'enabled' if rule['enabled'] else 'disabled'})."
        )
        with st.expander("Rule parameters"):
            st.json(rule["params"])
    if zone:
        st.write(
            f"Zone `{zone['zone_id']}` in {zone['space']} space"
            + (", set by the operator rather than the dataset. " if zone["is_assumption"] else ". ")
            + zone["description"]
        )
    if alert:
        st.write(f"Alert {alert['alert_id']} - {alert['status']}: {alert['headline']}")
        if alert["status"] == "open":
            if st.button(f"Acknowledge alert {alert['alert_id']}"):
                api_post(f"/api/alerts/{alert['alert_id']}/acknowledge")
                st.success("Alert acknowledged.")
                st.rerun()

st.subheader("Evidence frames")
evidence = detail.get("evidence", [])
if not evidence:
    st.caption("No evidence frames stored for this event.")
else:
    columns = st.columns(max(2, min(3, len(evidence))), gap="medium")
    for position, item in enumerate(evidence):
        with columns[position % len(columns)]:
            st.caption(f"Frame {item['frame_index']} at {item['pts_s']:.2f} s")
            if item.get("url"):
                try:
                    response = httpx.get(api_url(item["url"]), timeout=30)
                    response.raise_for_status()
                    st.image(response.content, use_container_width=True)
                except Exception as exc:  # noqa: BLE001
                    st.caption(f"Evidence image unavailable: {exc}")
