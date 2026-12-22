"""Query the patrol frame index by time, object, colour, location or text."""

from __future__ import annotations

import sys
from datetime import datetime, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from lib import SEVERITY_COLORS, SEVERITY_ORDER, alert_card, api_get, api_post, frame_card, hero, kpi_row, page_header

page_header(
    "Patrol index and alerts",
    intro="Every frame, alert, action and remembered entity for a patrol run, searchable by time, object, colour, location and text.",
)

runs = api_get("/api/scenarios")["runs"]
if not runs:
    st.info("No patrol runs yet.")
    st.stop()
runs = sorted(
    (r for r in runs if r["stats"]["frames"]),
    key=lambda r: (r["run_id"] != "patrol_demo_day", r["created_at"] or ""),
    reverse=False,
)
demo_first = runs[:1] + sorted(runs[1:], key=lambda r: r["created_at"] or "", reverse=True)
labels = {
    ("Scripted patrol day (demo)" if r["run_id"] == "patrol_demo_day" else r["name"])
    + f" · {r['stats']['frames']} frames": r
    for r in demo_first
}
if not labels:
    st.info("No patrol run has frames yet. Play the patrol day on the Live patrol feed page.")
    st.stop()
run = labels[st.selectbox("Patrol run", list(labels))]
run_id = run["run_id"]
day = datetime.fromisoformat(run["stats"]["start"]).date()

tab_search, tab_alerts, tab_actions, tab_memory, tab_brief = st.tabs(
    ["Frame index", "Alerts", "Actions", "Memory", "Day brief"]
)

# ---------------------------------------------------------------------------
with tab_search:
    st.caption('Try: object "truck", text "hoodie", location "Main gate" between 00:00 and 01:00.')
    site = api_get("/api/site")
    c1, c2, c3, c4 = st.columns([2, 1.3, 1.3, 1.6])
    with c1:
        q = st.text_input("Text search", placeholder="loitering, backpack, smoke ...")
    with c2:
        obj = st.selectbox("Object", ["(any)", "truck", "car", "van", "sedan", "vehicle", "person", "backpack", "smoke"])
    with c3:
        color = st.selectbox("Colour", ["(any)", "blue", "black", "white", "grey", "red", "silver", "dark"])
    with c4:
        where = st.selectbox("Location", ["(any)"] + [l["name"] for l in site["locations"]])
    window = st.slider("Time window", value=(time(0, 0), time(23, 59)), format="HH:mm", step=pd.Timedelta(minutes=15).to_pytimedelta())
    only_alerts = st.toggle("Only frames that raised an alert")
    params = {
        "start": datetime.combine(day, window[0]).isoformat(),
        "end": datetime.combine(day, window[1]).isoformat(),
        "with_alerts": only_alerts,
    }
    if q:
        params["q"] = q
    if obj != "(any)":
        params["object"] = obj
    if color != "(any)":
        params["color"] = color
    if where != "(any)":
        params["location"] = where
    frames = api_get(f"/api/scenarios/{run_id}/frames", **params)["frames"]
    alerts = api_get(f"/api/scenarios/{run_id}/alerts")["alerts"]
    by_frame: dict[int, list] = {}
    for alert in alerts:
        by_frame.setdefault(alert["frame_id"], []).append(alert)
    st.markdown(f"**{len(frames)}** frame(s) match.")
    for frame in frames:
        frame_card(frame, by_frame.get(frame["frame_id"]), show_alerts=True)

# ---------------------------------------------------------------------------
with tab_alerts:
    alerts = api_get(f"/api/scenarios/{run_id}/alerts")["alerts"]
    if alerts:
        frame = pd.DataFrame(alerts)
        frame["ts"] = pd.to_datetime(frame["ts"])
        frame["rule"] = frame["rule_key"].str.replace("_", " ")
        present = [sev for sev in SEVERITY_ORDER if sev in set(frame["severity"])]
        chart = (
            alt.Chart(frame)
            .mark_circle(size=150, opacity=1, stroke="#0E1116", strokeWidth=2)
            .encode(
                x=alt.X("ts:T", title="Time of day", axis=alt.Axis(format="%H:%M", tickCount=12)),
                y=alt.Y("rule:N", title=None, sort=alt.EncodingSortField("ts", op="min")),
                color=alt.Color(
                    "severity:N", title="Severity",
                    scale=alt.Scale(domain=present, range=[SEVERITY_COLORS[sev] for sev in present]),
                    legend=alt.Legend(orient="top", direction="horizontal"),
                ),
                tooltip=[alt.Tooltip("time:N", title="Time"), alt.Tooltip("severity:N", title="Severity"),
                         alt.Tooltip("message:N", title="Alert"),
                         alt.Tooltip("recommendation:N", title="Recommended")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, use_container_width=True)
    a, b = st.columns(2)
    with a:
        min_sev = st.selectbox("Minimum severity", ["(any)", "low", "medium", "high", "critical"])
    with b:
        category = st.selectbox("Category", ["(any)", "security", "safety"])
    params = {}
    if min_sev != "(any)":
        params["severity"] = min_sev
    if category != "(any)":
        params["category"] = category
    for alert in api_get(f"/api/scenarios/{run_id}/alerts", **params)["alerts"]:
        alert_card(alert)

# ---------------------------------------------------------------------------
with tab_actions:
    st.caption(
        "Audit log of every proposed response: who or what decided it, and the command the dispatch "
        "adapter sent. Commands are simulated; a live adapter would send the same payloads."
    )
    actions = api_get(f"/api/scenarios/{run_id}/actions")["actions"]
    if actions:
        counts = pd.Series([a["status"] for a in actions]).value_counts()
        kpi_row(
            [
                ("Proposed", len(actions), "across all alerts"),
                ("Ran automatically", sum(1 for a in actions if a["status"] == "executed" and not a["requires_approval"]),
                 "safety and passive capture"),
                ("Approved", sum(1 for a in actions if a["status"] == "executed" and a["requires_approval"]),
                 "dispatched after a decision"),
                ("Waiting", int(counts.get("pending", 0)), "need an operator"),
                ("Rejected", int(counts.get("rejected", 0)), "not sent"),
            ]
        )
        st.write("")
        def dispatched(action: dict) -> str:
            command = action.get("command") or {}
            result = action.get("result") or {}
            if not command:
                return ""
            name = command.get("command") or f"{command.get('channel', 'message')} message"
            bits = [name]
            if "duration_s" in command:
                bits.append(f"{command['duration_s']} s")
            if "eta_s" in result:
                bits.append(f"ETA {result['eta_s']} s")
            bits.append(result.get("ack", ""))
            return " · ".join(b for b in bits if b)

        STATUS_TEXT = {"pending": "Waiting", "executed": "Done", "rejected": "Rejected"}
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": a["time"],
                        "Action": a["title"],
                        "Status": STATUS_TEXT.get(a["status"], a["status"]),
                        "Decided by": a["decided_by"] or ("awaiting operator" if a["status"] == "pending" else ""),
                        "Dispatched (simulated)": dispatched(a),
                    }
                    for a in actions
                ]
            ),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Time": st.column_config.TextColumn(width=60),
                "Action": st.column_config.TextColumn(width=330),
                "Status": st.column_config.TextColumn(width=85),
                "Decided by": st.column_config.TextColumn(width=180),
                "Dispatched (simulated)": st.column_config.TextColumn(width=280),
            },
        )
    else:
        st.caption("No actions in this run yet.")

# ---------------------------------------------------------------------------
with tab_memory:
    st.caption(
        "What the agent remembers across the whole run. Vehicles are matched by description "
        "(colour, make, model); a visit starts when a vehicle appears or returns after leaving."
    )
    memory = api_get(f"/api/scenarios/{run_id}/entities")["entities"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Entity": e["label"],
                    "Type": e["category"],
                    "Sightings": e["sightings"],
                    "Visits": e["visits"] or "",
                    "Visit times": ", ".join(e["visit_times"]),
                    "First seen": e["first_seen"][11:16],
                    "Last seen": e["last_seen"][11:16],
                    "Locations": ", ".join(e["locations"]),
                    "Key": e["entity_key"],
                }
                for e in memory
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
with tab_brief:
    summary = run.get("summary_data") or {}
    if summary:
        hero("Day brief", summary.get("one_sentence", ""), f"Written by {summary.get('provider', 'deterministic')}")
        if summary.get("overview") and summary.get("overview") != summary.get("one_sentence"):
            st.write(summary["overview"])
        cols = st.columns(2)
        with cols[0]:
            st.subheader("Key events")
            for item in summary.get("key_events", []):
                st.markdown(f"- {item}")
        with cols[1]:
            if summary.get("patterns"):
                st.subheader("Patterns")
                for item in summary["patterns"]:
                    st.markdown(f"- {item}")
            st.subheader("Recommendations")
            for item in summary.get("recommendations", []):
                st.markdown(f"- {item}")
    else:
        st.info("No brief yet for this run.")
    if st.button("Regenerate the brief", help="Uses the LLM when configured, rules otherwise"):
        with st.spinner("Writing the brief from the index..."):
            api_post(f"/api/scenarios/{run_id}/summary")
        st.rerun()
