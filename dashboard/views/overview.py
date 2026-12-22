"""Command center: opens on what needs a decision, with the evidence beside it."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from lib import api_get, api_post, approval_queue, hero, kpi_row, page_header

try:
    runs = api_get("/api/scenarios")["runs"]
    videos = api_get("/api/videos")["videos"]
except Exception as exc:  # noqa: BLE001
    st.error(f"Cannot reach the API: {exc}")
    st.stop()

demo = next((r for r in runs if r["run_id"] == "patrol_demo_day"), runs[0] if runs else None)

# ---------------------------------------------------------------------------
# Patrol day: decisions first
# ---------------------------------------------------------------------------
if demo:
    stats = demo["stats"]
    summary = demo.get("summary_data") or {}
    day = datetime.fromisoformat(stats["start"])
    page_header(
        demo["property_name"],
        f"Patrol day {day:%-d %b %Y} · {stats['frames']} frames",
        "A docked drone patrols the yard. Rules raise an alert from what it sees; "
        "you decide what the drone and the guard do next.",
    )
    source = summary.get("provider") or "deterministic"
    hero(
        f"Day brief written by {source}" if source != "deterministic" else "Rule-based day brief",
        demo.get("summary") or "Patrol day indexed.",
    )

    actions = api_get(f"/api/scenarios/{demo['run_id']}/actions")["actions"]
    entities = api_get(f"/api/scenarios/{demo['run_id']}/entities")["entities"]
    waiting = sum(1 for a in actions if a["status"] == "pending")
    automatic = sum(1 for a in actions if a["status"] == "executed" and not a["requires_approval"])
    kpi_row(
        [
            ("Alerts", stats["alerts"], f"{stats.get('alerts_by_severity', {}).get('critical', 0)} critical"),
            ("Waiting for you", waiting, "drone and guard actions"),
            ("Ran automatically", automatic, "return to dock, recording"),
            ("Vehicles", sum(1 for e in entities if e["category"] == "vehicle"), "remembered all day"),
            ("People", sum(1 for e in entities if e["category"] == "person"), "people or groups"),
        ]
    )

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader("Needs your decision", width="content")
            if st.button("Reset decisions", icon=":material/restart_alt:", width="content",
                         help="The public demo is shared: put every decision back to waiting"):
                api_post(f"/api/scenarios/{demo['run_id']}/actions/reset")
                st.rerun()
        st.caption(
            "Return to dock and recording already ran. Flying the drone somewhere, the spotlight, the "
            "loudspeaker and calling anyone wait for you. Approved commands go to a simulated dispatch "
            "adapter: nothing flies."
        )
        approval_queue(demo["run_id"], key="cc", max_alerts=4)
        st.page_link("views/patrol_index.py", label="All alerts and the action log", icon=":material/arrow_forward:")
    with right:
        st.subheader("Agent recommendations")
        recommendations = summary.get("recommendations") or []
        if recommendations:
            st.markdown("\n".join(f"{i}. {rec}" for i, rec in enumerate(recommendations[:5], start=1)))
        else:
            st.caption("No recommendations yet.")
        patterns = summary.get("patterns") or []
        if patterns:
            st.subheader("Patterns across the day")
            st.markdown("\n".join(f"- {pattern}" for pattern in patterns[:4]))
        st.page_link("views/live_patrol.py", label="Watch the patrol live, or send your own frame",
                     icon=":material/radar:")

st.divider()

# ---------------------------------------------------------------------------
# Real drone video
# ---------------------------------------------------------------------------
if videos:
    video = videos[0]
    detail = api_get(f"/api/videos/{video['video_id']}")
    counts = detail["counts"]
    insights = api_get(f"/api/videos/{video['video_id']}/insights")
    captions = api_get(f"/api/videos/{video['video_id']}/captions", limit=500)["count"]
    st.subheader("Real drone video")
    if insights.get("available"):
        hero("AirLock+ DJI_1002 · 6 min 30 s over Austin, TX · summary by " + insights.get("model", "the model"),
             insights["one_sentence"])
    else:
        hero("AirLock+ DJI_1002 · 6 min 30 s over Austin, TX",
             "Recorded 1080p flight with synchronized telemetry, indexed frame by frame.",
             "AI captions and the video summary appear once an OpenRouter key is configured.")
    kpi_row(
        [
            ("Frames indexed", f"{counts['frames_indexed']:,}", "every source frame"),
            ("Frames analysed", f"{counts['frames_analysed']:,}", "YOLO11s at 5 fps"),
            ("Detections", f"{counts['detections']:,}", f"{counts['tracks']:,} tracks"),
            ("AI captions", captions, "vision-model keyframes"),
            ("Rule events", counts["events"], f"{counts['open_alerts']} open alerts"),
        ]
    )
    if insights.get("available"):
        brief = insights.get("brief") or {}
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Key observations**")
            st.markdown("\n".join(f"- {item}" for item in brief.get("key_observations", [])[:5]))
        with b:
            st.markdown("**Recommendations**")
            st.markdown("\n".join(f"- {item}" for item in brief.get("recommendations", [])[:5]))
    st.page_link("views/video_intel.py", label="Open video intelligence", icon=":material/arrow_forward:")

st.divider()
st.subheader("How it works")
st.caption("Rules decide alerts; the model describes, links and answers; a person approves anything that acts.")
st.graphviz_chart(
    """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.42;
  node [shape=box style="rounded,filled" fillcolor="#161B22" color="#3A4350" fontcolor="#E6EAF0"
        fontname="Instrument Sans" fontsize=12 margin="0.16,0.09" penwidth=1.2];
  edge [color="#5B6573" arrowsize=0.6 penwidth=1.1];
  feed [label="Drone feed\\nvideo or text frames\\n+ telemetry"];
  perc [label="Perception\\nYOLO11s + ByteTrack, VLM captions\\nor parser / LLM extraction"];
  mem [label="Memory\\nentities, visits, dwell time\\nrolling summaries"];
  rules [label="Rules\\nsecurity + safety\\ndeterministic, versioned"];
  alerts [label="Alerts\\nreason + recommendation" color="#F18A59"];
  resp [label="Response\\nplaybook, operator approval\\nsimulated dispatch" color="#5B9BF8"];
  db [label="PostgreSQL index\\ntime, object, colour,\\nlocation, full text"];
  agent [label="LLM agent\\ntool calls over the index\\nfollow-up questions"];
  feed -> perc -> mem -> rules -> alerts -> resp;
  perc -> db [constraint=false]; mem -> db; alerts -> db; db -> agent;
}
""",
    use_container_width=True,
)
