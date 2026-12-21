"""Command center: one screen that answers "what happened and what should I do?"."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from lib import alert_card, api_get, hero, kpi_row

st.title("Drone Security Analyst")
st.caption(
    "An agent that watches a property through a docked drone: it describes what each frame shows, "
    "remembers every vehicle and person across the day, raises alerts the moment a rule fires, and "
    "answers follow-up questions from an indexed record."
)

try:
    runs = api_get("/api/scenarios")["runs"]
    videos = api_get("/api/videos")["videos"]
except Exception as exc:  # noqa: BLE001
    st.error(f"Cannot reach the API: {exc}")
    st.stop()

demo = next((r for r in runs if r["run_id"] == "patrol_demo_day"), runs[0] if runs else None)

# ---------------------------------------------------------------------------
# Patrol day
# ---------------------------------------------------------------------------
if demo:
    summary = demo.get("summary_data") or {}
    source = summary.get("provider") or "deterministic"
    hero(
        f"Property patrol · {demo['property_name']} · {demo['name']}",
        demo.get("summary") or "Patrol day indexed.",
        f"Summary by {source}." if source != "deterministic" else "Rule-based summary (AI summary appears when a key is configured).",
    )
    stats = demo["stats"]
    by_severity = stats.get("alerts_by_severity", {})
    entities = api_get(f"/api/scenarios/{demo['run_id']}/entities")["entities"]
    kpi_row(
        [
            ("Frames indexed", stats["frames"], "text frames + telemetry"),
            ("Alerts", stats["alerts"], "raised by rules"),
            ("Critical", by_severity.get("critical", 0), "need immediate action"),
            ("Vehicles", sum(1 for e in entities if e["category"] == "vehicle"), "remembered all day"),
            ("People", sum(1 for e in entities if e["category"] == "person"), "people or groups"),
        ]
    )
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Needs attention")
        alerts = api_get(f"/api/scenarios/{demo['run_id']}/alerts", severity="high")["alerts"]
        order = {"critical": 0, "high": 1}
        for alert in sorted(alerts, key=lambda a: (order.get(a["severity"], 2), a["ts"]))[:5]:
            alert_card(alert)
        st.page_link("views/patrol_index.py", label="All alerts, the frame index and memory", icon=":material/arrow_forward:")
    with right:
        st.subheader("Agent recommendations")
        recommendations = summary.get("recommendations") or []
        if recommendations:
            for rec in recommendations[:6]:
                st.markdown(f"- {rec}")
        else:
            st.caption("No recommendations yet.")
        patterns = summary.get("patterns") or []
        if patterns:
            st.subheader("Patterns across the day")
            for pattern in patterns[:4]:
                st.markdown(f"- {pattern}")
        st.page_link("views/live_patrol.py", label="Watch the patrol live, or inject your own frame", icon=":material/radar:")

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
    if insights.get("available"):
        brief = insights.get("brief") or {}
        hero(
            "Real drone video · AirLock+ DJI_1002 · 6 min 30 s over Austin, TX",
            insights["one_sentence"],
            brief.get("security_assessment", ""),
        )
    else:
        hero(
            "Real drone video · AirLock+ DJI_1002 · 6 min 30 s over Austin, TX",
            "Recorded 1080p flight with synchronized telemetry, indexed frame by frame.",
            "AI captions and the video summary appear once an OpenRouter key is configured.",
        )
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
        st.write("")
        a, b = st.columns(2)
        with a:
            st.subheader("Key observations")
            for item in brief.get("key_observations", [])[:6]:
                st.markdown(f"- {item}")
        with b:
            st.subheader("Recommendations")
            for item in brief.get("recommendations", [])[:6]:
                st.markdown(f"- {item}")
    st.page_link("views/video_intel.py", label="Open video intelligence", icon=":material/auto_awesome:")

st.divider()
st.subheader("How it works")
st.graphviz_chart(
    """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
  node [shape=box style="rounded,filled" fillcolor="#111A2E" color="#22D3EE" fontcolor="#E2E8F0"
        fontname="Helvetica" fontsize=13 margin="0.18,0.1"];
  edge [color="#64748B" arrowsize=0.7];
  feed [label="Drone feed\\nvideo or text frames\\n+ telemetry"];
  perc [label="Perception\\nYOLO11s + ByteTrack, VLM captions\\nor text parser / LLM extraction"];
  mem [label="Context memory\\nentities, visits, dwell time\\nrolling segment summaries"];
  rules [label="Rule engine\\nsecurity + safety\\ndeterministic, versioned"];
  alerts [label="Alerts\\nreason + recommendation" color="#F97316"];
  db [label="PostgreSQL frame index\\nby time, object, colour,\\nlocation, full text" color="#A78BFA"];
  agent [label="LLM agent\\ntool calls over the index\\nsummaries, follow-up Q&A" color="#A78BFA"];
  feed -> perc -> mem -> rules -> alerts;
  perc -> db [constraint=false]; mem -> db; alerts -> db; db -> agent;
}
""",
    use_container_width=True,
)
