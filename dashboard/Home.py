"""Dashboard entry point: navigation, theme and AI status.

    streamlit run dashboard/Home.py

Every view is a thin client of the API. Numbers on screen come from stored
rows; nothing here invents demo data.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

from lib import ai_status, inject_css  # noqa: E402

inject_css()

pages = {
    "": [
        st.Page("views/overview.py", title="Command center", icon=":material/space_dashboard:", default=True),
        st.Page("views/assistant.py", title="Ask the agent", icon=":material/forum:"),
    ],
    "Property patrol": [
        st.Page("views/live_patrol.py", title="Live patrol feed", icon=":material/radar:"),
        st.Page("views/patrol_index.py", title="Patrol index and alerts", icon=":material/manage_search:"),
    ],
    "Real drone video": [
        st.Page("views/video_intel.py", title="Video intelligence", icon=":material/auto_awesome:"),
        st.Page("views/video_explorer.py", title="Frame explorer", icon=":material/movie:"),
        st.Page("views/video_events.py", title="Rule events", icon=":material/notifications_active:"),
        st.Page("views/telemetry.py", title="Telemetry", icon=":material/flight:"),
    ],
}

with st.sidebar:
    status = ai_status()
    if status.get("llm_enabled"):
        st.success(f"AI online: {status.get('agent_model')}", icon=":material/bolt:")
    else:
        st.warning("AI offline: deterministic mode", icon=":material/bolt:")
    st.caption("Alerts always come from deterministic rules. The model describes, links and recommends.")

st.navigation(pages).run()
