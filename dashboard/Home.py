"""Dashboard entry point: navigation, theme and AI status.

    streamlit run dashboard/Home.py

Every view is a thin client of the API. Numbers on screen come from stored
rows; nothing here invents demo data.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

from lib import ai_status, ai_status_box, inject_css  # noqa: E402

inject_css()

pages = {
    "": [
        st.Page("views/overview.py", title="Command center", icon=":material/space_dashboard:", default=True),
        st.Page("views/assistant.py", title="Ask the agent", icon=":material/forum:"),
        st.Page("views/evaluation.py", title="Evaluation", icon=":material/fact_check:"),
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
    ai_status_box(ai_status())
    st.caption("Rules raise every alert. The model describes, links and recommends; an operator approves actions.")

st.navigation(pages).run()
