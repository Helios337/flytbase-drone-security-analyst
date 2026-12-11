"""Analyst assistant: natural-language questions over stored records, with citations."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from lib import api_post, videos_or_warn

st.set_page_config(page_title="Analyst assistant", layout="wide")
st.title("Analyst assistant")
st.caption(
    "Read-only retrieval over the stored index. Answers cite video ids, timestamps, frame indices "
    "and event or alert ids. The assistant cannot create or resolve alerts."
)

videos = videos_or_warn()
st.write(
    "Registered videos: "
    + ", ".join(f"`{v['video_id']}` ({v['duration_s']:.0f} s)" for v in videos)
)

examples = [
    "What events were detected?",
    "Show me the open alerts.",
    "What happened between 100 and 115 seconds?",
    "What objects were in the video?",
    "What was the drone altitude and target vehicle speed?",
    "Which rules are configured?",
]
st.caption("Examples: " + " | ".join(examples))

if "chat" not in st.session_state:
    st.session_state["chat"] = []

for turn in st.session_state["chat"]:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn.get("citations"):
            with st.expander("Citations"):
                for citation in turn["citations"]:
                    st.write(f"- {citation}")
        st.caption(f"Provider: {turn.get('provider', 'unknown')} - tools: {', '.join(turn.get('tools', [])) or 'none'}")

question = st.chat_input("Ask about the stored video, telemetry, tracks, events or alerts")
if question:
    with st.spinner("Retrieving stored records..."):
        try:
            result = api_post("/api/agent/chat", {"message": question})
        except Exception as exc:  # noqa: BLE001
            st.error(f"Assistant request failed: {exc}")
            st.stop()
    st.session_state["chat"].append(
        {
            "question": question,
            "answer": result["answer"],
            "citations": result.get("citations", []),
            "tools": result.get("tools_used", []),
            "provider": result.get("provider"),
        }
    )
    st.rerun()
