"""Ask the agent: multi-turn questions over both indexed sources, with citations."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from lib import ai_status, api_post

st.title("Ask the agent")
status = ai_status()
if status.get("llm_enabled"):
    st.caption(
        f"{status['agent_model']} with tool calls over the indexed patrol feed and the real video. "
        "It remembers the conversation, links observations across time and cites what it used."
    )
else:
    st.caption(
        "Deterministic mode: an intent router over the same tools. Configure an OpenRouter key for the "
        "LLM agent with multi-turn reasoning."
    )

state = st.session_state
state.setdefault("agent_chat", [])

scope_label = st.segmented_control(
    "Focus", ["Auto", "Property patrol", "Real video"], default="Auto",
    help="Auto lets the agent pick the source from your question.",
)
scope = {"Property patrol": "patrol", "Real video": "video"}.get(scope_label or "Auto")

suggestions = [
    "What objects were seen today?",
    "Show all truck events.",
    "Was anyone loitering at the main gate around midnight?",
    "Did the blue F150 visit more than once? When?",
    "Summarise the patrol day and tell me what to do first.",
    "Summarise the real drone video in one sentence.",
    "What happened in the video between 100 and 115 seconds?",
    "Is the person at 02:31 likely the one who climbed the fence?",
]
cols = st.columns(4)
picked = None
for i, text in enumerate(suggestions):
    if cols[i % 4].button(text, key=f"s{i}", use_container_width=True):
        picked = text

for turn in state["agent_chat"]:
    with st.chat_message(turn["role"], avatar="🧑" if turn["role"] == "user" else "🛰️"):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            meta = turn.get("meta", {})
            if meta.get("citations"):
                with st.expander(f"{len(meta['citations'])} citation(s)"):
                    for citation in meta["citations"]:
                        st.markdown(f"- {citation}")
            st.caption(f"{meta.get('provider', '')} · tools: {', '.join(dict.fromkeys(meta.get('tools', []))) or 'none'}")

question = st.chat_input("Ask about the patrol day or the drone video...") or picked
if question:
    history = [{"role": t["role"], "content": t["content"]} for t in state["agent_chat"]][-12:]
    state["agent_chat"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🛰️"), st.spinner("Querying the index..."):
        try:
            result = api_post("/api/agent/chat", {"message": question, "history": history, "scope": scope})
        except Exception as exc:  # noqa: BLE001
            st.error(f"The agent request failed: {exc}")
            state["agent_chat"].pop()
            st.stop()
    state["agent_chat"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "meta": {
                "citations": result.get("citations", []),
                "tools": result.get("tools_used", []),
                "provider": result.get("provider"),
            },
        }
    )
    st.rerun()

if state["agent_chat"] and st.button("Clear conversation"):
    state["agent_chat"] = []
    st.rerun()
