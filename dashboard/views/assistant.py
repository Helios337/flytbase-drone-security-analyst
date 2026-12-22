"""Ask the agent: multi-turn questions over both indexed sources, with citations."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from lib import ai_status, api_post, page_header

status = ai_status()
page_header(
    "Ask the agent",
    status["agent_model"] if status.get("llm_enabled") else "Rule-based answers (no model key)",
    "Ask about the patrol day or the drone video. The agent calls tools over the index, remembers the "
    "conversation and cites the frames it used. It can read alerts and actions but cannot change them.",
)

state = st.session_state
state.setdefault("agent_chat", [])
state.setdefault("agent_pending", None)

SUGGESTIONS = {
    "Patrol day": [
        "Show all truck events.",
        "Was anyone loitering at the main gate around midnight?",
        "Did the blue F150 visit more than once?",
        "Is the person at 02:31 likely the one who climbed the fence?",
        "What should I do first today?",
    ],
    "Real video": [
        "Summarise the drone video in one sentence.",
        "What happened between 100 and 115 seconds?",
    ],
}


def _pick(key: str) -> None:
    state["agent_pending"] = state[key]
    state[key] = None


scope_label = st.segmented_control(
    "Source", ["Auto", "Patrol day", "Real video"], default="Auto",
    help="Auto lets the agent pick the source from your question.",
)
scope = {"Patrol day": "patrol", "Real video": "video"}.get(scope_label or "Auto")
for group, questions in SUGGESTIONS.items():
    st.pills(f"Try a question: {group.lower()}", questions, selection_mode="single", key=f"sugg-{group}",
             on_change=_pick, args=(f"sugg-{group}",))
picked = state.pop("agent_pending", None)
state["agent_pending"] = None

for turn in state["agent_chat"]:
    with st.chat_message(turn["role"], avatar=":material/person:" if turn["role"] == "user" else ":material/radar:"):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            meta = turn.get("meta", {})
            if meta.get("citations"):
                with st.expander(f"{len(meta['citations'])} citation(s)"):
                    for citation in meta["citations"]:
                        st.markdown(f"- {citation}")
            st.caption(f"Answered by {meta.get('provider', '')} · tools used: {', '.join(dict.fromkeys(meta.get('tools', []))) or 'none'}")

question = st.chat_input("Ask about the patrol day or the drone video...") or picked
if question:
    history = [{"role": t["role"], "content": t["content"]} for t in state["agent_chat"]][-12:]
    state["agent_chat"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/radar:"), st.spinner("Calling tools over the index..."):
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
