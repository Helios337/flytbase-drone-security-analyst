"""Live patrol feed: frames stream in one by one and alerts fire as they happen.

Each frame is POSTed to the API exactly as a drone would deliver it. The API
runs perception, updates the agent's memory of the run, evaluates the rules
and stores everything, so this page shows the real pipeline, not a playback
of precomputed rows. Operators can also inject their own frames to test
dynamic input and emergency scenarios.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pandas as pd
import streamlit as st

from lib import SEVERITY_ICONS, ai_status, alert_card, api_get, api_post, api_url, approval_queue, frame_card, page_header

page_header(
    "Live patrol feed",
    "Simulated frames, real pipeline",
    "Drone frames arrive as text descriptions with telemetry, the input format the brief specifies. "
    "Each frame goes through perception, memory and rules as it arrives. Play the scripted day or send your own.",
)

site = api_get("/api/site")
locations = {loc["name"]: loc["key"] for loc in site["locations"]}
AUTO_LOCATION = "Auto (from text)"
llm_on = bool(ai_status().get("llm_enabled"))

state = st.session_state
state.setdefault("live_run", None)
state.setdefault("live_frames", [])
state.setdefault("live_alerts", [])
state.setdefault("live_cursor", 0)


def new_run() -> None:
    """Forget the current session; a run is created lazily with the first frame."""
    state["live_run"] = None
    state["live_frames"] = []
    state["live_alerts"] = []
    state["live_cursor"] = 0


def ensure_run() -> str:
    if state["live_run"] is None:
        run = api_post("/api/scenarios", {"name": f"Live session {datetime.now():%Y-%m-%d %H:%M:%S}"})
        state["live_run"] = run["run_id"]
    return state["live_run"]



template = api_get("/api/scenarios/template")["frames"]


def send(description: str, location: str | None, ts: datetime, telemetry: dict | None, use_llm: bool) -> dict:
    response = httpx.post(
        api_url(f"/api/scenarios/{ensure_run()}/frames"),
        json={
            "description": description,
            "location": location,
            "ts": ts.isoformat(),
            "telemetry": telemetry,
            "use_llm": use_llm,
        },
        timeout=90,
    )
    if response.status_code != 200:
        raise RuntimeError(response.json().get("detail", response.text))
    body = response.json()
    state["live_frames"].append({**body["frame"], "_alerts": body["alerts"]})
    state["live_alerts"].extend(body["alerts"])
    return body


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------
controls = st.container(border=True)
with controls:
    c1, c2, c3, c4 = st.columns([1.6, 1.6, 2.2, 1.2], vertical_alignment="bottom")
    with c1:
        play = st.button(
            "Play the day" if state["live_cursor"] == 0 else "Resume",
            help="Stream the scripted 24-hour patrol, one frame at a time",
            type="primary", use_container_width=True, icon=":material/play_arrow:",
            disabled=state["live_cursor"] >= len(template),
        )
    with c2:
        step = st.button("Next frame", use_container_width=True, disabled=state["live_cursor"] >= len(template))
    with c3:
        delay = st.select_slider("Speed", options=[0.2, 0.5, 1.0, 1.5, 2.5], value=1.0,
                                 format_func=lambda v: f"{v:.1f} s/frame")
    with c4:
        if st.button("Reset", use_container_width=True):
            new_run()
            st.rerun()
    progress_box = st.empty()

feed_col, side_col = st.columns([3, 2], gap="large")
with feed_col:
    st.subheader("Frame feed")
    feed_box = st.empty()
with side_col:
    st.subheader("Alerts")
    alert_box = st.empty()


def render() -> None:
    if state["live_run"]:
        # Fresh from the API so action chips reflect approvals made since the last frame.
        state["live_alerts"] = api_get(f"/api/scenarios/{state['live_run']}/alerts")["alerts"]
    progress_box.caption(
        f"Run `{state['live_run'] or 'not started'}` · {state['live_cursor']}/{len(template)} scripted frames sent · "
        f"{len(state['live_alerts'])} alerts · perception: "
        f"{'LLM for injected frames, parser for the script' if llm_on else 'deterministic parser'}"
    )
    # Fixed height only once there is something to scroll, so an empty feed does not push the form away.
    height = 640 if state["live_frames"] else "content"
    with feed_box.container(height=height, border=False):
        if not state["live_frames"]:
            st.caption("Nothing sent yet. Play the scripted day, or send your own frame below.")
        for frame in reversed(state["live_frames"][-60:]):
            frame_card(frame, frame.get("_alerts"))
    with alert_box.container(height=height, border=False):
        if not state["live_alerts"]:
            st.caption("No alerts yet. Quiet frames stay quiet.")
        for alert in reversed(state["live_alerts"]):
            alert_card(alert)


def announce(alerts: list[dict]) -> None:
    """Toast each new alert, and any action that ran on its own (return to dock, recording)."""
    for alert in alerts:
        st.toast(f"{alert['time']} · {alert['message']}", icon=SEVERITY_ICONS.get(alert["severity"], ":material/warning:"))
        for action in alert.get("actions") or []:
            if action["status"] == "executed" and not action["requires_approval"] and \
                    action["action_type"] == "return_to_dock":
                st.toast(f"Safety action ran automatically: {action['title']}", icon=":material/flight_land:")


def play_from_cursor(limit: int | None = None) -> None:
    sent = 0
    while state["live_cursor"] < len(template) and (limit is None or sent < limit):
        item = template[state["live_cursor"]]
        try:
            body = send(item["description"], item["location"], datetime.fromisoformat(item["ts"]),
                        item["telemetry"], use_llm=False)
        except RuntimeError as exc:
            st.error(str(exc))
            break
        state["live_cursor"] += 1
        sent += 1
        announce(body["alerts"])
        render()
        if limit is None:
            time.sleep(delay)


render()
if play:
    play_from_cursor()
elif step:
    play_from_cursor(limit=1)

# ---------------------------------------------------------------------------
# Inject a frame
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Inject a frame")
st.caption(
    "Test dynamic input and emergencies. Free text works: "
    + ("the LLM extracts objects, actions and attributes, with the parser as fallback." if llm_on
       else "the deterministic parser extracts objects, actions and attributes.")
)
presets = {
    "(write your own)": ("", AUTO_LOCATION, None),
    "Intruder with crowbar at the warehouse at 23:40": (
        "Masked person with a crowbar forcing the warehouse side door", "Warehouse", "23:40"),
    "Same pickup returns a third time": ("Blue Ford F150 pickup entering through the main gate", "Main gate", None),
    "Fire at the loading dock": ("Flames and thick black smoke coming from a pallet stack", "Loading dock", None),
    "Drone battery critical": ("Parking lot quiet, no vehicles moving", "Parking lot", None),
    "Car idling outside the gate at night": (
        "Silver Hyundai Creta idling outside the main gate with headlights off", "Main gate", "23:50"),
}
last_ts = (
    datetime.fromisoformat(state["live_frames"][-1]["ts"]) if state["live_frames"] else datetime(2026, 12, 21, 8, 0)
)
choice = st.selectbox("Scenario", list(presets))
text, place, clock = presets[choice]
with st.form("inject", border=True, enter_to_submit=False):
    description = st.text_area("Frame description", value=text, placeholder="e.g. Two people in hi-vis jackets climbing the north fence")
    a, b, c, d = st.columns([1.4, 1, 1, 1])
    with a:
        options = [AUTO_LOCATION, *locations]
        where = st.selectbox(
            "Location", options, index=options.index(place) if place in options else 0,
            help="Auto reads the place from the description (\"at the garage\"), falling back to the main gate.",
        )
    with b:
        default_time = (
            datetime.combine(last_ts.date(), datetime.strptime(clock, "%H:%M").time()) if clock
            else last_ts + timedelta(minutes=5)
        )
        if default_time < last_ts:
            default_time = last_ts + timedelta(minutes=5)
        when = st.time_input("Time", value=default_time.time(), step=60)
    with c:
        battery = st.number_input("Battery %", 0, 100, 12 if "battery" in choice.lower() else 80)
    with d:
        wind = st.number_input("Wind m/s", 0.0, 30.0, 4.0)
    use_llm = st.toggle("Use the LLM for perception", value=llm_on, disabled=not llm_on)
    submitted = st.form_submit_button("Send frame to the agent", type="primary")
if submitted:
    if not description.strip():
        st.warning("Write a frame description first.")
    else:
        ts = datetime.combine(last_ts.date(), when)
        if ts < last_ts:
            ts += timedelta(days=1)
        try:
            body = send(description, locations.get(where), ts, {"battery_pct": float(battery), "wind_mps": float(wind)}, use_llm)
            announce(body["alerts"])
            st.success("Logged: " + " ".join(body["logs"]) if body["logs"] else "Frame stored: nothing detected.")
            render()
        except RuntimeError as exc:
            st.error(f"Rejected: {exc}")

# ---------------------------------------------------------------------------
# Approval queue
# ---------------------------------------------------------------------------
if state["live_run"] and state["live_alerts"]:
    st.divider()
    st.subheader("Approval queue")
    st.caption(
        "Actions proposed for this session's alerts. Return to dock and recording already ran; the rest "
        "wait for you. Approved commands go through the mock dispatch adapter."
    )
    approval_queue(state["live_run"], key="live")

# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
if state["live_frames"] and state["live_run"]:
    st.divider()
    st.subheader("Agent memory for this run")
    memory = api_get(f"/api/scenarios/{state['live_run']}/entities")["entities"]
    if memory:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "entity": e["label"],
                        "type": e["category"],
                        "sightings": e["sightings"],
                        "visits": e["visits"] or "",
                        "visit times": ", ".join(e["visit_times"]),
                        "first seen": e["first_seen"][11:16],
                        "last seen": e["last_seen"][11:16],
                        "locations": ", ".join(e["locations"]),
                    }
                    for e in memory
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
