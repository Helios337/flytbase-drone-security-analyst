"""Shared helpers for the Streamlit dashboard.

The dashboard is a thin client: every number it shows comes from the API, which
reads PostgreSQL. It never invents counts or demo rows.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import streamlit as st

from app.config import Settings, get_settings


@lru_cache(maxsize=1)
def settings() -> Settings:
    return get_settings()


def api_url(path: str) -> str:
    return settings().api_base_url.rstrip("/") + path


def api_get(path: str, **params: Any) -> Any:
    response = httpx.get(api_url(path), params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None, **params: Any) -> Any:
    response = httpx.post(api_url(path), json=payload, params=params, timeout=120)
    response.raise_for_status()
    return response.json()


def api_available() -> tuple[bool, str]:
    try:
        api_get("/api/ready")
        return True, ""
    except Exception as exc:  # noqa: BLE001 - the UI must explain the failure, not crash
        return False, str(exc)


def videos_or_warn() -> list[dict[str, Any]]:
    try:
        return api_get("/api/videos")["videos"]
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Cannot reach the API. Start it with "
            "`uvicorn app.main:app --port 8000` and reload this page.\n\n"
            f"Error: {exc}"
        )
        st.stop()
        return []


def pick_video(videos: list[dict[str, Any]]) -> str:
    if not videos:
        st.warning("No video is registered yet. Run the register step first.")
        st.stop()
    labels = {v["video_id"]: video_label(v) for v in videos}
    return st.selectbox("Video", list(labels), index=0, format_func=labels.get)


def hhmmss(seconds: float | None) -> str:
    if seconds is None:
        return "unavailable"
    total = round(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


@st.cache_data(max_entries=128, show_spinner=False)
def api_image(path: str) -> bytes:
    """Fetch an immutable JPEG from the API. The browser may not be able to reach the API itself."""
    response = httpx.get(api_url(path), timeout=60)
    response.raise_for_status()
    return response.content


def data_uri(jpeg: bytes) -> str:
    """Inline image for st.image.

    Streamlit otherwise serves images from the memory of one process, and on Vercel the
    browser's follow-up request can reach another instance that does not have them.
    """
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def read_frame(video_id: str, frame_index: int) -> np.ndarray | None:
    """Fetch the original frame as a JPEG from the API. Frames are never stored in the DB."""
    try:
        jpeg = api_image(f"/api/videos/{video_id}/frames/{frame_index}/image")
    except httpx.HTTPStatusError:
        return None
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


CLASS_COLORS = {
    "car": (0, 200, 255),
    "van": (0, 160, 255),
    "truck": (0, 120, 255),
    "bus": (0, 80, 255),
    "motor": (0, 255, 200),
    "tricycle": (0, 255, 140),
    "awning-tricycle": (0, 255, 100),
    "pedestrian": (255, 80, 80),
    "people": (255, 120, 120),
    "bicycle": (255, 200, 0),
}
DEFAULT_COLOR = (200, 200, 200)


def draw_overlay(image: np.ndarray, boxes: list[dict[str, Any]]) -> bytes:
    """Draw stored boxes on the source frame, as a JPEG. Labels come from the database rows."""
    canvas = image.copy()
    for item in boxes:
        bbox = item["bbox"]
        color = CLASS_COLORS.get(item["class_name"], DEFAULT_COLOR)
        x1, y1, x2, y2 = (int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"]))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{item['class_name']} {item['confidence']:.2f}"
        if "track_id" in item:
            label = f"#{item['track_id']} {label}"
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(canvas, (x1, y1 - height - 6), (x1 + width + 4, y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


# ---------------------------------------------------------------------------
# Presentation helpers shared by every view.
#
# One graphite console: neutral surfaces, one signal blue for interaction, and the
# status colours reserved for severity. Severity always pairs a colour mark with a
# written label, so it never relies on colour alone.
# ---------------------------------------------------------------------------
INK = {
    "bg": "#0E1116", "panel": "#161B22", "inset": "#11151B", "line": "#262D37",
    "text": "#E6EAF0", "text2": "#A7B0BD", "text3": "#7F8A99", "accent": "#5B9BF8",
}
SEVERITY_COLORS = {
    "critical": "#DC3C3D",
    "high": "#F18A59",
    "medium": "#FBB315",
    "low": "#0AAC23",
    "info": "#7F8A99",
    "none": "#7F8A99",
}
SEVERITY_ORDER = ["critical", "high", "medium", "low", "info"]
SEVERITY_ICONS = {
    "critical": ":material/error:", "high": ":material/warning:", "medium": ":material/info:",
    "low": ":material/check_circle:", "info": ":material/info:",
}

_CSS = """
<style>
.block-container {padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1320px;}
h1 {letter-spacing: -0.02em;}
h2, h3 {letter-spacing: -0.01em;}
/* The accent is light, so primary buttons carry dark text (6.7:1). */
[data-testid="stBaseButton-primary"], button[kind="primary"] {color: #0E1116 !important; font-weight: 600;}
[data-testid="stBaseButton-primary"] p {color: #0E1116 !important;}
[data-testid="stCaptionContainer"], .stCaption {color: #A7B0BD;}

.page-head {display: flex; justify-content: space-between; align-items: baseline; gap: .5rem 2rem;
  flex-wrap: wrap; margin: 0 0 1.1rem;}
.page-head .title {font-size: 1.9rem; font-weight: 600; letter-spacing: -0.02em; color: #E6EAF0;
  line-height: 1.2;}
.page-head .scope {color: #A7B0BD; font-size: .92rem;}
.page-intro {color: #A7B0BD; font-size: .95rem; max-width: 78ch; margin: -.35rem 0 1.4rem;}

.brief {font-size: 1.2rem; line-height: 1.5; font-weight: 500; color: #E6EAF0; max-width: 72ch;
  margin: 0 0 .35rem;}
.brief-meta {color: #7F8A99; font-size: .85rem; margin: 0 0 1.3rem;}

/* Hairlines come from each cell's right and bottom shadow, clipped at the frame, so an odd
   last row leaves plain panel instead of a grey hole. */
.stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  background: #161B22; border: 1px solid #262D37; border-radius: 10px; overflow: hidden;
  margin: 0 0 1.6rem;}
.stat {padding: 12px 16px 13px; box-shadow: 1px 0 0 #262D37, 0 1px 0 #262D37;}
.stat .label {color: #A7B0BD; font-size: .84rem;}
.stat .value {color: #E6EAF0; font-size: 1.65rem; font-weight: 600; line-height: 1.25;
  font-variant-numeric: tabular-nums; margin-top: 2px;}
.stat .hint {color: #7F8A99; font-size: .78rem; margin-top: 1px;}

.sev {display: inline-flex; align-items: center; gap: 6px; font-size: .8rem; font-weight: 600;
  color: #E6EAF0; white-space: nowrap;}
.sev i {width: 8px; height: 8px; border-radius: 2px; background: var(--sev); display: inline-block;}
.tag {display: inline-block; padding: 1px 7px; border-radius: 6px; font-size: .76rem;
  background: #11151B; border: 1px solid #262D37; color: #A7B0BD; margin-right: 4px;}
.meta {color: #7F8A99; font-size: .8rem; font-variant-numeric: tabular-nums;}

.alert {background: #161B22; border: 1px solid #262D37; border-left: 3px solid var(--sev);
  border-radius: 8px; padding: 12px 14px; margin-bottom: 10px;}
.alert .head {display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap;}
.alert .msg {color: #E6EAF0; font-weight: 600; margin-top: 4px; line-height: 1.4;}
.alert .why {color: #A7B0BD; font-size: .86rem; margin-top: 4px; line-height: 1.45;}
.alert .rec {color: #E6EAF0; font-size: .86rem; margin-top: 6px; line-height: 1.45;}
.alert .rec b, .q-why b {color: #A7B0BD; font-weight: 600;}

.acts {margin: 9px 0 6px; display: flex; gap: 6px; flex-wrap: wrap;}
.act {display: inline-flex; align-items: center; gap: 6px; padding: 2px 8px; border-radius: 6px;
  font-size: .78rem; border: 1px solid #262D37; background: #11151B; color: #A7B0BD;}
.act .ok {color: #0AAC23; font-weight: 700;}
.act .wait {width: 7px; height: 7px; border-radius: 50%; background: #FBB315; display: inline-block;}
.act em {font-style: normal; color: #7F8A99;}
.act.no {color: #7F8A99; text-decoration: line-through;}

.q-head {display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap;}
.q-head .msg {color: #E6EAF0; font-weight: 600;}
.q-why {color: #A7B0BD; font-size: .84rem; margin: 3px 0 2px; line-height: 1.45;}
.q-act {color: #E6EAF0; font-size: .92rem; line-height: 1.35;}
/* In a wrapping action row the text shrinks first; buttons only drop below it on narrow screens. */
[data-testid="stElementContainer"]:has(.q-act) {flex: 1 1 180px !important; min-width: 0 !important;}

.frame {background: #161B22; border: 1px solid #262D37; border-radius: 8px; padding: 11px 14px;
  margin-bottom: 8px;}
.frame.flag {border-left: 3px solid var(--sev);}
.frame .seen, .frame .logged {display: grid; grid-template-columns: 3.6rem 1fr; gap: 8px;
  margin-top: 4px; line-height: 1.45;}
.frame .seen {color: #A7B0BD; font-size: .9rem;}
.frame .logged {color: #E6EAF0; font-size: .92rem;}
.frame .k {color: #7F8A99; font-size: .76rem; padding-top: 2px;}

.ai-status {display: flex; gap: 9px; align-items: flex-start; padding: 10px 12px; border-radius: 8px;
  border: 1px solid #262D37; background: #161B22; font-size: .86rem; color: #E6EAF0; line-height: 1.35;}
.ai-status i {width: 8px; height: 8px; border-radius: 50%; margin-top: 6px; flex: none;}
.ai-status span {color: #7F8A99; font-size: .78rem; display: block;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _esc(value: Any) -> str:
    import html

    return html.escape("" if value is None else str(value))


def pill(severity: str) -> str:
    """Severity as a colour mark plus its written name."""
    color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["info"])
    return f'<span class="sev" style="--sev:{color}"><i></i>{_esc(severity.capitalize())}</span>'


def tag(text: str) -> str:
    return f'<span class="tag">{_esc(text)}</span>'


def page_header(title: str, scope: str = "", intro: str = "") -> None:
    """Page title with its scope on the same line, and an optional one-line explanation."""
    st.markdown(
        f'<div class="page-head"><div class="title">{_esc(title)}</div>'
        + (f'<div class="scope">{_esc(scope)}</div>' if scope else "")
        + "</div>"
        + (f'<div class="page-intro">{_esc(intro)}</div>' if intro else ""),
        unsafe_allow_html=True,
    )


def hero(context: str, headline: str, sub: str = "") -> None:
    """A headline sentence with where it came from underneath."""
    meta = " · ".join(part for part in (context, sub) if part)
    st.markdown(
        f'<div class="brief">{_esc(headline)}</div>'
        + (f'<div class="brief-meta">{_esc(meta)}</div>' if meta else ""),
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple[str, Any, str]]) -> None:
    """One strip of figures that wraps on narrow screens instead of squeezing."""
    cells = "".join(
        f'<div class="stat"><div class="label">{_esc(label)}</div>'
        f'<div class="value">{_esc(value)}</div><div class="hint">{_esc(hint)}</div></div>'
        for label, value, hint in items
    )
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def _place(alert: dict[str, Any]) -> str:
    return alert.get("location_name") or (alert.get("location") or "").replace("_", " ").capitalize()


def alert_card(alert: dict[str, Any], *, show_recommendation: bool = True) -> None:
    severity = alert.get("severity", "info")
    color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["info"])
    when = alert.get("time") or alert.get("when") or ""
    rule = (alert.get("rule_key") or "").replace("_", " ")
    meta = " · ".join(bit for bit in (when, _place(alert), f"{rule} rule" if rule else "") if bit)
    html = (
        f'<div class="alert" style="--sev:{color}"><div class="head">{pill(severity)}'
        f'<span class="meta">{_esc(meta)}</span></div>'
        f'<div class="msg">{_esc(alert.get("message") or alert.get("headline"))}</div>'
        + (f'<div class="why">{_esc(alert.get("reason"))}</div>' if alert.get("reason") else "")
        + (
            f'<div class="rec"><b>Recommended:</b> {_esc(alert.get("recommendation"))}</div>'
            if show_recommendation and alert.get("recommendation")
            else ""
        )
        + action_chips(alert.get("actions") or [])
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def action_chips(actions: list[dict[str, Any]]) -> str:
    """One chip per response action: done (automatic or approved), waiting, or rejected."""
    if not actions:
        return ""
    chips = []
    for action in actions:
        title = _esc(action["title"])
        if action["status"] == "executed":
            who = "automatic" if not action["requires_approval"] else "approved"
            chips.append(f'<span class="act"><b class="ok">✓</b>{title} <em>{who}</em></span>')
        elif action["status"] == "pending":
            chips.append(f'<span class="act"><i class="wait"></i>{title} <em>waiting</em></span>')
        else:
            chips.append(f'<span class="act no">{title}</span>')
    return '<div class="acts">' + "".join(chips) + "</div>"


def _dispatch_summary(action: dict[str, Any]) -> str:
    command = action.get("command") or {}
    result = action.get("result") or {}
    name = command.get("command") or f"{command.get('channel', 'message')} message"
    eta = f", ETA {result['eta_s']} s" if "eta_s" in result else ""
    return f"{name}{eta} (simulated)"


def _decide(run_id: str, action_id: int, decision: str, title: str) -> None:
    try:
        action = api_post(
            f"/api/scenarios/{run_id}/actions/{action_id}/decision",
            {"decision": decision, "operator": "dashboard operator"},
        )
    except httpx.HTTPStatusError as exc:
        st.toast(f"Not sent: {exc.response.json().get('detail', exc)}", icon=":material/block:")
        return
    if decision == "approve":
        st.toast(f"Sent: {title}. {_dispatch_summary(action)}", icon=":material/flight_takeoff:")
    else:
        st.toast(f"Rejected: {title}", icon=":material/do_not_disturb_on:")


def approval_queue(run_id: str, *, key: str, max_alerts: int | None = None) -> int:
    """Alerts with actions still waiting, most severe first: what happened, why, and the decision."""
    alerts = api_get(f"/api/scenarios/{run_id}/alerts")["alerts"]
    order = {name: i for i, name in enumerate(SEVERITY_ORDER)}
    waiting = [a for a in alerts if any(x["status"] == "pending" for x in a.get("actions") or [])]
    waiting.sort(key=lambda a: (order.get(a["severity"], 9), a["ts"]))
    total = sum(1 for a in waiting for x in a["actions"] if x["status"] == "pending")
    if not waiting:
        st.caption("Nothing is waiting. Every proposed action was decided or ran automatically.")
        return 0
    for alert in waiting[:max_alerts] if max_alerts else waiting:
        with st.container(border=True):
            meta = " · ".join(bit for bit in (alert["time"], _place(alert)) if bit)
            st.markdown(
                f'<div class="q-head">{pill(alert["severity"])}<span class="meta">{_esc(meta)}</span></div>'
                f'<div class="q-head"><span class="msg">{_esc(alert["message"])}</span></div>'
                + (f'<div class="q-why">{_esc(alert["reason"])}</div>' if alert.get("reason") else "")
                + action_chips([x for x in alert["actions"] if x["status"] != "pending"]),
                unsafe_allow_html=True,
            )
            for action in alert["actions"]:
                if action["status"] != "pending":
                    continue
                # A wrapping row: buttons sit beside the action on wide screens and drop under it,
                # still side by side, on a phone.
                row = st.container(horizontal=True, vertical_alignment="center", gap="small")
                with row:
                    st.markdown(f'<div class="q-act">{_esc(action["title"])}</div>', unsafe_allow_html=True,
                                width="stretch")
                    st.button(
                        "Approve", key=f"{key}-ok-{action['action_id']}", type="primary", width="content",
                        on_click=_decide, args=(run_id, action["action_id"], "approve", action["title"]),
                    )
                    st.button(
                        "Reject", key=f"{key}-no-{action['action_id']}", width="content",
                        on_click=_decide, args=(run_id, action["action_id"], "reject", action["title"]),
                    )
    return total


def frame_card(
    frame: dict[str, Any], alerts: list[dict[str, Any]] | None = None, *, show_alerts: bool = False
) -> None:
    telemetry = frame.get("telemetry") or {}
    bits = [f"Frame {frame.get('frame_no')}", frame.get("time", ""), frame.get("location_name", "")]
    if telemetry.get("battery_pct") is not None:
        bits.append(f"battery {telemetry['battery_pct']:.0f}%")
    if telemetry.get("altitude_m") is not None:
        bits.append(f"alt {telemetry['altitude_m']:.0f} m")
    if telemetry.get("wind_mps") is not None:
        bits.append(f"wind {telemetry['wind_mps']:.0f} m/s")
    if frame.get("perception_source") == "llm":
        bits.append("read by the LLM")
    worst = None
    for alert in alerts or []:
        if worst is None or SEVERITY_ORDER.index(alert["severity"]) < SEVERITY_ORDER.index(worst):
            worst = alert["severity"]
    flag = f' flag" style="--sev:{SEVERITY_COLORS[worst]}' if worst else ""
    st.markdown(
        f'<div class="frame{flag}"><div class="meta">{_esc(" · ".join(b for b in bits if b))}</div>'
        f'<div class="seen"><span class="k">Drone</span><span>{_esc(frame.get("description"))}</span></div>'
        f'<div class="logged"><span class="k">Agent</span><span>{_esc(frame.get("analysis"))}</span></div>'
        + "".join(
            f'<div class="logged"><span class="k">Alert</span><span>{pill(a["severity"])} {_esc(a["message"])}</span></div>'
            for a in (alerts or []) if show_alerts
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def video_label(video: dict[str, Any]) -> str:
    """'DJI_1002 · 6 min 30 s · 1080p' instead of an internal id."""
    name = Path(video.get("relative_source_path") or video["video_id"]).stem.replace("_1080p", "")
    seconds = round(video.get("duration_s") or 0)
    return f"{name} · {seconds // 60} min {seconds % 60} s · {video.get('height', '')}p"


def ai_status_box(status: dict[str, Any]) -> None:
    if status.get("llm_enabled"):
        dot, line, detail = "#0AAC23", "AI online", status.get("agent_model") or ""
    else:
        dot, line, detail = "#FBB315", "AI offline", "Rule-based answers only"
    st.markdown(
        f'<div class="ai-status"><i style="background:{dot}"></i><div>{_esc(line)}'
        f'<span>{_esc(detail)}</span></div></div>',
        unsafe_allow_html=True,
    )


def ai_status() -> dict[str, Any]:
    try:
        return api_get("/api/ai/status")
    except Exception:  # noqa: BLE001
        return {"llm_enabled": False}
