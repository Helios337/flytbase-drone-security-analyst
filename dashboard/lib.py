"""Shared helpers for the Streamlit dashboard.

The dashboard is a thin client: every number it shows comes from the API, which
reads PostgreSQL. It never invents counts or demo rows.
"""

from __future__ import annotations

from functools import lru_cache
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
    ids = [v["video_id"] for v in videos]
    return st.selectbox("Video", ids, index=0)


def hhmmss(seconds: float | None) -> str:
    if seconds is None:
        return "unavailable"
    total = int(round(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def read_frame(video_id: str, frame_index: int) -> np.ndarray | None:
    """Fetch the original frame as a JPEG from the API. Frames are never stored in the DB."""
    response = httpx.get(
        api_url(f"/api/videos/{video_id}/frames/{frame_index}/image"), timeout=60
    )
    if response.status_code != 200:
        return None
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    return image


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


def draw_overlay(image: np.ndarray, boxes: list[dict[str, Any]]) -> np.ndarray:
    """Draw stored boxes on the source frame. Labels come from the database rows."""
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
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Presentation helpers shared by every view.
# ---------------------------------------------------------------------------
SEVERITY_COLORS = {
    "critical": "#EF4444",
    "high": "#F97316",
    "medium": "#EAB308",
    "low": "#22C55E",
    "info": "#64748B",
    "none": "#64748B",
}
SEVERITY_ICONS = {"critical": "🚨", "high": "⚠️", "medium": "🔶", "low": "🟢", "info": "ℹ️"}

_CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1 {font-weight: 800; letter-spacing: -0.02em;}
.hero {background: linear-gradient(135deg, #0F2A44 0%, #111A2E 60%, #1B1340 100%);
  border: 1px solid #1F2A44; border-radius: 16px; padding: 22px 26px; margin-bottom: 18px;}
.hero .eyebrow {color: #22D3EE; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase;}
.hero .headline {font-size: 1.25rem; font-weight: 650; color: #F1F5F9; margin-top: 6px; line-height: 1.45;}
.hero .sub {color: #94A3B8; font-size: 0.88rem; margin-top: 8px;}
.kpi {background: #111A2E; border: 1px solid #1F2A44; border-radius: 14px; padding: 14px 16px;}
.kpi .label {color: #94A3B8; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.08em;}
.kpi .value {color: #F8FAFC; font-size: 1.7rem; font-weight: 750; margin-top: 2px;}
.kpi .hint {color: #64748B; font-size: 0.76rem;}
.card {background: #111A2E; border: 1px solid #1F2A44; border-radius: 14px; padding: 14px 16px;
  margin-bottom: 10px;}
.alert-card {border-left: 4px solid var(--sev); background: #111A2E; border-radius: 10px;
  padding: 12px 14px; margin-bottom: 10px; border-top: 1px solid #1F2A44;
  border-right: 1px solid #1F2A44; border-bottom: 1px solid #1F2A44;}
.alert-card .top {display: flex; gap: 8px; align-items: center; flex-wrap: wrap;}
.alert-card .msg {color: #F1F5F9; font-weight: 600; margin-top: 4px;}
.alert-card .why {color: #94A3B8; font-size: 0.84rem; margin-top: 4px;}
.alert-card .rec {color: #A5F3FC; font-size: 0.84rem; margin-top: 6px;}
.pill {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.72rem;
  font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #0B1220;}
.tag {display: inline-block; padding: 1px 8px; border-radius: 6px; font-size: 0.74rem;
  background: #1E293B; color: #CBD5E1; margin-right: 4px;}
.frame-card {background: #0E1628; border: 1px solid #1F2A44; border-radius: 12px; padding: 12px 14px;
  margin-bottom: 8px;}
.frame-card .meta {color: #64748B; font-size: 0.76rem;}
.frame-card .raw {color: #CBD5E1; font-size: 0.9rem; margin-top: 4px;}
.frame-card .analysis {color: #F1F5F9; font-size: 0.92rem; margin-top: 6px;}
.muted {color: #94A3B8;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _esc(value: Any) -> str:
    import html

    return html.escape("" if value is None else str(value))


def pill(severity: str) -> str:
    color = SEVERITY_COLORS.get(severity, "#64748B")
    return f'<span class="pill" style="background:{color}">{_esc(severity)}</span>'


def tag(text: str) -> str:
    return f'<span class="tag">{_esc(text)}</span>'


def hero(eyebrow: str, headline: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{_esc(eyebrow)}</div>'
        f'<div class="headline">{_esc(headline)}</div>'
        + (f'<div class="sub">{_esc(sub)}</div>' if sub else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple[str, Any, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, hint) in zip(columns, items):
        column.markdown(
            f'<div class="kpi"><div class="label">{_esc(label)}</div>'
            f'<div class="value">{_esc(value)}</div><div class="hint">{_esc(hint)}</div></div>',
            unsafe_allow_html=True,
        )


def alert_card(alert: dict[str, Any], *, show_recommendation: bool = True) -> None:
    severity = alert.get("severity", "info")
    color = SEVERITY_COLORS.get(severity, "#64748B")
    when = alert.get("time") or alert.get("when") or ""
    location = alert.get("location_name") or (alert.get("location") or "").replace("_", " ").title()
    category = alert.get("category", "")
    html = (
        f'<div class="alert-card" style="--sev:{color}"><div class="top">{pill(severity)}'
        + (tag(when) if when else "")
        + (tag(location) if location else "")
        + (tag(category) if category else "")
        + (tag(alert["rule_key"]) if alert.get("rule_key") else "")
        + f'</div><div class="msg">{_esc(alert.get("message") or alert.get("headline"))}</div>'
        + (f'<div class="why">Why: {_esc(alert.get("reason"))}</div>' if alert.get("reason") else "")
        + (
            f'<div class="rec">➜ {_esc(alert.get("recommendation"))}</div>'
            if show_recommendation and alert.get("recommendation")
            else ""
        )
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def frame_card(frame: dict[str, Any], alerts: list[dict[str, Any]] | None = None) -> None:
    telemetry = frame.get("telemetry") or {}
    bits = [f"Frame {frame.get('frame_no')}", frame.get("time", ""), frame.get("location_name", "")]
    if telemetry.get("battery_pct") is not None:
        bits.append(f"battery {telemetry['battery_pct']:.0f}%")
    if telemetry.get("altitude_m") is not None:
        bits.append(f"alt {telemetry['altitude_m']:.0f} m")
    if telemetry.get("wind_mps") is not None:
        bits.append(f"wind {telemetry['wind_mps']:.0f} m/s")
    if frame.get("perception_source") == "llm":
        bits.append("perception: LLM")
    worst = None
    for alert in alerts or []:
        order = ["info", "low", "medium", "high", "critical"]
        if worst is None or order.index(alert["severity"]) > order.index(worst):
            worst = alert["severity"]
    border = f"border-left: 4px solid {SEVERITY_COLORS[worst]};" if worst else ""
    st.markdown(
        f'<div class="frame-card" style="{border}"><div class="meta">{_esc(" · ".join(b for b in bits if b))}</div>'
        f'<div class="raw">📷 {_esc(frame.get("description"))}</div>'
        f'<div class="analysis">🧠 {_esc(frame.get("analysis"))}</div></div>',
        unsafe_allow_html=True,
    )


def ai_status() -> dict[str, Any]:
    try:
        return api_get("/api/ai/status")
    except Exception:  # noqa: BLE001
        return {"llm_enabled": False}
