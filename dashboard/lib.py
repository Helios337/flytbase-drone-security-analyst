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
