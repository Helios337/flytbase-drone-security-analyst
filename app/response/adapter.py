"""Dispatch adapter: turns an approved action into a drone or notification command.

`MockDispatchAdapter` stands in for a real dock and drone control API (a fleet
platform's mission API, or MAVLink to the autopilot). It builds the command
payload a real adapter would send, validates it, and acknowledges it. Nothing is
flown and nobody is called. Swapping in a live adapter means implementing the
same two methods; the approval flow, audit trail and dashboard stay the same.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, Protocol

from app.scenario.site import DEFAULT_SITE, SiteConfig

CRUISE_SPEED_MPS = 10.0
TAKEOFF_S = 8.0
HOVER_ALT_M = 30.0


class DispatchAdapter(Protocol):
    name: str

    def build(self, action_type: str, params: dict[str, Any]) -> dict[str, Any]: ...

    def send(self, command: dict[str, Any]) -> dict[str, Any]: ...


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


class MockDispatchAdapter:
    name = "mock-dispatch"

    def __init__(self, site: SiteConfig = DEFAULT_SITE) -> None:
        self.site = site

    def _target(self, params: dict[str, Any]) -> dict[str, Any]:
        place = self.site.location(str(params.get("location", "")))
        if place is None:
            return {}
        return {"target": place.key, "lat": place.lat, "lon": place.lon}

    def build(self, action_type: str, params: dict[str, Any]) -> dict[str, Any]:
        target = self._target(params)
        message = str(params.get("message", ""))
        commands: dict[str, dict[str, Any]] = {
            "fly_to": {"command": "GOTO_WAYPOINT", **target, "alt_m": HOVER_ALT_M,
                       "speed_mps": CRUISE_SPEED_MPS, "on_arrival": "HOVER"},
            "hover_upwind": {"command": "GOTO_WAYPOINT", **target, "alt_m": 40.0,
                             "speed_mps": CRUISE_SPEED_MPS, "on_arrival": "HOLD_UPWIND", "standoff_m": 40},
            "spotlight": {"command": "SET_SPOTLIGHT", "state": "ON", **target},
            "speaker_warning": {"command": "PLAY_AUDIO", "message": message},
            "record_clip": {"command": "START_RECORDING", "duration_s": 120, **target},
            "capture_plate": {"command": "CAPTURE_STILL", "zoom": "MAX", "purpose": "licence_plate", **target},
            "return_to_dock": {"command": "RETURN_TO_LAUNCH", "reason": params.get("reason", "")},
            "notify_guard": {"channel": "guard_radio", "message": message},
            "notify_police": {"channel": "emergency_dispatch", "service": "police", "message": message},
            "notify_fire": {"channel": "emergency_dispatch", "service": "fire", "message": message},
        }
        if action_type not in commands:
            raise ValueError(f"unknown action type '{action_type}'")
        return commands[action_type]

    def send(self, command: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ack": "accepted",
            "adapter": self.name,
            "simulated": True,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if command.get("command") == "GOTO_WAYPOINT" and "lat" in command:
            dock = self.site.dock
            distance = _distance_m(dock.lat, dock.lon, float(command["lat"]), float(command["lon"]))
            result["distance_m"] = round(distance)
            result["eta_s"] = round(TAKEOFF_S + distance / CRUISE_SPEED_MPS)
        if command.get("command") == "RETURN_TO_LAUNCH":
            result["state"] = "returning"
        return result


def get_adapter() -> DispatchAdapter:
    return MockDispatchAdapter()
