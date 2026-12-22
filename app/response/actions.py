"""Response actions: what the drone and the guard team should do about an alert.

Every alert gets a short playbook of actions. The policy for who decides is
explicit and testable:

* Safety actions (return to dock on low battery or high wind) and passive
  capture (record a clip, photograph a plate) run at once. They cannot harm
  anyone and waiting for an operator would only lose evidence or the aircraft.
* Everything that affects people, leaves the system or changes the flight
  plan (flying to a spot, the spotlight, a loudspeaker warning, calling the
  guard, police or fire brigade) waits for an operator to approve or reject.

Neither the language model nor the agent can approve an action. Decisions come
only through the operator endpoints, and every decision is stored with who made
it, when, and the command that was sent.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import ScenarioAction, ScenarioAlert
from app.response.adapter import DispatchAdapter, get_adapter
from app.scenario.site import DEFAULT_SITE

AUTO_ACTIONS = {"return_to_dock": "auto: safety policy", "record_clip": "auto: passive capture",
                "capture_plate": "auto: passive capture"}

DEDUPE_WINDOW = timedelta(minutes=30)
# Commands that need the drone to take off and fly somewhere. They are refused while a
# safety return to dock is in effect: a drone on 12% battery cannot be sent to the fence.
FLIGHT_ACTIONS = {"fly_to", "hover_upwind"}
GROUNDED_WINDOW = timedelta(minutes=30)


class PreflightBlocked(ValueError):
    """The drone is grounded by an automatic safety return; the action cannot fly."""

SPEAKER_MESSAGE = (
    "This is private property under drone surveillance. You are being recorded. "
    "Leave the area now."
)

# rule -> ordered actions. Order is the order an operator would work through them.
PLAYBOOK: dict[str, tuple[str, ...]] = {
    "perimeter_breach": ("fly_to", "spotlight", "record_clip", "notify_guard", "notify_police"),
    "tampering": ("fly_to", "spotlight", "record_clip", "notify_guard"),
    "loitering": ("fly_to", "record_clip", "speaker_warning", "notify_guard"),
    "after_hours_person": ("fly_to", "record_clip", "notify_guard"),
    "vehicle_loitering": ("fly_to", "capture_plate", "notify_guard"),
    "after_hours_vehicle": ("capture_plate",),
    "repeat_vehicle": (),
    "unattended_object": ("fly_to", "record_clip", "notify_guard"),
    "fire_smoke": ("hover_upwind", "record_clip", "notify_fire"),
    "open_gate_door": ("fly_to", "spotlight", "notify_guard"),
    "drone_low_battery": ("return_to_dock",),
    "drone_high_wind": ("return_to_dock",),
}
# A repeat visit after hours deserves a plate photo; in the day it is only logged.
PLAYBOOK_HIGH_EXTRA: dict[str, tuple[str, ...]] = {"repeat_vehicle": ("capture_plate",)}


def _title(action_type: str, where: str) -> str:
    return {
        "fly_to": f"Station the drone over {where} at 30 m",
        "hover_upwind": f"Hold the drone upwind of {where} to guide responders",
        "spotlight": f"Turn on the spotlight at {where}",
        "speaker_warning": "Play a loudspeaker warning",
        "record_clip": f"Record a 2-minute evidence clip at {where}",
        "capture_plate": "Photograph the licence plate",
        "return_to_dock": "Return to the dock",
        "notify_guard": f"Send the on-site guard to {where}",
        "notify_police": "Call the police",
        "notify_fire": "Call the fire brigade",
    }[action_type]


def _params(action_type: str, alert: ScenarioAlert) -> dict[str, Any]:
    params: dict[str, Any] = {"location": alert.location}
    if action_type == "speaker_warning":
        params["message"] = SPEAKER_MESSAGE
    elif action_type.startswith("notify_"):
        params["message"] = f"[{alert.severity.upper()}] {alert.message}"
    elif action_type == "return_to_dock":
        params = {"reason": alert.rule_key}
    return params


def _where(location: str) -> str:
    place = DEFAULT_SITE.location(location)
    return place.name.lower() if place else (location.replace("_", " ") or "the site")


def propose_actions(
    session: Session, alert: ScenarioAlert, adapter: DispatchAdapter | None = None
) -> list[ScenarioAction]:
    """Create the playbook actions for one stored alert; run the automatic ones."""
    adapter = adapter or get_adapter()
    types = PLAYBOOK.get(alert.rule_key, ())
    if alert.severity in ("high", "critical"):
        types = types + PLAYBOOK_HIGH_EXTRA.get(alert.rule_key, ())
    # Two alerts about one incident (a van loitering, then the same van on a repeat visit)
    # should not queue "send the guard to the main gate" twice. Within the dedupe window, an
    # action of the same kind at the same place that was not rejected already covers it.
    recent = {
        (a.action_type, (a.params or {}).get("location"))
        for a in session.scalars(
            select(ScenarioAction).where(
                ScenarioAction.run_id == alert.run_id,
                ScenarioAction.status != "rejected",
                ScenarioAction.ts >= alert.ts - DEDUPE_WINDOW,
                ScenarioAction.ts <= alert.ts,
            )
        )
    }
    created: list[ScenarioAction] = []
    for action_type in types:
        params = _params(action_type, alert)
        automatic = action_type in AUTO_ACTIONS
        if (action_type, params.get("location")) in recent:
            continue
        recent.add((action_type, params.get("location")))
        action = ScenarioAction(
            run_id=alert.run_id,
            alert_id=alert.id,
            ts=alert.ts,
            action_type=action_type,
            title=_title(action_type, _where(alert.location)),
            params=params,
            requires_approval=not automatic,
            status="pending",
        )
        if automatic:
            action.command = adapter.build(action_type, params)
            action.result = adapter.send(action.command)
            action.status = "executed"
            action.decided_by = AUTO_ACTIONS[action_type]
            action.decided_at = datetime.now(UTC)
        session.add(action)
        created.append(action)
    session.flush()
    return created


def _refresh_alert_status(session: Session, alert_id: int) -> None:
    alert = session.get(ScenarioAlert, alert_id)
    if alert is None:
        return
    statuses = [a.status for a in alert.actions]
    alert.status = "open" if "pending" in statuses else ("handled" if statuses else alert.status)


def decide(
    session: Session,
    run_id: str,
    action_id: int,
    decision: str,
    *,
    operator: str = "operator",
    note: str = "",
    adapter: DispatchAdapter | None = None,
) -> ScenarioAction:
    """Approve (and dispatch) or reject one pending action."""
    action = session.get(ScenarioAction, action_id)
    if action is None or action.run_id != run_id:
        raise KeyError(action_id)
    if action.status != "pending":
        raise ValueError(f"action {action_id} is already {action.status}")
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")
    if decision == "approve" and action.action_type in FLIGHT_ACTIONS:
        grounded = session.scalars(
            select(ScenarioAction)
            .where(
                ScenarioAction.run_id == run_id,
                ScenarioAction.action_type == "return_to_dock",
                ScenarioAction.status == "executed",
                ScenarioAction.ts <= action.ts,
                ScenarioAction.ts >= action.ts - GROUNDED_WINDOW,
            )
            .order_by(ScenarioAction.ts.desc())
        ).first()
        if grounded is not None:
            wind = grounded.alert.rule_key == "drone_high_wind"
            raise PreflightBlocked(
                f"Drone returned to dock at {grounded.ts:%H:%M} under the safety policy "
                f"({'high wind' if wind else 'low battery'}); flight is held until "
                f"{'the wind drops' if wind else 'it is recharged'}. Send the guard instead."
            )
    if decision == "approve":
        adapter = adapter or get_adapter()
        action.command = adapter.build(action.action_type, action.params or {})
        action.result = adapter.send(action.command)
        action.status = "executed"
    else:
        action.status = "rejected"
    action.decided_by = operator[:64] or "operator"
    action.decided_at = datetime.now(UTC)
    action.note = note[:500]
    session.flush()
    _refresh_alert_status(session, action.alert_id)
    session.flush()
    return action


def reset_decisions(session: Session, run_id: str) -> int:
    """Put every operator decision in a run back to pending (used to replay the demo)."""
    actions = list(
        session.scalars(
            select(ScenarioAction).where(
                ScenarioAction.run_id == run_id, ScenarioAction.requires_approval.is_(True),
                ScenarioAction.status != "pending",
            )
        )
    )
    for action in actions:
        action.status = "pending"
        action.command = {}
        action.result = {}
        action.decided_by = ""
        action.decided_at = None
        action.note = ""
    session.flush()
    for alert_id in {a.alert_id for a in actions}:
        _refresh_alert_status(session, alert_id)
    session.flush()
    return len(actions)


def list_actions(session: Session, run_id: str, *, status: str | None = None) -> list[ScenarioAction]:
    statement = select(ScenarioAction).where(ScenarioAction.run_id == run_id)
    if status:
        statement = statement.where(ScenarioAction.status == status)
    return list(session.scalars(statement.order_by(ScenarioAction.ts, ScenarioAction.id)))


def ensure_actions(session: Session, run_id: str) -> int:
    """Propose actions for alerts stored before the response layer existed. Idempotent."""
    alerts = session.scalars(
        select(ScenarioAlert)
        .where(ScenarioAlert.run_id == run_id, ~ScenarioAlert.actions.any())
        .order_by(ScenarioAlert.ts, ScenarioAlert.id)
    )
    count = 0
    for alert in alerts:
        count += len(propose_actions(session, alert))
    return count


def action_dict(action: ScenarioAction) -> dict[str, Any]:
    return {
        "action_id": action.id,
        "alert_id": action.alert_id,
        "time": action.ts.strftime("%H:%M"),
        "ts": action.ts.isoformat(),
        "action_type": action.action_type,
        "title": action.title,
        "requires_approval": action.requires_approval,
        "status": action.status,
        "params": action.params or {},
        "command": action.command or {},
        "result": action.result or {},
        "decided_by": action.decided_by,
        "decided_at": action.decided_at.isoformat() if action.decided_at else None,
        "note": action.note,
    }
