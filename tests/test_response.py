"""Open gate/door rule, the approval-gated action layer, and the evaluation harness."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.scenario.analyzer import FrameInput, PatrolAnalyzer
from app.scenario.perception import extract_with_llm, parse_description

DAY = datetime(2026, 12, 21)


def at(clock: str) -> datetime:
    hour, minute = (int(p) for p in clock.split(":"))
    return DAY + timedelta(hours=hour, minutes=minute)


def feed(analyzer: PatrolAnalyzer, clock: str, location: str, text: str, **telemetry):
    return analyzer.process(FrameInput(0, at(clock), location, text, telemetry), parse_description(text))


class _FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete_json(self, system, user, **_):
        return self.reply


# ---------------------------------------------------------------------------
# Perception and the open gate/door rule
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Main gate left open after closing, nobody around.", "gate"),
        ("Warehouse side door ajar.", "door"),
        ("Loading dock shutter unlocked and propped.", "shutter"),
    ],
)
def test_open_access_points_are_observed(text, kind):
    access = [o for o in parse_description(text) if o.category == "access"]
    assert [(o.object_type, o.action) for o in access] == [(kind, "open")]


@pytest.mark.parametrize(
    "text",
    ["Main gate closed, street outside empty.", "Warehouse doors closed and locked.", "Gate secured, not open."],
)
def test_closed_access_points_are_not_observed(text):
    assert not [o for o in parse_description(text) if o.category == "access"]


def test_open_gate_after_hours_alerts_and_daytime_does_not():
    analyzer = PatrolAnalyzer()
    assert not feed(analyzer, "06:55", "main_gate", "Main gate open for the morning shift.").alerts
    (alert,) = feed(analyzer, "21:30", "warehouse", "Warehouse side door left ajar after closing.").alerts
    assert alert.rule_key == "open_gate_door"
    assert alert.severity == "high"  # the warehouse is a restricted zone
    assert "left open" in alert.message and alert.recommendation


def test_llm_access_items_need_an_open_state():
    llm = _FakeLLM({"observations": [
        {"category": "access", "object_type": "gate", "action": "closed"},
        {"category": "access", "object_type": "shutter", "action": "open"},
    ]})
    assert [(o.object_type, o.action) for o in extract_with_llm(llm, "gate shut, shutter up")] == [("shutter", "open")]


def test_llm_zero_count_people_are_dropped_and_attributes_normalised():
    llm = _FakeLLM({"observations": [
        {"category": "person", "object_type": "person", "count": 0},
        {"category": "vehicle", "object_type": "suv", "color": "dark", "action": "parked",
         "attributes": ["Lights are off", "engine idling"]},
    ]})
    (suv,) = extract_with_llm(llm, "nobody near; dark SUV waiting, lights off, engine idling")
    assert suv.attributes == ["lights off", "engine running"]
    assert suv.label == "Dark SUV"


def test_group_attire_is_plural():
    (group,) = parse_description("Two people in dark jackets climbing over the north fence.")
    assert group.label.endswith("dark jackets")


def test_low_battery_threshold_is_25_percent_and_returns_to_dock():
    analyzer = PatrolAnalyzer()
    assert not feed(analyzer, "05:00", "main_gate", "Main gate closed.", battery_pct=26).alerts
    (alert,) = feed(analyzer, "05:10", "main_gate", "Main gate closed.", battery_pct=24).alerts
    assert alert.rule_key == "drone_low_battery" and "returning to dock" in alert.message


# ---------------------------------------------------------------------------
# Action layer (PostgreSQL)
# ---------------------------------------------------------------------------
def _live(db_session, *frames):
    from app.scenario import store

    run = store.create_run(db_session, "action test")
    for clock, text, telemetry in frames:
        store.ingest_frame(db_session, run.id, description=text, location=None, ts=at(clock), telemetry=telemetry)
    return run


def _by_type(db_session, run_id):
    from app.response.actions import list_actions

    return {a.action_type: a for a in list_actions(db_session, run_id)}


def test_breach_proposes_playbook_with_passive_capture_automatic(db_session):
    run = _live(db_session, ("02:30", "Person climbing over the north fence", None))
    actions = _by_type(db_session, run.id)
    assert set(actions) == {"fly_to", "spotlight", "record_clip", "notify_guard", "notify_police"}
    assert actions["record_clip"].status == "executed" and not actions["record_clip"].requires_approval
    assert actions["record_clip"].command["command"] == "START_RECORDING"
    assert actions["record_clip"].result["simulated"] is True
    assert all(a.status == "pending" and a.requires_approval for t, a in actions.items() if t != "record_clip")


def test_low_battery_returns_to_dock_without_asking(db_session):
    run = _live(db_session, ("05:50", "Main gate closed.", {"battery_pct": 18.0}))
    (action,) = _by_type(db_session, run.id).values()
    assert action.action_type == "return_to_dock"
    assert action.status == "executed" and action.decided_by == "auto: safety policy"
    assert action.command["command"] == "RETURN_TO_LAUNCH"


def test_approve_dispatches_and_reject_does_not(db_session):
    from app.response.actions import decide

    run = _live(db_session, ("02:30", "Person climbing over the north fence", None))
    actions = _by_type(db_session, run.id)
    flown = decide(db_session, run.id, actions["fly_to"].id, "approve", operator="Asha")
    assert flown.status == "executed" and flown.decided_by == "Asha"
    assert flown.command["command"] == "GOTO_WAYPOINT" and flown.result["eta_s"] > 0
    rejected = decide(db_session, run.id, actions["notify_police"].id, "reject", note="guard on it")
    assert rejected.status == "rejected" and not rejected.command
    with pytest.raises(ValueError):
        decide(db_session, run.id, actions["fly_to"].id, "reject")
    with pytest.raises(KeyError):
        decide(db_session, "run_missing", actions["spotlight"].id, "approve")


def test_alert_is_handled_once_nothing_is_pending(db_session):
    from app.response.actions import decide
    from app.scenario import store

    run = _live(db_session, ("02:30", "Person climbing over the north fence", None))
    for action in _by_type(db_session, run.id).values():
        if action.status == "pending":
            decide(db_session, run.id, action.id, "approve")
    (alert,) = store.list_alerts(db_session, run.id)
    assert alert.status == "handled"


def test_grounded_drone_cannot_be_sent_but_guard_can(db_session):
    from app.response.actions import PreflightBlocked, decide

    run = _live(db_session, ("08:05", "Two people climbing over the north fence", {"battery_pct": 12.0}))
    actions = _by_type(db_session, run.id)
    assert actions["return_to_dock"].status == "executed"
    with pytest.raises(PreflightBlocked, match="low battery"):
        decide(db_session, run.id, actions["fly_to"].id, "approve")
    assert decide(db_session, run.id, actions["notify_guard"].id, "approve").status == "executed"


def test_repeated_alerts_do_not_repeat_requests(db_session):
    run = _live(
        db_session,
        ("21:45", "Unmarked white van idling at the main gate, lights off", None),
        ("21:58", "Person in a hoodie stepping out of the white van at the main gate", None),
    )
    from app.response.actions import list_actions

    counts: dict[str, int] = {}
    for action in list_actions(db_session, run.id):
        counts[action.action_type] = counts.get(action.action_type, 0) + 1
    assert counts.get("fly_to", 0) == 1 and counts.get("notify_guard", 0) == 1


def test_reset_returns_decisions_to_pending(db_session):
    from app.response.actions import decide, reset_decisions

    run = _live(db_session, ("02:30", "Person climbing over the north fence", None))
    actions = _by_type(db_session, run.id)
    decide(db_session, run.id, actions["fly_to"].id, "approve")
    decide(db_session, run.id, actions["spotlight"].id, "reject")
    assert reset_decisions(db_session, run.id) == 2
    refreshed = _by_type(db_session, run.id)
    assert refreshed["fly_to"].status == refreshed["spotlight"].status == "pending"
    assert refreshed["record_clip"].status == "executed"  # automatic actions are not undone


def test_demo_run_rebuilds_when_the_template_changes(db_session):
    from app.scenario import store

    run = store.ensure_demo_run(db_session)
    assert run.template_version == store.TEMPLATE_VERSION
    run.template_version = "stale"
    db_session.flush()
    rebuilt = store.ensure_demo_run(db_session)
    assert rebuilt.template_version == store.TEMPLATE_VERSION
    assert store.run_stats(db_session, rebuilt.id)["actions_by_status"]


def test_action_api_round_trip(db_session):
    from fastapi.testclient import TestClient

    from app.api.deps import get_session
    from app.main import app

    def _override():
        yield db_session

    app.dependency_overrides[get_session] = _override
    try:
        with TestClient(app) as client:
            run = client.post("/api/scenarios", json={"name": "api actions"}).json()["run_id"]
            body = client.post(
                f"/api/scenarios/{run}/frames",
                json={"description": "Person climbing over the north fence", "ts": "2026-12-21T02:30:00",
                      "use_llm": False},
            ).json()
            assert {a["action_type"] for a in body["alerts"][0]["actions"]} >= {"fly_to", "record_clip"}
            pending = client.get(f"/api/scenarios/{run}/actions", params={"status": "pending"}).json()["actions"]
            target = next(a for a in pending if a["action_type"] == "fly_to")
            url = f"/api/scenarios/{run}/actions/{target['action_id']}/decision"
            approved = client.post(url, json={"decision": "approve", "operator": "test"}).json()
            assert approved["status"] == "executed" and approved["result"]["ack"] == "accepted"
            assert client.post(url, json={"decision": "reject"}).status_code == 409
            assert client.post(f"/api/scenarios/{run}/actions/999999/decision",
                               json={"decision": "approve"}).status_code == 404
            assert client.post(f"/api/scenarios/{run}/actions/reset").json()["reset"] == 1
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------
def test_parser_evaluation_holds_its_floor():
    """The parser must stay perfect on the brief's examples and the scripted wording."""
    from app.evaluation.harness import run_cases

    report = run_cases(None)
    assert report["by_group"]["assignment"]["recall"] == 1.0
    assert report["by_group"]["scripted"]["recall"] == 1.0
    assert report["by_group"]["scripted"]["precision"] == 1.0
    assert report["overall"]["tp"] + report["overall"]["fn"] == report["expected_alerts"]
    assert report["parser_fallbacks"] == 0
