"""Behaviour of the patrol pipeline: perception, memory, rules, index and agent."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.llm.client import LLMError, parse_json_object
from app.scenario.analyzer import FrameInput, PatrolAnalyzer
from app.scenario.perception import extract_with_llm, parse_description
from app.scenario.template import build_frames

DAY = datetime(2026, 12, 21)


def at(clock: str) -> datetime:
    hour, minute = (int(p) for p in clock.split(":"))
    return DAY + timedelta(hours=hour, minutes=minute)


def feed(analyzer: PatrolAnalyzer, clock: str, location: str, text: str, **telemetry):
    frame = FrameInput(0, at(clock), location, text, telemetry)
    return analyzer.process(frame, parse_description(text))


def run_day():
    analyzer = PatrolAnalyzer()
    results = [analyzer.process(f, parse_description(f.description)) for f in build_frames()]
    return analyzer, results


# ---------------------------------------------------------------------------
# Perception
# ---------------------------------------------------------------------------
def test_brief_example_frame_is_parsed():
    (obs,) = parse_description("Frame 1: blue truck at gate")
    assert (obs.category, obs.object_type, obs.color) == ("vehicle", "truck", "blue")


def test_make_and_model_are_recognised():
    (obs,) = parse_description("Blue Ford F150 pickup entering through the main gate.")
    assert (obs.color, obs.make, obs.model, obs.object_type, obs.action) == (
        "blue", "ford", "F150", "pickup", "entering"
    )
    assert obs.label == "Blue Ford F150"
    assert obs.entity_key("main_gate") == "vehicle:blue-ford-f150"


def test_place_names_do_not_become_actions():
    (smoke,) = parse_description("Light smoke rising from a dumpster behind the loading dock.")
    assert smoke.action == "active"
    (van, driver) = parse_description("White delivery van at the loading dock, driver carrying packages.")
    assert van.action == "delivering" and driver.action == "carrying"


def test_attire_makes_person_identity_stable_across_frames():
    first = parse_description("Person in dark hoodie standing near the main gate.")[0]
    later = parse_description("Same person in dark hoodie pacing outside the main gate.")[0]
    assert first.entity_key("main_gate") == later.entity_key("main_gate") == "person:dark-hoodie"
    assert later.action == "loitering"


def test_group_counts_and_attributes_carry_over_clauses():
    (group,) = parse_description("Group of three people walking toward the parking lot.")
    assert group.count == 3
    (sedan,) = parse_description("Black sedan parked in the parking lot with engine running, lights off.")
    assert {"engine running", "lights off"} <= set(sedan.attributes)


def test_extinguisher_is_not_a_fire():
    types = {o.object_type for o in parse_description("Workers using a fire extinguisher, smoke clearing.")}
    assert "fire" not in types


# ---------------------------------------------------------------------------
# Logs and rules (the brief's own test cases)
# ---------------------------------------------------------------------------
def test_truck_logged_correctly():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "12:00", "garage", "Blue Ford F150 spotted at the garage.")
    assert result.logs == ["Blue Ford F150 spotted at Garage, 12:00."]
    assert result.alerts == []  # daytime, one visit: log only


def test_alert_raised_at_midnight():
    analyzer = PatrolAnalyzer()
    first = feed(analyzer, "00:01", "main_gate", "Person in dark hoodie standing near the main gate.")
    assert [a.rule_key for a in first.alerts] == ["after_hours_person"]
    feed(analyzer, "00:04", "main_gate", "Same person in dark hoodie still at the main gate.")
    later = feed(analyzer, "00:07", "main_gate", "Person in dark hoodie pacing outside the main gate.")
    (loiter,) = [a for a in later.alerts if a.rule_key == "loitering"]
    assert loiter.severity == "critical"
    assert loiter.message.startswith("Person in dark hoodie loitering at Main gate, 00:01")
    assert "guard" in loiter.recommendation


def test_same_person_in_daytime_is_not_after_hours():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "10:00", "main_gate", "Person standing near the main gate.")
    assert result.alerts == []


def test_loitering_needs_continuous_presence():
    analyzer = PatrolAnalyzer()
    feed(analyzer, "10:00", "main_gate", "Person in red jacket hoodie standing near the main gate.")
    # Seen again 30 minutes later: that is a new stay, not 30 minutes of loitering.
    result = feed(analyzer, "10:30", "main_gate", "Person in red jacket hoodie standing near the main gate.")
    assert not [a for a in result.alerts if a.rule_key == "loitering"]


def test_vehicle_entering_twice_raises_repeat_alert():
    analyzer = PatrolAnalyzer()
    feed(analyzer, "07:45", "main_gate", "Blue Ford F150 pickup entering through the main gate.")
    feed(analyzer, "12:00", "garage", "Blue Ford F150 spotted at the garage.")  # same visit
    feed(analyzer, "14:05", "main_gate", "Blue Ford F150 pickup leaving through the main gate.")
    result = feed(analyzer, "16:30", "main_gate", "Blue Ford F150 pickup entering through the main gate.")
    (repeat,) = [a for a in result.alerts if a.rule_key == "repeat_vehicle"]
    assert repeat.message == "Blue Ford F150 entered twice today (07:45, 16:30)."
    assert result.detections[0].visit_no == 2


def test_parked_all_day_is_one_visit():
    analyzer = PatrolAnalyzer()
    feed(analyzer, "07:45", "main_gate", "Blue Ford F150 pickup entering through the main gate.")
    result = feed(analyzer, "13:00", "garage", "Blue Ford F150 parked at the garage.")
    assert result.detections[0].visit_no == 1
    assert not result.alerts


def test_known_vehicle_after_hours_is_quiet():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "05:30", "garage", "Grey Toyota Camry parked at the garage.")
    assert result.alerts == []
    assert "known vehicle: Site manager" in result.logs[0]


def test_suspicious_vehicle_after_hours():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "21:45", "main_gate",
                  "White van with no markings stopped outside the main gate, headlights off.")
    (alert,) = [a for a in result.alerts if a.rule_key == "vehicle_loitering"]
    assert alert.severity == "high" and "no markings" in alert.message


def test_fence_climb_is_critical_breach():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "02:30", "north_fence", "Person climbing over the north fence.")
    assert [a.rule_key for a in result.alerts][0] == "perimeter_breach"
    assert result.alerts[0].severity == "critical"


def test_unattended_object_needs_time_and_no_owner():
    analyzer = PatrolAnalyzer()
    first = feed(analyzer, "11:15", "office_entrance", "Unattended black backpack near the office entrance.")
    assert not first.alerts
    later = feed(analyzer, "11:30", "office_entrance", "Black backpack still unattended near the office entrance.")
    assert [a.rule_key for a in later.alerts] == ["unattended_object"]


def test_smoke_is_safety_critical_and_subsiding_is_not():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "15:40", "loading_dock", "Light smoke rising from a dumpster.")
    assert result.alerts[0].category == "safety" and result.alerts[0].severity == "critical"
    calm = feed(analyzer, "15:45", "loading_dock", "Workers with extinguisher, smoke clearing.")
    assert not [a for a in calm.alerts if a.rule_key == "fire_smoke"]


def test_drone_safety_rules_use_telemetry():
    analyzer = PatrolAnalyzer()
    result = feed(analyzer, "05:50", "parking_lot", "Parking lot empty.", battery_pct=17.0, wind_mps=14.0)
    assert {a.rule_key for a in result.alerts} == {"drone_low_battery", "drone_high_wind"}
    assert all(a.category == "safety" for a in result.alerts)


def test_alert_cooldown_prevents_spam():
    analyzer = PatrolAnalyzer()
    feed(analyzer, "00:01", "main_gate", "Person in dark hoodie standing near the main gate.")
    again = feed(analyzer, "00:03", "main_gate", "Person in dark hoodie standing near the main gate.")
    assert not [a for a in again.alerts if a.rule_key == "after_hours_person"]


def test_full_day_covers_every_rule_and_quiet_frames_stay_quiet():
    _, results = run_day()
    fired = {a.rule_key for r in results for a in r.alerts}
    assert fired == {
        "after_hours_person", "loitering", "perimeter_breach", "vehicle_loitering",
        "drone_low_battery", "unattended_object", "fire_smoke", "repeat_vehicle",
        "drone_high_wind", "open_gate_door",
    }
    quiet = [r for r in results if "clear at" in r.analysis]
    assert quiet and all(a.category == "safety" for r in quiet for a in r.alerts)


# ---------------------------------------------------------------------------
# LLM helpers (no network)
# ---------------------------------------------------------------------------
def test_parse_json_object_tolerates_fences_and_prose():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(LLMError):
        parse_json_object("no json here")


class _FakeLLM:
    model = "fake/model"
    vision_model = "fake/vlm"

    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def complete_json(self, system, user, **_):
        if self.error:
            raise self.error
        return self.reply


def test_llm_perception_is_normalised():
    llm = _FakeLLM({"observations": [{"category": "vehicle", "object_type": "pickup", "color": "Blue",
                                      "make": "Ford", "model": "f-150", "action": "entering"}]})
    (obs,) = extract_with_llm(llm, "a blue ford f-150 rolls in through the gate")
    assert (obs.color, obs.make, obs.model, obs.action) == ("blue", "ford", "F150", "entering")


def test_llm_perception_falls_back_to_parser():
    obs = extract_with_llm(_FakeLLM(error=LLMError("down")), "Blue Ford F150 entering the main gate")
    assert obs[0].model == "F150"


# ---------------------------------------------------------------------------
# Index, API and agent (PostgreSQL)
# ---------------------------------------------------------------------------
def test_demo_run_index_queries(db_session):
    from app.scenario import store

    run = store.ensure_demo_run(db_session)
    trucks = store.query_frames(db_session, run.id, object_type="truck")
    assert [f.ts.strftime("%H:%M") for f in trucks] == ["07:45", "07:50", "12:00", "14:05", "16:30"]
    night = store.query_frames(db_session, run.id, start=at("00:00"), end=at("00:10"), location="gate")
    assert [f.ts.strftime("%H:%M") for f in night] == ["00:00", "00:01", "00:04", "00:07"]
    assert store.query_frames(db_session, run.id, q="hoodie")
    critical = store.list_alerts(db_session, run.id, severity="critical")
    assert {a.rule_key for a in critical} == {"loitering", "perimeter_breach", "fire_smoke"}
    f150 = next(e for e in store.entities(db_session, run.id) if e["entity_key"] == "vehicle:blue-ford-f150")
    assert f150["visit_times"] == ["07:45", "16:30"]


def test_live_ingest_uses_memory_of_earlier_frames(db_session):
    from app.scenario import store

    run = store.create_run(db_session, "test live")
    store.ingest_frame(db_session, run.id, description="Blue Ford F150 entering the main gate",
                       location="main_gate", ts=at("08:00"))
    store.ingest_frame(db_session, run.id, description="Blue Ford F150 leaving through the main gate",
                       location="main_gate", ts=at("09:00"))
    _, result = store.ingest_frame(db_session, run.id, description="Blue Ford F150 entering the main gate",
                                   location=None, ts=at("10:00"))
    assert [a.rule_key for a in result.alerts] == ["repeat_vehicle"]
    with pytest.raises(ValueError):
        store.ingest_frame(db_session, run.id, description="late frame", location="garage", ts=at("09:30"))


def test_scenario_api_round_trip(db_session):
    from fastapi.testclient import TestClient

    from app.api.deps import get_session
    from app.main import app

    def _override():
        yield db_session

    app.dependency_overrides[get_session] = _override
    try:
        with TestClient(app) as client:
            run = client.post("/api/scenarios", json={"name": "api test"}).json()
            body = client.post(
                f"/api/scenarios/{run['run_id']}/frames",
                json={"description": "Person climbing over the north fence", "ts": "2026-12-21T02:30:00",
                      "use_llm": False},
            ).json()
            assert body["frame"]["location"] == "north_fence"
            assert body["alerts"][0]["rule_key"] == "perimeter_breach"
            frames = client.get(f"/api/scenarios/{run['run_id']}/frames", params={"object": "person"}).json()
            assert frames["count"] == 1
            assert client.get("/api/ai/status").json()["llm_enabled"] is False
    finally:
        app.dependency_overrides.clear()


def test_deterministic_agent_answers_patrol_questions(db_session):
    from app.agent.orchestrator import answer_deterministic
    from app.scenario import store

    store.ensure_demo_run(db_session)
    trucks = answer_deterministic(db_session, "show all truck events")
    assert "5 matching frame(s)" in trucks.answer and "16:30" in trucks.answer
    alerts = answer_deterministic(db_session, "any critical alerts today?")
    assert "loitering" in alerts.answer and "Recommended" in alerts.answer
    objects = answer_deterministic(db_session, "What objects were seen?", scope="patrol")
    assert "Blue Ford F150" in objects.answer and "2 visit(s)" in objects.answer


def test_later_sighting_is_linked_to_recent_breach_as_inference():
    analyzer = PatrolAnalyzer()
    feed(analyzer, "02:30", "north_fence", "Person climbing over the north fence.")
    nearby = feed(analyzer, "02:31", "warehouse", "Person with flashlight near the warehouse door.")
    assert "possibly the intruder from North fence at 02:30 (inference)" in nearby.analysis
    much_later = feed(analyzer, "03:30", "warehouse", "Person with flashlight near the warehouse door.")
    assert "intruder" not in much_later.analysis
