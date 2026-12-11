"""Rule engine behaviour on controlled observations.

These are unit tests: every observation is constructed here, not recorded. They prove
the rule logic, thresholds and lifecycle. Real-footage behaviour is measured separately
in docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import datetime as dt

import pytest

from app.context.entity_manager import FrameContext, GeoFix
from app.context.spatial_context import ZoneGeometry
from app.ingestion.telemetry_reader import Provenance, TelemetrySample
from app.perception.detector import DetectionResult
from app.security.rule_engine import (
    RuleDefinition,
    RuleEngine,
    load_rules,
    load_zone_config,
)

ZONE = ZoneGeometry(
    zone_id="gate",
    space="geo",
    points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
)


def sample(*, lon=0.5, lat=0.5, speed=0.0, provenance=Provenance.INTERPOLATED) -> TelemetrySample:
    return TelemetrySample(
        sample_index=0,
        video_time_s=0.0,
        timestamp_local=dt.datetime(2025, 8, 23, 9, 47, 17),
        drone_lat=0.5,
        drone_lon=0.5,
        drone_altitude_m=120.0,
        vehicle_lat=lat,
        vehicle_lon=lon,
        vehicle_altitude_m=120.0,
        vehicle_altitude_wgs84_m=100.0,
        vehicle_speed=speed,
        drone_provenance=Provenance.SOURCE,
        vehicle_provenance=provenance,
        source_row=2,
        source_file="test.csv",
    )


def ctx(index: int, pts: float, *, lon=0.5, lat=0.5, speed=0.0, cars=0, persons=0, no_telemetry=False) -> FrameContext:
    detections = tuple(
        [DetectionResult(class_id=3, class_name="car", confidence=0.9, x1=0, y1=0, x2=10, y2=10)] * cars
        + [DetectionResult(class_id=0, class_name="pedestrian", confidence=0.9, x1=0, y1=0, x2=5, y2=5)] * persons
    )
    tele = None if no_telemetry else sample(lon=lon, lat=lat, speed=speed)
    return FrameContext(
        video_id="vid_test",
        frame_index=index,
        pts_s=pts,
        image_width=1920,
        image_height=1080,
        detections=detections,
        inference_status="processed" if detections else "no_objects_detected",
        telemetry=tele,
        drone_fix=GeoFix(0.5, 0.5, 120.0, "source", True) if tele else None,
        target_fix=GeoFix(lon, lat, 120.0, "interpolated", False) if tele else None,
    )


def entry_rule(**params) -> RuleDefinition:
    return RuleDefinition(
        key="entry",
        version=1,
        name="entry",
        rule_type="geofence_entry",
        severity="medium",
        enabled=True,
        description="",
        params={"zone_id": "gate", **params},
    )


def dwell_rule(**params) -> RuleDefinition:
    base = {"zone_id": "gate", "dwell_s": 3.0}
    base.update(params)
    return RuleDefinition(
        key="dwell",
        version=1,
        name="dwell",
        rule_type="geofence_dwell",
        severity="high",
        enabled=True,
        description="",
        params=base,
    )


def occupancy_rule(**params) -> RuleDefinition:
    base = {"classes": ["car"], "threshold": 3, "persistence_frames": 2}
    base.update(params)
    return RuleDefinition(
        key="occ",
        version=1,
        name="occ",
        rule_type="frame_occupancy",
        severity="low",
        enabled=True,
        description="",
        params=base,
    )


def engine(rule) -> RuleEngine:
    return RuleEngine([rule], {"gate": ZONE})


# -- geofence entry ------------------------------------------------------


def test_entry_fires_once_per_episode_and_resolves_on_exit():
    eng = engine(entry_rule())
    outside, inside = ctx(0, 0.0, lon=2.0), ctx(1, 0.1)  # lon 0.5 is inside

    assert eng.evaluate(outside).hits == []
    first = eng.evaluate(inside)
    assert len(first.hits) == 1
    hit = first.hits[0]
    assert hit.event_type == "vehicle_entered_restricted_zone"
    assert hit.zone_id == "gate"
    assert hit.evidence_frame_indices == (1,)

    # Staying inside does not re-fire.
    assert eng.evaluate(ctx(2, 0.2)).hits == []

    exit_result = eng.evaluate(ctx(3, 0.3, lon=2.0))
    assert exit_result.hits == []
    assert [r.dedupe_key for r in exit_result.resolutions] == [hit.dedupe_key]


def test_entry_ignores_frames_without_telemetry():
    eng = engine(entry_rule())
    result = eng.evaluate(ctx(0, 0.0, no_telemetry=True))
    assert result.hits == []


def test_entry_dedupe_key_is_stable_across_replay():
    key_a = engine(entry_rule()).evaluate(ctx(0, 1.25)).hits[0].dedupe_key
    key_b = engine(entry_rule()).evaluate(ctx(0, 1.25)).hits[0].dedupe_key
    assert key_a == key_b


def test_cooldown_suppresses_a_fast_re_entry():
    eng = engine(entry_rule(cooldown_s=30.0))
    eng.evaluate(ctx(0, 0.0, lon=2.0))
    assert len(eng.evaluate(ctx(1, 1.0)).hits) == 1
    eng.evaluate(ctx(2, 2.0, lon=2.0))  # resolve at t=2
    assert eng.evaluate(ctx(3, 3.0)).hits == []  # 1 s later, inside cooldown


# -- geofence dwell ------------------------------------------------------


def test_dwell_waits_for_threshold_then_fires():
    eng = engine(dwell_rule(dwell_s=3.0))
    assert eng.evaluate(ctx(0, 0.0)).hits == []
    assert eng.evaluate(ctx(1, 2.0)).hits == []
    hit = eng.evaluate(ctx(2, 3.0)).hits
    assert len(hit) == 1
    assert hit[0].start_pts_s == 0.0
    assert hit[0].end_pts_s == 3.0
    assert hit[0].first_frame_index == 0
    assert 0.0 < hit[0].score <= 1.0


def test_dwell_timer_resets_when_vehicle_leaves_zone():
    eng = engine(dwell_rule(dwell_s=3.0))
    eng.evaluate(ctx(0, 0.0))
    eng.evaluate(ctx(1, 2.0, lon=5.0))  # left
    eng.evaluate(ctx(2, 2.1))  # back in, timer restarts
    assert eng.evaluate(ctx(3, 3.0)).hits == []
    assert len(eng.evaluate(ctx(4, 5.2)).hits) == 1


def test_dwell_with_speed_gate_ignores_moving_vehicle():
    eng = engine(dwell_rule(dwell_s=3.0, max_speed_mps=1.0))
    eng.evaluate(ctx(0, 0.0, speed=5.0))
    eng.evaluate(ctx(1, 2.0, speed=5.0))
    assert eng.evaluate(ctx(2, 4.0, speed=0.2)).hits == []
    # Stationary clock starts at t=4; threshold at t=7.
    assert eng.evaluate(ctx(3, 6.9, speed=0.2)).hits == []
    assert len(eng.evaluate(ctx(4, 7.0, speed=0.2)).hits) == 1


def test_dwell_does_not_fire_without_speed_when_gate_requires_it():
    eng = engine(dwell_rule(dwell_s=1.0, max_speed_mps=1.0))
    tele = sample()
    tele_unknown = TelemetrySample(**{**tele.__dict__, "vehicle_speed": None})
    frame = FrameContext(
        video_id="v",
        frame_index=0,
        pts_s=0.0,
        image_width=10,
        image_height=10,
        inference_status="no_objects_detected",
        telemetry=tele_unknown,
        target_fix=GeoFix(0.5, 0.5, 120.0, "interpolated", False),
    )
    assert eng.evaluate(frame).hits == []


# -- occupancy -----------------------------------------------------------


def test_occupancy_requires_persistence_frames():
    eng = engine(occupancy_rule(threshold=3, persistence_frames=3))
    assert eng.evaluate(ctx(0, 0.0, cars=3)).hits == []
    assert eng.evaluate(ctx(1, 0.2, cars=3)).hits == []
    hit = eng.evaluate(ctx(2, 0.4, cars=4)).hits
    assert len(hit) == 1
    assert hit[0].first_frame_index == 0
    assert "4 objects" in hit[0].reason


def test_occupancy_below_threshold_never_fires():
    eng = engine(occupancy_rule())
    for i in range(10):
        assert eng.evaluate(ctx(i, i * 0.2, cars=2)).hits == []


# -- configuration -------------------------------------------------------


def test_unknown_zone_is_rejected_at_construction():
    with pytest.raises(ValueError, match="unknown zone"):
        RuleEngine([entry_rule(zone_id="missing")], {"gate": ZONE})


def test_image_zone_cannot_back_a_geofence_rule():
    pixel_zone = ZoneGeometry(zone_id="gate", space="image", points=((0, 0), (10, 0), (10, 10)))
    with pytest.raises(ValueError, match="geofence rules require a geo zone"):
        RuleEngine([entry_rule()], {"gate": pixel_zone})


def test_disabled_rule_is_not_evaluated():
    rule = entry_rule()
    disabled = RuleDefinition(**{**rule.__dict__, "enabled": False})
    assert RuleEngine([disabled], {"gate": ZONE}).evaluate(ctx(0, 0.0)).hits == []


def test_real_config_loads_and_validates():
    zones, _ = load_zone_config("app/security/rules.yaml")
    rules = load_rules("app/security/rules.yaml")
    assert "property_perimeter" in zones and "access_gate" in zones
    assert {r.key for r in rules} >= {"property_perimeter_entry", "access_gate_stop"}
    RuleEngine(rules, zones)  # validates zone references and severity


def test_decode_failed_frame_is_ignored():
    eng = engine(occupancy_rule(threshold=1, persistence_frames=1))
    broken = ctx(0, 0.0, cars=5)
    broken = FrameContext(**{**broken.__dict__, "inference_status": "decode_failed"})
    assert eng.evaluate(broken).hits == []
