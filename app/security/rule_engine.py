"""Deterministic security rule engine.

The LLM never decides that an alert exists. This module does, from stored
observations, with rules read from configuration. Every hit carries the numbers it
was derived from so a human can audit it.

Lifecycle in the database: an episode that satisfies a rule becomes an event with
status `triggered` (then `active` once acknowledged by a person). When the
condition stops holding, a `RuleResolution` is emitted and the event becomes
`resolved`. The engine itself holds no database state, so replaying the same
observations in the same order produces byte-identical keys and therefore
idempotent writes.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from app.context.entity_manager import FrameContext
from app.context.spatial_context import ZoneGeometry, zone_from_config

logger = logging.getLogger(__name__)

RuleType = Literal["geofence_entry", "geofence_dwell", "frame_occupancy", "class_presence"]
SEVERITIES = ("info", "low", "medium", "high", "critical")

VEHICLE_CLASSES = frozenset({"car", "van", "truck", "bus", "motor", "tricycle", "awning-tricycle"})
PERSON_CLASSES = frozenset({"person", "pedestrian", "people"})


@dataclass(frozen=True)
class RuleDefinition:
    key: str
    version: int
    name: str
    rule_type: RuleType
    severity: str
    enabled: bool
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def config_hash(self) -> str:
        payload = f"{self.key}:{self.version}:{self.rule_type}:{sorted(self.params.items())}"
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class RuleHit:
    rule_key: str
    rule_version: int
    event_type: str
    severity: str
    score: float
    score_definition: str
    reason: str
    start_pts_s: float
    end_pts_s: float
    first_frame_index: int
    last_frame_index: int
    dedupe_key: str
    track_serial: int | None = None
    zone_id: str | None = None
    evidence_frame_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class RuleResolution:
    dedupe_key: str
    end_pts_s: float
    last_frame_index: int


@dataclass(frozen=True)
class EngineResult:
    hits: list[RuleHit] = field(default_factory=list)
    resolutions: list[RuleResolution] = field(default_factory=list)


@dataclass
class _EpisodeState:
    """Per (rule, qualifier) state machine for one event episode."""

    inside: bool = False
    since_pts: float | None = None
    since_frame: int | None = None
    peak: float = 0.0
    peak_frame: int | None = None
    emitted_key: str | None = None
    emitted: bool = False
    last_resolved_pts: float | None = None


def _fmt_ts(sample) -> str:
    if sample is not None and sample.timestamp_local is not None:
        return sample.timestamp_local.strftime("%Y-%m-%d %H:%M:%S")
    return "unknown local time"


def _dedupe(rule_key: str, qualifier: str, since_pts: float) -> str:
    # Whole-millisecond bucket keeps the key stable when the same episode is
    # re-evaluated, and distinct across separate episodes.
    return f"{rule_key}|{qualifier}|{int(round(since_pts * 1000))}"


class RuleEngine:
    """Stateful evaluator over a stream of FrameContext objects."""

    def __init__(
        self,
        rules: list[RuleDefinition],
        zones: dict[str, ZoneGeometry],
        *,
        extra_zones: dict[str, str] | None = None,
    ) -> None:
        self.rules = [r for r in rules if r.enabled]
        self.zones = zones
        self._disabled = [r.key for r in rules if not r.enabled]
        self._state: dict[tuple[str, str], _EpisodeState] = {}
        self._validate(extra_zones or {})
        if self._disabled:
            logger.info("Rules disabled by config: %s", ", ".join(sorted(self._disabled)))

    def _validate(self, extra_zones: dict[str, str]) -> None:
        for rule in self.rules:
            if rule.severity not in SEVERITIES:
                raise ValueError(f"rule {rule.key!r} has invalid severity {rule.severity!r}")
            if rule.rule_type in ("geofence_entry", "geofence_dwell"):
                zone_id = rule.params.get("zone_id")
                if not zone_id:
                    raise ValueError(f"rule {rule.key!r} requires params.zone_id")
                if zone_id not in self.zones and zone_id not in extra_zones:
                    raise ValueError(f"rule {rule.key!r} references unknown zone {zone_id!r}")
                if zone_id in self.zones and self.zones[zone_id].space != "geo":
                    raise ValueError(
                        f"rule {rule.key!r} uses zone {zone_id!r} in {self.zones[zone_id].space} space; "
                        "geofence rules require a geo zone"
                    )
                if rule.rule_type == "geofence_dwell" and float(rule.params.get("dwell_s", 0)) <= 0:
                    raise ValueError(f"rule {rule.key!r} requires a positive params.dwell_s")
            elif rule.rule_type == "frame_occupancy":
                if int(rule.params.get("threshold", 0)) <= 0:
                    raise ValueError(f"rule {rule.key!r} requires a positive params.threshold")
            elif rule.rule_type == "class_presence":
                if not rule.params.get("classes"):
                    raise ValueError(f"rule {rule.key!r} requires params.classes")

    # -- helpers ---------------------------------------------------------
    def _classes(self, rule: RuleDefinition) -> set[str]:
        return {str(c) for c in rule.params.get("classes", [])}

    def _state_for(self, rule: RuleDefinition, qualifier: str) -> _EpisodeState:
        return self._state.setdefault((rule.key, qualifier), _EpisodeState())

    def _in_cooldown(self, rule: RuleDefinition, state: _EpisodeState, now_pts: float) -> bool:
        cooldown = float(rule.params.get("cooldown_s", 0.0))
        if cooldown <= 0 or state.last_resolved_pts is None:
            return False
        return now_pts - state.last_resolved_pts < cooldown

    # -- evaluation ------------------------------------------------------
    def evaluate(self, ctx: FrameContext) -> EngineResult:
        result = EngineResult()
        if ctx.inference_status == "decode_failed":
            # A frame we could not decode says nothing about the world.
            return result
        for rule in self.rules:
            handler = getattr(self, f"_rule_{rule.rule_type}", None)
            if handler is None:
                raise ValueError(f"no handler for rule type {rule.rule_type!r}")
            handler(rule, ctx, result)
        return result

    def _rule_geofence_entry(self, rule: RuleDefinition, ctx: FrameContext, out: EngineResult) -> None:
        zone = self.zones[rule.params["zone_id"]]
        qualifier = zone.zone_id
        state = self._state_for(rule, qualifier)
        fix = ctx.target_fix
        if fix is None:
            return  # no recorded position: nothing to assert
        inside = zone.contains_geo(fix.lon, fix.lat)

        if inside and not state.inside:
            state.inside = True
            state.since_pts = ctx.pts_s
            state.since_frame = ctx.frame_index
            state.emitted = False
            if not self._in_cooldown(rule, state, ctx.pts_s):
                key = _dedupe(rule.key, qualifier, ctx.pts_s)
                state.emitted = True
                state.emitted_key = key
                out.hits.append(
                    RuleHit(
                        rule_key=rule.key,
                        rule_version=rule.version,
                        event_type="vehicle_entered_restricted_zone",
                        severity=rule.severity,
                        score=1.0,
                        score_definition="Binary rule: 1.0 on a confirmed entry and 0.0 otherwise.",
                        reason=(
                            f"Target vehicle entered geofence '{zone.zone_id}' at {_fmt_ts(ctx.telemetry)} "
                            f"(frame {ctx.frame_index}, t={ctx.pts_s:.2f}s). Position provenance: {fix.label}, "
                            "source is the recorded 1 Hz target-vehicle GPS."
                        ),
                        start_pts_s=ctx.pts_s,
                        end_pts_s=ctx.pts_s,
                        first_frame_index=ctx.frame_index,
                        last_frame_index=ctx.frame_index,
                        track_serial=None,
                        zone_id=zone.zone_id,
                        dedupe_key=key,
                        evidence_frame_indices=(ctx.frame_index,),
                    )
                )
        elif not inside and state.inside:
            state.inside = False
            if state.emitted and state.emitted_key:
                out.resolutions.append(RuleResolution(state.emitted_key, ctx.pts_s, ctx.frame_index))
                state.last_resolved_pts = ctx.pts_s

    def _rule_geofence_dwell(self, rule: RuleDefinition, ctx: FrameContext, out: EngineResult) -> None:
        zone = self.zones[rule.params["zone_id"]]
        dwell_s = float(rule.params["dwell_s"])
        max_speed = rule.params.get("max_speed_mps")
        qualifier = zone.zone_id
        state = self._state_for(rule, qualifier)
        fix = ctx.target_fix
        if fix is None:
            return
        speed = ctx.telemetry.vehicle_speed if ctx.telemetry is not None else None
        # A dwell rule may additionally require the subject to be quasi-stationary.
        stationary = max_speed is None or (speed is not None and speed <= float(max_speed))
        active = zone.contains_geo(fix.lon, fix.lat) and stationary

        if active:
            if not state.inside:
                state.inside = True
                state.since_pts = ctx.pts_s
                state.since_frame = ctx.frame_index
                state.emitted = False
            if not state.emitted and state.since_pts is not None:
                observed = ctx.pts_s - state.since_pts
                if observed >= dwell_s and not self._in_cooldown(rule, state, ctx.pts_s):
                    key = _dedupe(rule.key, qualifier, state.since_pts)
                    state.emitted = True
                    state.emitted_key = key
                    score = min(1.0, observed / (2.0 * dwell_s))
                    out.hits.append(
                        RuleHit(
                            rule_key=rule.key,
                            rule_version=rule.version,
                            event_type="vehicle_dwelled_in_restricted_zone",
                            severity=rule.severity,
                            score=round(score, 4),
                            score_definition=(
                                "Observed dwell seconds divided by twice the configured threshold, capped at "
                                "1.0. It measures how far the threshold was exceeded, not a probability."
                            ),
                            reason=(
                                f"Target vehicle stayed inside geofence '{zone.zone_id}' for {observed:.1f}s "
                                f"(threshold {dwell_s:.0f}s)"
                                + (f" while slower than {float(max_speed):.1f} m/s" if max_speed is not None else "")
                                + f", from {_fmt_ts(ctx.telemetry)} to frame {ctx.frame_index} "
                                f"(t={ctx.pts_s:.2f}s). Position provenance: {fix.label}."
                            ),
                            start_pts_s=state.since_pts,
                            end_pts_s=ctx.pts_s,
                            first_frame_index=(
                                state.since_frame if state.since_frame is not None else ctx.frame_index
                            ),
                            last_frame_index=ctx.frame_index,
                            track_serial=None,
                            zone_id=zone.zone_id,
                            dedupe_key=key,
                            evidence_frame_indices=(
                                state.since_frame if state.since_frame is not None else ctx.frame_index,
                                ctx.frame_index,
                            ),
                        )
                    )
        else:
            if state.inside:
                state.inside = False
                if state.emitted and state.emitted_key:
                    out.resolutions.append(RuleResolution(state.emitted_key, ctx.pts_s, ctx.frame_index))
                    state.last_resolved_pts = ctx.pts_s

    def _rule_frame_occupancy(self, rule: RuleDefinition, ctx: FrameContext, out: EngineResult) -> None:
        classes = self._classes(rule) or set(VEHICLE_CLASSES)
        threshold = int(rule.params["threshold"])
        persistence = int(rule.params.get("persistence_frames", 1))
        qualifier = "frame"
        state = self._state_for(rule, qualifier)
        count = ctx.count_classes_in(classes)
        state.peak = max(state.peak, float(count))

        if count >= threshold:
            state.inside = True
            if state.since_pts is None:
                state.since_pts = ctx.pts_s
                state.since_frame = ctx.frame_index
                state.peak = float(count)
                state.peak_frame = ctx.frame_index
                state.emitted = False
            if (
                not state.emitted
                and state.since_frame is not None
                and ctx.frame_index - state.since_frame >= persistence - 1
                and not self._in_cooldown(rule, state, ctx.pts_s)
            ):
                key = _dedupe(rule.key, qualifier, state.since_pts)
                state.emitted = True
                state.emitted_key = key
                score = min(1.0, state.peak / (2.0 * threshold))
                out.hits.append(
                    RuleHit(
                        rule_key=rule.key,
                        rule_version=rule.version,
                        event_type="frame_occupancy_threshold_exceeded",
                        severity=rule.severity,
                        score=round(score, 4),
                        score_definition=(
                            "Peak object count in the episode divided by twice the configured threshold, "
                            "capped at 1.0. It measures threshold excess, not a probability."
                        ),
                        reason=(
                            f"Peak {int(state.peak)} objects of classes {sorted(classes)} detected in frame "
                            f"{state.peak_frame if state.peak_frame is not None else ctx.frame_index} "
                            f"(t={ctx.pts_s:.2f}s), threshold {threshold}. Whole-frame count, not a geofenced "
                            "property occupancy."
                        ),
                        start_pts_s=state.since_pts,
                        end_pts_s=ctx.pts_s,
                        first_frame_index=(
                            state.since_frame if state.since_frame is not None else ctx.frame_index
                        ),
                        last_frame_index=ctx.frame_index,
                        track_serial=None,
                        zone_id=None,
                        dedupe_key=key,
                        evidence_frame_indices=(
                            state.peak_frame if state.peak_frame is not None else ctx.frame_index,
                            ctx.frame_index,
                        ),
                    )
                )
        else:
            if state.inside:
                state.inside = False
                if state.emitted and state.emitted_key:
                    out.resolutions.append(RuleResolution(state.emitted_key, ctx.pts_s, ctx.frame_index))
                    state.last_resolved_pts = ctx.pts_s
                state.since_pts = None
                state.since_frame = None
                state.peak = 0.0
                state.peak_frame = None

    def _rule_class_presence(self, rule: RuleDefinition, ctx: FrameContext, out: EngineResult) -> None:
        classes = self._classes(rule)
        min_conf = float(rule.params.get("min_confidence", 0.0))
        min_count = int(rule.params.get("min_count", 1))
        qualifier = "frame"
        state = self._state_for(rule, qualifier)
        matched = [d for d in ctx.detections if d.class_name in classes and d.confidence >= min_conf]
        count = len(matched)
        state.peak = max(state.peak, float(count))

        if count >= min_count:
            if not state.inside:
                state.inside = True
                state.since_pts = ctx.pts_s
                state.since_frame = ctx.frame_index
                state.peak = float(count)
                state.peak_frame = ctx.frame_index
                state.emitted = False
            if not state.emitted and state.since_pts is not None and not self._in_cooldown(rule, state, ctx.pts_s):
                key = _dedupe(rule.key, qualifier, state.since_pts)
                state.emitted = True
                state.emitted_key = key
                score = min(1.0, state.peak / (2.0 * min_count))
                out.hits.append(
                    RuleHit(
                        rule_key=rule.key,
                        rule_version=rule.version,
                        event_type="person_observed",
                        severity=rule.severity,
                        score=round(score, 4),
                        score_definition=(
                            "Peak matching count divided by twice the configured minimum, capped at 1.0. "
                            "This is rule strength, NOT calibrated detection precision."
                        ),
                        reason=(
                            f"{count} detection(s) of {sorted(classes)} at confidence >= {min_conf} in frame "
                            f"{ctx.frame_index} (t={ctx.pts_s:.2f}s). Detector false positives are known for "
                            "this class on this footage; see docs/LIMITATIONS.md."
                        ),
                        start_pts_s=state.since_pts,
                        end_pts_s=ctx.pts_s,
                        first_frame_index=(
                            state.since_frame if state.since_frame is not None else ctx.frame_index
                        ),
                        last_frame_index=ctx.frame_index,
                        track_serial=None,
                        zone_id=None,
                        dedupe_key=key,
                        evidence_frame_indices=(
                            state.peak_frame if state.peak_frame is not None else ctx.frame_index,
                        ),
                    )
                )
        else:
            if state.inside:
                state.inside = False
                if state.emitted and state.emitted_key:
                    out.resolutions.append(RuleResolution(state.emitted_key, ctx.pts_s, ctx.frame_index))
                    state.last_resolved_pts = ctx.pts_s
                state.since_pts = None
                state.since_frame = None
                state.peak = 0.0
                state.peak_frame = None


def load_zone_config(path: str | Path) -> tuple[dict[str, ZoneGeometry], dict[str, str]]:
    """Read zones from rules.yaml. Returns (geometries, descriptions)."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    zones: dict[str, ZoneGeometry] = {}
    descriptions: dict[str, str] = {}
    for entry in data.get("zones", []):
        zone = zone_from_config(entry)
        if zone.zone_id in zones:
            raise ValueError(f"duplicate zone id {zone.zone_id!r}")
        zones[zone.zone_id] = zone
        descriptions[zone.zone_id] = str(entry.get("description", ""))
    return zones, descriptions


def load_rules(path: str | Path) -> list[RuleDefinition]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    rules: list[RuleDefinition] = []
    seen: set[str] = set()
    for entry in data.get("rules", []):
        try:
            rule = RuleDefinition(
                key=str(entry["key"]),
                version=int(entry.get("version", 1)),
                name=str(entry["name"]),
                rule_type=str(entry["rule_type"]),  # type: ignore[arg-type]
                severity=str(entry.get("severity", "medium")),
                enabled=bool(entry.get("enabled", True)),
                description=str(entry.get("description", "")),
                params=dict(entry.get("params", {})),
            )
        except KeyError as exc:
            raise ValueError(f"rule config is missing key {exc.args[0]!r}") from exc
        if rule.key in seen:
            raise ValueError(f"duplicate rule key {rule.key!r}")
        seen.add(rule.key)
        rules.append(rule)
    if not rules:
        raise ValueError(f"no rules found in {path}")
    return rules


def build_engine(path: str | Path) -> RuleEngine:
    zones, descriptions = load_zone_config(path)
    rules = load_rules(path)
    return RuleEngine(rules, zones, extra_zones=descriptions)
