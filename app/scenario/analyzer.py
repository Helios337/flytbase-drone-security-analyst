"""Stateful patrol analysis: entity memory plus security and safety rules.

The analyzer sees one frame at a time, in order, the way a live feed arrives.
It keeps a memory of every entity it has seen (first and last sighting, where,
how many separate visits, how long it has been at its current spot) and
evaluates rules against that memory, so an alert can say "entered twice
today" or "loitering since 00:01" rather than describing a single frame.

Rules are deterministic and every alert carries the reason it fired and a
recommended response. The language model never raises or clears an alert.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from app.scenario.perception import Observation
from app.scenario.site import DEFAULT_SITE, SiteConfig

SEVERITY_ORDER = ("info", "low", "medium", "high", "critical")
# Bump when a rule changes what it raises, so stored demo runs are rebuilt.
RULES_VERSION = "2"
# Safety faults abort the patrol and send the drone home without waiting for an operator.
AUTO_RETURN_RULES = ("drone_low_battery", "drone_high_wind")
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd"}


def ordinal(n: int) -> str:
    return ORDINAL.get(n, f"{n}th")


def hhmm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


@dataclass
class FrameInput:
    frame_no: int
    ts: datetime
    location: str
    description: str
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass
class EntityState:
    key: str
    category: str
    label: str
    first_seen: datetime
    last_seen: datetime
    last_location: str
    locations: list[str] = field(default_factory=list)
    sightings: int = 0
    visits: list[datetime] = field(default_factory=list)
    dwell_start: datetime | None = None
    dwell_location: str | None = None
    on_site: bool = False


@dataclass
class DetectionOut:
    observation: Observation
    label: str
    entity_key: str
    location: str
    visit_no: int | None
    note: str


@dataclass
class AlertOut:
    rule_key: str
    category: str  # security | safety
    severity: str
    location: str
    entity_key: str
    message: str
    reason: str
    recommendation: str


@dataclass
class FrameResult:
    frame: FrameInput
    detections: list[DetectionOut]
    logs: list[str]
    alerts: list[AlertOut]
    analysis: str


ACTION_PHRASE = {
    "entering": "entering",
    "exiting": "leaving",
    "parked": "parked",
    "stopped": "stopped",
    "standing": "standing",
    "walking": "walking",
    "running": "running",
    "loitering": "loitering",
    "climbing": "climbing the fence",
    "tampering": "tampering",
    "surveilling": "observing the site",
    "carrying": "carrying items",
    "unloading": "unloading",
    "loading": "loading",
    "delivering": "making a delivery",
    "left_behind": "left unattended",
    "active": "active",
    "subsiding": "subsiding",
    "open": "open",
}

RECOMMENDATIONS = {
    "perimeter_breach": (
        "Treat as an active intrusion: notify the security lead and local police, keep the drone "
        "on station over the breach point with continuous recording, and sweep the restricted "
        "buildings nearby."
    ),
    "loitering": (
        "Dispatch the on-site guard to {location}, keep the drone hovering with the subject in "
        "frame, and use the speaker to issue a warning. Escalate to police if entry is attempted."
    ),
    "after_hours_person": (
        "Verify against the access roster. If nobody is authorised, send the guard to "
        "{location} and keep the drone tracking the person."
    ),
    "tampering": (
        "Possible tampering at {location}: alert the guard immediately and check the access "
        "control log and cameras for that point."
    ),
    "after_hours_vehicle": (
        "Capture the plate on the next pass, check it against known vehicles, and send the guard "
        "if it stays. Log the vehicle for morning review."
    ),
    "vehicle_loitering": (
        "A vehicle waiting outside the site after hours is a classic pre-intrusion pattern. Hold "
        "the drone overhead, record the plate and occupants, and alert the guard."
    ),
    "repeat_vehicle": (
        "Confirm the vehicle is expected (staff, contractor or delivery). If not, add it to the "
        "watchlist so future visits alert immediately."
    ),
    "unattended_object": (
        "Keep people away from {location} and send the guard to inspect from a distance. If the "
        "owner cannot be found, follow the suspicious-item procedure."
    ),
    "fire_smoke": (
        "Possible fire at {location}: call the fire brigade, trigger the site alarm, and keep the "
        "drone overhead to guide responders."
    ),
    "open_gate_door": (
        "Send the night guard to {location} to check that nobody went through and to secure it. "
        "Keep the drone over the opening with the spotlight on until it is closed."
    ),
    "drone_low_battery": (
        "The drone was sent back to the dock automatically (a safety action that needs no "
        "approval). The next scheduled patrol covers the gap; check battery health if it recurs."
    ),
    "drone_high_wind": (
        "The patrol was aborted and the drone returned to the dock automatically. Resume when the "
        "wind drops back under the limit."
    ),
}


class PatrolAnalyzer:
    def __init__(self, site: SiteConfig = DEFAULT_SITE) -> None:
        self.site = site
        self.entities: dict[str, EntityState] = {}
        self._last_alert: dict[tuple[str, str], datetime] = {}
        # Most recent intrusion (time, location key, entity key), used to link later sightings.
        self._last_breach: tuple[datetime, str, str] | None = None
        self._frames_seen = 0

    # ------------------------------------------------------------------
    def location_name(self, key: str) -> str:
        location = self.site.location(key)
        return location.name if location else (key.replace("_", " ").title() if key else "Unknown")

    def _cooldown_ok(self, rule_key: str, entity_key: str, ts: datetime) -> bool:
        last = self._last_alert.get((rule_key, entity_key))
        if last is not None and ts - last < timedelta(minutes=self.site.alert_cooldown_minutes):
            return False
        self._last_alert[(rule_key, entity_key)] = ts
        return True

    def _update_entity(
        self, observation: Observation, key: str, location: str, ts: datetime
    ) -> tuple[EntityState, int | None]:
        state = self.entities.get(key)
        gap = timedelta(minutes=self.site.presence_gap_minutes)
        if state is None:
            state = EntityState(
                key=key, category=observation.category, label=observation.label,
                first_seen=ts, last_seen=ts, last_location=location,
            )
            self.entities[key] = state
        # A vehicle starts a new visit the first time it is seen and whenever it
        # reappears after it was seen leaving. A vehicle parked all day is one visit.
        if observation.category == "vehicle":
            if not state.on_site:
                state.visits.append(ts)
            state.on_site = observation.action != "exiting"

        # Dwell: continuous presence at one location with no gap longer than the presence gap.
        if (
            state.dwell_location != location
            or state.dwell_start is None
            or ts - state.last_seen > gap
            or observation.action in ("exiting",)
        ):
            state.dwell_start = ts
            state.dwell_location = location
        state.last_seen = ts
        state.last_location = location
        state.sightings += 1
        if location not in state.locations:
            state.locations.append(location)
        state.label = observation.label
        visit_no = len(state.visits) if observation.category == "vehicle" and state.visits else None
        return state, visit_no

    # ------------------------------------------------------------------
    def process(self, frame: FrameInput, observations: list[Observation]) -> FrameResult:
        self._frames_seen += 1
        site = self.site
        location = frame.location
        where = self.location_name(location)
        after_hours = site.is_after_hours(frame.ts.time())
        place = site.location(location)
        restricted = bool(place and place.restricted)
        at = hhmm(frame.ts)

        detections: list[DetectionOut] = []
        logs: list[str] = []
        alerts: list[AlertOut] = []
        notes: list[str] = []

        def alert(rule: str, severity: str, entity: str, message: str, reason: str,
                  category: str = "security") -> None:
            if not self._cooldown_ok(rule, entity, frame.ts):
                return
            alerts.append(
                AlertOut(
                    rule_key=rule, category=category, severity=severity, location=location,
                    entity_key=entity, message=message, reason=reason,
                    recommendation=RECOMMENDATIONS[rule].format(location=where.lower()),
                )
            )

        people_here = any(o.category == "person" for o in observations)
        keys_this_frame: set[str] = set()
        for observation in observations:
            key = observation.entity_key(location)
            # Two separately described people (or vehicles) in one frame are two entities.
            suffix = 2
            base = key
            while key in keys_this_frame:
                key = f"{base}#{suffix}"
                suffix += 1
            keys_this_frame.add(key)
            state, visit_no = self._update_entity(observation, key, location, frame.ts)
            label = observation.label
            action = ACTION_PHRASE.get(observation.action or "", "")
            dwell_min = (frame.ts - state.dwell_start).total_seconds() / 60 if state.dwell_start else 0

            context: list[str] = []
            if observation.category == "vehicle":
                known = site.known_vehicle(key)
                if visit_no and visit_no > 1:
                    first_times = ", ".join(hhmm(v) for v in state.visits[:-1])
                    context.append(f"{ordinal(visit_no)} visit today (earlier: {first_times})")
                elif state.sightings > 1:
                    context.append(f"on site since {hhmm(state.visits[-1] if state.visits else state.first_seen)}")
                if known:
                    context.append(f"known vehicle: {known.owner}")
            elif observation.category in ("person", "object") and dwell_min >= 1:
                context.append(f"here for {dwell_min:.0f} min since {hhmm(state.dwell_start)}")
            if after_hours and observation.category in ("person", "vehicle"):
                context.append("after hours")
            if (
                observation.category == "person"
                and self._last_breach is not None
                and self._last_breach[2] != key
                and self._last_breach[1] != location
                and timedelta(0) < frame.ts - self._last_breach[0] <= timedelta(minutes=15)
            ):
                context.append(
                    f"possibly the intruder from {self.location_name(self._last_breach[1])} at "
                    f"{hhmm(self._last_breach[0])} (inference)"
                )
            note = "; ".join(context)

            verb = f" {action}" if action else " spotted"
            log = f"{label}{verb} at {where}, {at}."
            if note:
                log = log[:-1] + f" ({note})."
            logs.append(log)
            detections.append(DetectionOut(observation, label, key, location, visit_no, note))
            notes.append(log)

            # ---------------- security rules ----------------
            if observation.category == "person":
                subject = label
                if observation.action in ("climbing",) or (
                    observation.action == "tampering" and restricted
                ):
                    verb = "breaching the perimeter" if observation.action == "climbing" else "forcing entry"
                    self._last_breach = (frame.ts, location, key)
                    alert(
                        "perimeter_breach", "critical", key,
                        f"{subject} {verb} at {where}, {at}.",
                        f"Action '{observation.action}' at {'restricted ' if restricted else ''}location "
                        f"{where}.",
                    )
                elif observation.action == "tampering":
                    alert("tampering", "high", key, f"{subject} tampering at {where}, {at}.",
                          "Tampering action reported in the frame.")
                if dwell_min >= site.loiter_minutes and observation.action not in ("exiting",):
                    severity = "critical" if after_hours else "high"
                    alert(
                        "loitering", severity, key,
                        f"{subject} loitering at {where}, {hhmm(state.dwell_start)} "
                        f"({dwell_min:.0f} min so far).",
                        f"Same person seen continuously at {where} for {dwell_min:.0f} min "
                        f"(threshold {site.loiter_minutes:.0f} min)"
                        + (", outside operating hours." if after_hours else "."),
                    )
                elif observation.action == "loitering" and after_hours:
                    alert(
                        "loitering", "high", key,
                        f"{subject} loitering at {where}, {at}.",
                        "Loitering reported outside operating hours.",
                    )
                if after_hours and observation.action not in ("climbing",):
                    hostile = observation.action in ("surveilling", "loitering", "running", "tampering")
                    alert(
                        "after_hours_person", "high" if (restricted or hostile) else "medium", key,
                        f"{subject} on site after hours at {where}, {at}.",
                        f"Person detected at {at}; the site is open "
                        f"{site.open_from:%H:%M}-{site.open_until:%H:%M}.",
                    )

            if observation.category == "vehicle":
                known = site.known_vehicle(key)
                if visit_no and visit_no >= 2 and observation.action in ("entering", None, "parked", "stopped"):
                    times = ", ".join(hhmm(v) for v in state.visits)
                    word = {2: "twice", 3: "three times"}.get(visit_no, f"{visit_no} times")
                    if observation.action == "entering":
                        message = f"{label} entered {word} today ({times})."
                    else:
                        message = (
                            f"{label} back at the site: {ordinal(visit_no)} separate visit today "
                            f"({times})."
                        )
                    severity = "low" if known else ("high" if after_hours else "medium")
                    alert(
                        "repeat_vehicle", severity, f"{key}#visit{visit_no}", message,
                        f"A vehicle matching '{label}' started {visit_no} separate visits today; "
                        "the match is by description (colour, make, model, type), not by plate.",
                    )
                if after_hours and not known and observation.action != "exiting":
                    suspicious = {"engine running", "lights off", "headlights off", "no markings", "no plates"}
                    flags = sorted(suspicious.intersection(observation.attributes))
                    if dwell_min >= site.vehicle_loiter_minutes or (
                        observation.action in ("stopped", "parked") and flags
                    ):
                        alert(
                            "vehicle_loitering", "high", key,
                            f"{label} waiting at {where} after hours, {hhmm(state.dwell_start)}"
                            + (f" ({', '.join(flags)})" if flags else "") + ".",
                            (f"Unknown vehicle stationary at {where} for {dwell_min:.0f} min after hours"
                             if dwell_min >= 1 else f"Unknown vehicle stopped at {where} after hours")
                            + (f"; indicators: {', '.join(flags)}" if flags else "") + ".",
                        )
                    else:
                        alert(
                            "after_hours_vehicle", "medium", key,
                            f"Unknown {label[:1].lower() + label[1:]} on site after hours at {where}, {at}.",
                            "Vehicle not on the known-vehicle list, seen outside operating hours.",
                        )

            if observation.category == "object" and observation.action == "left_behind":
                if dwell_min >= site.unattended_minutes and not people_here:
                    alert(
                        "unattended_object", "medium", key,
                        f"{label} unattended at {where} since {hhmm(state.dwell_start)} "
                        f"({dwell_min:.0f} min).",
                        f"Object stationary for {dwell_min:.0f} min with nobody nearby "
                        f"(threshold {site.unattended_minutes:.0f} min).",
                    )

            if observation.category == "hazard" and observation.object_type in ("fire", "smoke") and (
                observation.action != "subsiding"
            ):
                alert(
                    "fire_smoke", "critical", key,
                    f"{label} detected at {where}, {at}.",
                    f"{observation.object_type.title()} reported in the frame.", category="safety",
                )

            if observation.category == "access" and observation.action == "open" and after_hours:
                alert(
                    "open_gate_door", "high" if restricted else "medium", key,
                    f"{label} left open at {where} after hours, {at}.",
                    f"{label} reported open at {at}; the site closes at {site.open_until:%H:%M}"
                    + (" and this is a restricted area." if restricted else "."),
                )

        # ---------------- drone safety rules (telemetry) ----------------
        battery = frame.telemetry.get("battery_pct")
        if isinstance(battery, (int, float)) and battery < site.low_battery_pct:
            alert(
                "drone_low_battery", "high", "drone",
                f"Drone battery low ({battery:.0f}%) at {where}, {at}; returning to dock.",
                f"Battery {battery:.0f}% is below {site.low_battery_pct:.0f}%.", category="safety",
            )
        wind = frame.telemetry.get("wind_mps")
        if isinstance(wind, (int, float)) and wind > site.high_wind_mps:
            alert(
                "drone_high_wind", "medium", "drone",
                f"High wind {wind:.0f} m/s at {where}, {at}; patrol aborted, returning to dock.",
                f"Wind {wind:.0f} m/s exceeds {site.high_wind_mps:.0f} m/s.", category="safety",
            )

        if notes:
            analysis = " ".join(notes)
        else:
            analysis = f"{where} clear at {at}: no people, vehicles or hazards reported."
        return FrameResult(frame, detections, logs, alerts, analysis)

    # ------------------------------------------------------------------
    def entity_table(self) -> list[dict[str, Any]]:
        rows = []
        for state in sorted(self.entities.values(), key=lambda s: s.first_seen):
            rows.append(
                {
                    "entity_key": state.key,
                    "category": state.category,
                    "label": state.label,
                    "first_seen": state.first_seen.isoformat(),
                    "last_seen": state.last_seen.isoformat(),
                    "sightings": state.sightings,
                    "visits": len(state.visits),
                    "visit_times": [hhmm(v) for v in state.visits],
                    "locations": [self.location_name(loc) for loc in state.locations],
                }
            )
        return rows
