"""A simulated 24-hour patrol day at the default property.

Frames are text descriptions with telemetry, which is the input format the
assignment specifies. The day is scripted to exercise every rule with both
positive and negative cases: routine checkpoints that must stay quiet, staff
vehicles that must not alert, and the incidents the brief names (a blue Ford
F150 entering twice, a person loitering at the main gate at midnight), plus
emergencies (fence breach, smoke) and drone safety limits.

Telemetry is generated deterministically: the drone flies from checkpoint to
checkpoint, battery drains in flight and recharges on the dock, and wind
follows a fixed daily profile. The same input always yields the same output,
which is what makes the tests meaningful.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from app.scenario.analyzer import FrameInput
from app.scenario.site import DEFAULT_SITE, SiteConfig

PATROL_DATE = datetime(2026, 12, 21)

# (time, location, description). Quiet checkpoint frames are part of the feed on purpose.
SCRIPT: tuple[tuple[str, str, str], ...] = (
    ("00:00", "main_gate", "Main gate closed, street outside empty."),
    ("00:01", "main_gate", "Person in dark hoodie standing near the main gate."),
    ("00:04", "main_gate", "Same person in dark hoodie still at the main gate, looking at the keypad."),
    ("00:07", "main_gate", "Person in dark hoodie pacing outside the main gate."),
    ("00:09", "north_fence", "North fence intact, no movement along the fence line."),
    ("00:12", "main_gate", "Person in dark hoodie walking away from the main gate toward the road."),
    ("01:30", "warehouse", "Warehouse doors closed, yard lights on, no activity."),
    ("02:30", "north_fence", "Person climbing over the north fence near the transformer."),
    ("02:31", "warehouse", "Person with flashlight near the warehouse door."),
    ("02:34", "parking_lot", "Black sedan parked in the parking lot with engine running, lights off."),
    ("02:40", "main_gate", "Black sedan leaving through the main gate at speed."),
    ("04:15", "loading_dock", "Loading dock shutters closed, no activity."),
    ("05:50", "parking_lot", "Parking lot empty."),
    ("06:30", "garage", "Grey Toyota Camry parked at the garage."),
    ("06:55", "main_gate", "Main gate open for the morning shift."),
    ("07:45", "main_gate", "Blue Ford F150 pickup entering through the main gate."),
    ("07:50", "loading_dock", "Blue Ford F150 pickup parked at the loading dock, two workers unloading boxes."),
    ("09:10", "loading_dock", "White delivery van at the loading dock, driver carrying packages."),
    ("09:30", "main_gate", "White delivery van exiting through the main gate."),
    ("11:15", "office_entrance", "Unattended black backpack left near the office entrance bench."),
    ("11:30", "office_entrance", "Black backpack still unattended near the office entrance, nobody around."),
    ("12:00", "garage", "Blue Ford F150 spotted at the garage."),
    ("13:20", "parking_lot", "Red Honda Civic entering the parking lot."),
    ("14:05", "main_gate", "Blue Ford F150 pickup leaving through the main gate."),
    ("15:40", "loading_dock", "Light smoke rising from a dumpster behind the loading dock."),
    ("15:45", "loading_dock", "Two workers using a fire extinguisher on the dumpster, smoke clearing."),
    ("16:30", "main_gate", "Blue Ford F150 pickup entering through the main gate."),
    ("17:10", "parking_lot", "Red Honda Civic parked in the parking lot."),
    ("18:00", "main_gate", "Red Honda Civic exiting through the main gate."),
    ("19:30", "parking_lot", "Group of three people walking toward the parking lot."),
    ("20:40", "warehouse", "Warehouse side door left ajar after closing, nobody around."),
    ("21:45", "main_gate", "White van with no markings stopped outside the main gate, headlights off."),
    ("21:58", "main_gate", "White van still stopped outside the main gate, a man photographing the gate."),
    ("23:30", "main_gate", "Main gate closed, street outside empty."),
)

_LOW_BATTERY_AT = {"05:50": 17.0}


def _wind(at: datetime) -> float:
    hour = at.hour + at.minute / 60
    base = 4.0 + 3.0 * math.sin((hour - 9) / 24 * 2 * math.pi)
    if 16.8 <= hour <= 17.5:
        base += 9.5  # afternoon gust front
    return round(base, 1)


def build_frames(site: SiteConfig = DEFAULT_SITE, date: datetime = PATROL_DATE) -> list[FrameInput]:
    frames: list[FrameInput] = []
    battery = 100.0
    previous: datetime | None = None
    for number, (clock, location, description) in enumerate(SCRIPT, start=1):
        hour, minute = (int(part) for part in clock.split(":"))
        ts = date + timedelta(hours=hour, minutes=minute)
        if previous is not None:
            gap_min = (ts - previous).total_seconds() / 60
            # A gap longer than 20 minutes means the drone docked and recharged before this
            # sortie; inside a sortie the battery drains about 2.4% a minute of flight.
            battery = 97.0 if gap_min > 20 else battery - 2.4 * gap_min
        if clock in _LOW_BATTERY_AT:
            # The long pre-dawn sweep is scripted to end on a low battery, to exercise the rule.
            battery = _LOW_BATTERY_AT[clock]
        battery = max(5.0, round(battery, 1))
        place = site.location(location)
        lat, lon = (place.lat, place.lon) if place else (site.dock.lat, site.dock.lon)
        heading = 0.0
        if frames:
            prev = frames[-1].telemetry
            heading = round(
                (math.degrees(math.atan2(lon - prev["lon"], lat - prev["lat"])) + 360) % 360, 1
            )
        frames.append(
            FrameInput(
                frame_no=number,
                ts=ts,
                location=location,
                description=description,
                telemetry={
                    "lat": lat,
                    "lon": lon,
                    "altitude_m": 35.0 if location in ("main_gate", "north_fence") else 45.0,
                    "heading_deg": heading,
                    "battery_pct": battery,
                    "wind_mps": _wind(ts),
                    "mode": "patrol",
                },
            )
        )
        previous = ts
    return frames
