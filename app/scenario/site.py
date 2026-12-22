"""The monitored property: named locations, operating hours and known vehicles.

These are operator settings. A real deployment would load them per site; the
prototype ships one property so every rule has concrete context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time


@dataclass(frozen=True)
class Location:
    key: str
    name: str
    lat: float
    lon: float
    restricted: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class KnownVehicle:
    entity_key: str
    owner: str


@dataclass(frozen=True)
class SiteConfig:
    name: str
    dock: Location
    locations: tuple[Location, ...]
    open_from: time = time(6, 0)
    open_until: time = time(20, 0)
    known_vehicles: tuple[KnownVehicle, ...] = ()
    # Rule thresholds. Each is an operator default, stated where it is used.
    loiter_minutes: float = 5.0
    vehicle_loiter_minutes: float = 10.0
    unattended_minutes: float = 10.0
    presence_gap_minutes: float = 15.0
    alert_cooldown_minutes: float = 60.0
    low_battery_pct: float = 25.0
    high_wind_mps: float = 12.0
    extra: dict[str, str] = field(default_factory=dict)

    def location(self, key: str) -> Location | None:
        for location in self.locations:
            if location.key == key:
                return location
        return None

    def is_after_hours(self, at: time) -> bool:
        return not (self.open_from <= at < self.open_until)

    def known_vehicle(self, entity_key: str) -> KnownVehicle | None:
        for vehicle in self.known_vehicles:
            if vehicle.entity_key == entity_key:
                return vehicle
        return None

    def match_location(self, text: str) -> str | None:
        """Location key named in free text, longest alias first."""
        lowered = text.lower()
        candidates: list[tuple[int, str]] = []
        for location in self.locations:
            for alias in (location.name.lower(), location.key.replace("_", " "), *location.aliases):
                if alias and alias in lowered:
                    candidates.append((len(alias), location.key))
        if not candidates:
            return None
        return max(candidates)[1]


DEFAULT_SITE = SiteConfig(
    name="Greenfield Logistics Yard",
    dock=Location("dock", "Drone dock", 18.52046, 73.85674),
    locations=(
        Location("main_gate", "Main gate", 18.52080, 73.85610, restricted=False,
                 aliases=("gate", "front gate", "entrance gate")),
        Location("parking_lot", "Parking lot", 18.52060, 73.85700, aliases=("parking", "car park")),
        Location("garage", "Garage", 18.52030, 73.85720, aliases=("garage bay",)),
        Location("loading_dock", "Loading dock", 18.52010, 73.85660, restricted=True,
                 aliases=("loading bay", "dock area", "dumpster")),
        Location("warehouse", "Warehouse", 18.52020, 73.85640, restricted=True,
                 aliases=("warehouse door", "storage building")),
        Location("office_entrance", "Office entrance", 18.52050, 73.85640,
                 aliases=("office", "reception", "front door")),
        Location("north_fence", "North fence", 18.52110, 73.85660, restricted=True,
                 aliases=("perimeter fence", "fence", "fence line", "transformer")),
    ),
    known_vehicles=(
        KnownVehicle("vehicle:grey-toyota-camry", "Site manager"),
    ),
)
