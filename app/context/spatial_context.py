"""Geometry helpers for zones, in either image pixels or geographic coordinates.

Two coordinate spaces exist in this project and are never mixed:

- image space: pixel `(x, y)` measured from the top-left of the source frame.
- geo space: `(lon, lat)` in WGS84 degrees.

A zone declares which one it lives in. Shapely only ever sees `(x, y)` pairs; the
caller supplies the correct pair per space. Distances in geo space use a haversine
approximation on a spherical Earth (adequate at the scale of a few hundred metres,
and it is a prototype default, not a survey-grade measurement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from shapely.geometry import Point, Polygon

Space = Literal["image", "geo"]
EARTH_RADIUS_M = 6371008.8


@dataclass(frozen=True)
class ZoneGeometry:
    """A closed polygon plus the space it is expressed in."""

    zone_id: str
    space: Space
    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError(f"zone {self.zone_id!r} needs at least 3 points, got {len(self.points)}")

    @property
    def polygon(self) -> Polygon:
        return Polygon(self.points)

    def contains(self, x: float, y: float) -> bool:
        """True when the point is inside or on the boundary of the zone."""
        return self.polygon.covers(Point(x, y))

    def contains_geo(self, lon: float, lat: float) -> bool:
        if self.space != "geo":
            raise ValueError(f"zone {self.zone_id!r} is in {self.space} space, not geo")
        return self.contains(lon, lat)

    def contains_pixel(self, x: float, y: float) -> bool:
        if self.space != "image":
            raise ValueError(f"zone {self.zone_id!r} is in {self.space} space, not image")
        return self.contains(x, y)

    def area(self) -> float:
        """Degrees^2 for geo zones, pixels^2 for image zones."""
        return float(self.polygon.area)


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in metres between two WGS84 points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def polygon_center(points: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    centroid = Polygon(points).centroid
    return (float(centroid.x), float(centroid.y))


def zone_from_config(entry: dict) -> ZoneGeometry:
    """Build a zone from a rules.yaml entry, validating loudly."""
    try:
        zone_id = str(entry["id"])
        space = str(entry["space"])
        raw_points = entry["points"]
    except KeyError as exc:
        raise ValueError(f"zone config is missing key {exc.args[0]!r}") from exc
    if space not in ("image", "geo"):
        raise ValueError(f"zone {zone_id!r} has unknown space {space!r}")
    points = tuple((float(x), float(y)) for x, y in raw_points)
    return ZoneGeometry(zone_id=zone_id, space=space, points=points)
