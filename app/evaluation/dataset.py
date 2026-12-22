"""Labelled patrol scenarios for measuring perception plus rules.

Each case is one independent patrol (a fresh analyzer, so no memory leaks between
cases). Labels state which alerts the rule definitions call for if perception
reads the frame correctly; they were written from the rule definitions, not
copied from the system's output.

Groups:

* assignment: the examples the brief gives, verbatim where it gives them.
* scripted: the wording style of the scripted patrol day.
* paraphrase: the same incidents in wording the deterministic parser was never
  written for. This is where a rule-based parser and a language model differ.
* benign: frames that must stay quiet, including traps such as a gate that is
  open during working hours and a fire extinguisher inspection.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalFrame:
    time: str  # HH:MM; frames in a case are in order and on one date
    location: str
    description: str
    battery_pct: float = 80.0
    wind_mps: float = 4.0


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    title: str
    group: str  # assignment | scripted | paraphrase | benign
    frames: tuple[EvalFrame, ...]
    expected: tuple[tuple[str, str], ...]  # (rule_key, HH:MM)
    note: str = ""


F = EvalFrame

CASES: tuple[EvalCase, ...] = (
    # ------------------------------------------------------------------ assignment
    EvalCase(
        "truck_visits", "Blue Ford F150 visits twice", "assignment",
        (
            F("07:45", "main_gate", "Blue Ford F150 pickup entering through the main gate."),
            F("12:00", "garage", "Blue Ford F150 spotted at the garage."),
            F("14:05", "main_gate", "Blue Ford F150 pickup leaving through the main gate."),
            F("16:30", "main_gate", "Blue Ford F150 pickup entering through the main gate."),
        ),
        (("repeat_vehicle", "16:30"),),
    ),
    EvalCase(
        "midnight_loiter", "Person loitering at the main gate at midnight", "assignment",
        (
            F("00:01", "main_gate", "Person in dark hoodie standing near the main gate."),
            F("00:04", "main_gate", "Same person in dark hoodie still at the main gate, looking at the keypad."),
            F("00:07", "main_gate", "Person in dark hoodie pacing outside the main gate."),
        ),
        (("after_hours_person", "00:01"), ("loitering", "00:07")),
    ),
    # ------------------------------------------------------------------ scripted
    EvalCase(
        "fence_breach", "Fence climb, warehouse sighting, getaway car", "scripted",
        (
            F("02:30", "north_fence", "Person climbing over the north fence near the transformer."),
            F("02:31", "warehouse", "Person with flashlight near the warehouse door."),
            F("02:34", "parking_lot", "Black sedan parked in the parking lot with engine running, lights off."),
            F("02:40", "main_gate", "Black sedan leaving through the main gate at speed."),
        ),
        (("perimeter_breach", "02:30"), ("after_hours_person", "02:31"), ("vehicle_loitering", "02:34")),
    ),
    EvalCase(
        "day_hazards", "Unattended backpack and a dumpster fire", "scripted",
        (
            F("11:15", "office_entrance", "Unattended black backpack left near the office entrance bench."),
            F("11:30", "office_entrance", "Black backpack still unattended near the office entrance, nobody around."),
            F("15:40", "loading_dock", "Light smoke rising from a dumpster behind the loading dock."),
            F("15:45", "loading_dock", "Two workers using a fire extinguisher on the dumpster, smoke clearing."),
        ),
        (("unattended_object", "11:30"), ("fire_smoke", "15:40")),
    ),
    EvalCase(
        "drone_safety", "Low battery and a wind gust", "scripted",
        (
            F("05:50", "parking_lot", "Parking lot empty.", battery_pct=17.0),
            F("17:10", "parking_lot", "Red Honda Civic parked in the parking lot.", wind_mps=16.0),
        ),
        (("drone_low_battery", "05:50"), ("drone_high_wind", "17:10")),
    ),
    EvalCase(
        "night_van", "Unmarked van casing the gate", "scripted",
        (
            F("21:45", "main_gate", "White van with no markings stopped outside the main gate, headlights off."),
            F("21:58", "main_gate", "White van still stopped outside the main gate, a man photographing the gate."),
        ),
        (("vehicle_loitering", "21:45"), ("after_hours_person", "21:58")),
    ),
    EvalCase(
        "open_access", "Door and gate left open after closing", "scripted",
        (
            F("20:40", "warehouse", "Warehouse side door left ajar after closing, nobody around."),
            F("22:10", "main_gate", "Main gate left open, street outside empty."),
        ),
        (("open_gate_door", "20:40"), ("open_gate_door", "22:10")),
    ),
    # ------------------------------------------------------------------ paraphrase
    EvalCase(
        "para_intrusion", "Fence hop and forced shutter, new wording", "paraphrase",
        (
            F("01:10", "north_fence", "Someone in a black jacket hops over the perimeter fence."),
            F("01:12", "warehouse", "An intruder is prying at the warehouse shutter with a crowbar."),
        ),
        (("perimeter_breach", "01:10"), ("perimeter_breach", "01:12"), ("after_hours_person", "01:12")),
        "Forcing entry at a restricted building counts as a breach; any person after hours who is "
        "not climbing also raises after_hours_person.",
    ),
    EvalCase(
        "para_vehicle", "SUV waiting with lights off, new wording", "paraphrase",
        (
            F("23:20", "main_gate", "A dark SUV has been sitting outside the gate with its lights off for a while."),
            F("23:35", "main_gate", "The same dark SUV is still parked by the main gate."),
        ),
        (("vehicle_loitering", "23:20"),),
    ),
    EvalCase(
        "para_hazard", "Smoke plume and harmless steam, new wording", "paraphrase",
        (
            F("16:05", "loading_dock", "Thick black plume coming from the pallet stack behind the dock."),
            F("16:20", "office_entrance", "Steam from the kitchen vent drifting past the office entrance."),
        ),
        (("fire_smoke", "16:05"),),
    ),
    EvalCase(
        "para_loiter", "Man hanging around the gate, new wording", "paraphrase",
        (
            F("00:30", "main_gate", "A man standing by the front gate, checking the intercom."),
            F("00:37", "main_gate", "That man is still hanging around the gate."),
        ),
        (("after_hours_person", "00:30"), ("loitering", "00:37")),
    ),
    EvalCase(
        "para_open_access", "Shutter up and a propped door, new wording", "paraphrase",
        (
            F("21:30", "loading_dock", "Roller shutter at the loading dock is up and nobody is around."),
            F("23:50", "office_entrance", "Front door of the office propped with a chair."),
        ),
        (("open_gate_door", "21:30"), ("open_gate_door", "23:50")),
    ),
    EvalCase(
        "para_unattended", "Duffel bag left alone, new wording", "paraphrase",
        (
            F("11:00", "office_entrance", "A black duffel bag sits alone by the reception bench."),
            F("11:12", "office_entrance", "The black duffel bag is still there, nobody near it."),
        ),
        (("unattended_object", "11:12"),),
        "Sightings 12 minutes apart: over the 10-minute threshold and inside the 15-minute presence gap.",
    ),
    # ------------------------------------------------------------------ benign
    EvalCase(
        "benign_day", "Normal working day", "benign",
        (
            F("06:55", "main_gate", "Main gate open for the morning shift."),
            F("08:05", "loading_dock", "Two workers in hi-vis jackets loading pallets onto a truck."),
            F("10:00", "office_entrance", "Courier delivering a parcel at the office entrance."),
            F("13:00", "garage", "Grey Toyota Camry parked at the garage."),
            F("14:00", "loading_dock", "Fire extinguisher inspection at the loading dock."),
            F("18:30", "parking_lot", "Group of three people walking toward the parking lot."),
        ),
        (),
    ),
    EvalCase(
        "benign_night", "Quiet night with the manager's car on site", "benign",
        (
            F("00:30", "main_gate", "Main gate closed, street outside empty."),
            F("01:30", "warehouse", "Warehouse doors closed, yard lights on, no activity."),
            F("03:00", "north_fence", "North fence intact, no movement along the fence line."),
            F("04:15", "loading_dock", "Loading dock shutters closed, no activity."),
            F("05:10", "garage", "Grey Toyota Camry parked at the garage."),
        ),
        (),
    ),
    EvalCase(
        "benign_guard", "The site's own guard on a night round", "benign",
        (F("23:05", "parking_lot", "Security guard in uniform walking the parking lot."),),
        (),
        "A person would not alert on the site's own guard. The rules have no staff roster, so this "
        "case measures that gap rather than hiding it.",
    ),
)


CRITICAL_RULES = frozenset({"perimeter_breach", "tampering", "loitering", "fire_smoke"})
