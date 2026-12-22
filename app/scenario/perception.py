"""Turn one text frame description into structured observations.

Two implementations share one output type:

* `parse_description` is a deterministic parser. It is fast, needs no key,
  and is what the tests pin down. It understands colours, vehicle makes and
  models, people and groups, carried objects, hazards, actions and attire.
* `extract_with_llm` asks the language model for the same structure. It is
  used for free-form operator input, where phrasing is unpredictable, and
  falls back to the parser on any failure.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.llm.client import LLMClient, LLMError

logger = logging.getLogger(__name__)

COLORS = (
    "black", "white", "grey", "gray", "silver", "blue", "navy", "red", "maroon", "green",
    "yellow", "orange", "brown", "beige", "dark", "light",
)
COLOR_CANON = {"gray": "grey", "navy": "blue", "maroon": "red"}

MAKES: dict[str, dict[str, str]] = {
    # make -> {model alias: canonical model}
    "ford": {"f150": "F150", "f-150": "F150", "f 150": "F150", "transit": "Transit",
             "ranger": "Ranger", "explorer": "Explorer", "mustang": "Mustang"},
    "toyota": {"camry": "Camry", "corolla": "Corolla", "hilux": "Hilux", "rav4": "RAV4",
               "innova": "Innova", "fortuner": "Fortuner"},
    "honda": {"civic": "Civic", "accord": "Accord", "cr-v": "CR-V", "city": "City"},
    "tesla": {"model 3": "Model 3", "model y": "Model Y"},
    "chevrolet": {"silverado": "Silverado"},
    "mercedes": {"sprinter": "Sprinter"},
    "mahindra": {"scorpio": "Scorpio", "thar": "Thar", "bolero": "Bolero"},
    "maruti": {"swift": "Swift", "ertiga": "Ertiga"},
    "hyundai": {"creta": "Creta", "i20": "i20"},
}
MODEL_TYPE = {"F150": "pickup", "Ranger": "pickup", "Hilux": "pickup", "Silverado": "pickup",
              "Transit": "van", "Sprinter": "van"}
# Bump when parsing changes what a description yields, so stored demo runs are rebuilt.
PERCEPTION_VERSION = "2"

MAKE_DISPLAY = {"bmw": "BMW"}
TYPE_DISPLAY = {"suv": "SUV"}

VEHICLE_WORDS = {
    "pickup truck": "pickup", "pickup": "pickup", "pick-up": "pickup", "box truck": "truck",
    "truck": "truck", "lorry": "truck", "trailer": "truck", "sedan": "sedan", "suv": "suv",
    "hatchback": "car", "car": "car", "van": "van", "minivan": "van", "bus": "bus",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle",
    "bicycle": "bicycle", "bike": "bicycle", "forklift": "forklift",
}
PERSON_WORDS = {
    "person": 1, "man": 1, "woman": 1, "individual": 1, "intruder": 1, "figure": 1,
    "worker": 1, "guard": 1, "driver": 1, "courier": 1, "visitor": 1, "child": 1,
    "people": 2, "persons": 2, "men": 2, "women": 2, "workers": 2, "group": 3, "crowd": 5,
}
OBJECT_WORDS = {
    "backpack": "backpack", "bag": "bag", "suitcase": "bag", "package": "package",
    "parcel": "package", "box": "package", "boxes": "package", "ladder": "ladder",
    "drone": "drone",
}
# Entry points. They are only observed when the clause says they are open; a
# gate named as a place ("entering through the main gate") is not an observation.
ACCESS_WORDS = {"roller shutter": "shutter", "shutter": "shutter", "gate": "gate",
                "door": "door", "doors": "door", "hatch": "hatch", "window": "window"}
OPEN_STATE = re.compile(r"\b(?:open|opened|ajar|unlocked|unsecured|propped|wide open|left open)\b")
CLOSED_STATE = re.compile(r"\b(?:closed|shut|locked|secured|intact)\b|\bnot open\b")
HAZARD_WORDS = {"smoke": "smoke", "fire": "fire", "flames": "fire", "flame": "fire",
                "flood": "flooding", "water leak": "flooding", "spill": "spill"}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "several": 3, "a couple of": 2, "a pair of": 2}

# Ordered: the first match in a clause wins, so specific verbs come before generic ones.
ACTIONS: tuple[tuple[str, str], ...] = (
    ("climb", "climbing"), ("scal", "climbing"), ("cutting", "tampering"),
    ("tamper", "tampering"), ("forcing", "tampering"), ("break", "tampering"),
    ("loiter", "loitering"), ("pacing", "loitering"), ("lingering", "loitering"),
    ("photograph", "surveilling"), ("filming", "surveilling"), ("peering", "surveilling"),
    ("looking at", "surveilling"), ("watching", "surveilling"),
    ("enter", "entering"), ("arriv", "entering"), ("pulling in", "entering"),
    ("exit", "exiting"), ("leav", "exiting"), ("departing", "exiting"), ("driving away", "exiting"),
    ("walking away", "exiting"),
    ("unload", "unloading"), ("loading", "loading"), ("deliver", "delivering"),
    ("carrying", "carrying"), ("running", "running"), ("fleeing", "running"),
    ("walking", "walking"), ("standing", "standing"), ("waiting", "standing"),
    ("parked", "parked"), ("stopped", "stopped"), ("idling", "stopped"),
    ("left", "left_behind"), ("unattended", "left_behind"), ("abandoned", "left_behind"),
    ("rising", "active"), ("burning", "active"), ("clearing", "subsiding"),
    ("extinguish", "subsiding"),
)
ATTRIBUTE_PATTERNS = (
    "hoodie", "mask", "balaclava", "helmet", "hi-vis", "high-vis", "uniform", "jacket", "flashlight",
    "torch", "backpack", "engine running", "lights off", "headlights off", "no markings",
    "no plates", "at speed", "carrying",
)

CATEGORY_BY_TYPE = {"person": "person", **{v: "vehicle" for v in VEHICLE_WORDS.values()},
                    **{v: "access" for v in ACCESS_WORDS.values()},
                    **{v: "object" for v in OBJECT_WORDS.values()},
                    **{v: "hazard" for v in HAZARD_WORDS.values()}}


ATTIRE_WORDS = ("hoodie", "mask", "balaclava", "uniform", "hi-vis", "high-vis", "helmet", "jacket", "cap")


def _attire(attributes: list[str], color: str | None) -> tuple[str | None, str | None]:
    """(colour, garment) from attributes such as 'hoodie' or 'black balaclava'."""
    for attribute in attributes:
        for word in ATTIRE_WORDS:
            if word in attribute:
                words = attribute.replace(word, " ").split()
                garment_color = next((w for w in words if w in COLORS), None) or color
                return garment_color, word
    return None, None


@dataclass
class Observation:
    category: str  # person | vehicle | object | hazard | access
    object_type: str
    color: str | None = None
    make: str | None = None
    model: str | None = None
    action: str | None = None
    count: int = 1
    attributes: list[str] = field(default_factory=list)
    same_as_before: bool = False

    @property
    def label(self) -> str:
        parts: list[str] = []
        if self.category == "person":
            noun = "Person" if self.count == 1 else f"Group of {self.count} people"
            garment_color, garment = _attire(self.attributes, self.color)
            if garment:
                if self.count > 1 and not garment.endswith("vis"):
                    garment += "s"  # "2 people in dark jackets", "hi-vis" stays as is
                noun += " in " + (f"{garment_color} " if garment_color else "") + garment
            return noun
        if self.category == "access":
            return self.object_type.title()
        if self.color:
            parts.append(self.color)
        if self.make:
            parts.append(MAKE_DISPLAY.get(self.make, self.make.title()))
        if self.model:
            parts.append(self.model)
        if not self.model:
            parts.append(TYPE_DISPLAY.get(self.object_type, self.object_type))
        text = " ".join(parts)
        return text[:1].upper() + text[1:]

    def entity_key(self, location: str | None) -> str:
        if self.category == "vehicle":
            parts = [p for p in (self.color, self.make, (self.model or "").lower() or None) if p]
            if not self.model:
                parts.append(self.object_type)
            return "vehicle:" + "-".join(p.replace(" ", "") for p in parts)
        if self.category == "person":
            garment_color, garment = _attire(self.attributes, self.color)
            if garment:
                return "person:" + "-".join(filter(None, [garment_color, garment]))
            noun = "person" if self.count == 1 else f"group{self.count}"
            return f"person:{noun}@{location or 'unknown'}"
        return f"{self.category}:{self.object_type}" + (f"-{self.color}" if self.color else "") + (
            f"@{location or 'unknown'}"
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clauses(description: str) -> list[str]:
    text = description.lower()
    text = re.sub(r"\bframe\s*\d+\s*:\s*", "", text)
    parts = re.split(r"[;.]|,(?!\d)|\bwhile\b|\bwith\s+(?=(?:a|an|one|two|three)\s)", text)
    return [p.strip() for p in parts if p and p.strip()]


def _word_index(tokens: list[str], start: int, window: int, vocabulary: tuple[str, ...]) -> str | None:
    for i in range(max(0, start - window), start):
        if tokens[i] in vocabulary:
            return tokens[i]
    return None


# Place names and attribute phrases that contain action stems ("loading dock",
# "engine running") are removed before the action is read.
_NON_ACTION_PHRASES = re.compile(
    r"loading (?:dock|bay|area)|parking (?:lot|area)|engine running|lights off|"
    r"headlights off|fire extinguisher|left side|on the left"
)


def _action_for(clause: str) -> str | None:
    text = _NON_ACTION_PHRASES.sub(" ", clause)
    for stem, action in ACTIONS:
        if stem in text:
            return action
    return None


def _count_before(clause: str, position: int) -> int | None:
    prefix = clause[:position].strip()
    match = re.search(r"(\d+)\s*$", prefix)
    if match:
        return int(match.group(1))
    for words, value in NUMBER_WORDS.items():
        if prefix.endswith(words):
            return value
    match = re.search(r"\b(one|two|three|four|five|six|several)\s+\w*\s*$", prefix)
    if match:
        return NUMBER_WORDS[match.group(1)]
    return None


def parse_description(description: str) -> list[Observation]:
    """Deterministic extraction of people, vehicles, objects and hazards."""
    observations: list[Observation] = []
    seen_keys: set[tuple[str, str | None, str | None, str | None]] = set()
    previous_subject: Observation | None = None
    whole = description.lower()
    same = bool(re.search(r"\b(same|again|still)\b", whole))

    for clause in _clauses(description):
        tokens = re.findall(r"[a-z0-9\-]+", clause)
        action = _action_for(clause)
        attributes = [a for a in ATTRIBUTE_PATTERNS if a in clause]
        if "headlights off" in attributes and "lights off" in attributes:
            attributes.remove("lights off")
        found_subject = False

        # Vehicles: make/model first, then generic vehicle words.
        vehicle: Observation | None = None
        for make, models in MAKES.items():
            if make in tokens or any(alias in clause for alias in models):
                model = next((canon for alias, canon in models.items() if alias in clause), None)
                if make not in tokens and model is None:
                    continue
                vtype = MODEL_TYPE.get(model or "", None)
                generic = next((VEHICLE_WORDS[w] for w in VEHICLE_WORDS if re.search(rf"\b{w}\b", clause)), None)
                position = clause.find(make) if make in clause else clause.find(model.lower() if model else make)
                color = _word_index(tokens, tokens.index(make) if make in tokens else len(tokens), 3, COLORS) \
                    if position >= 0 else None
                vehicle = Observation(
                    "vehicle", vtype or generic or "car", color=COLOR_CANON.get(color or "", color),
                    make=make, model=model, action=action, attributes=attributes,
                )
                break
        if vehicle is None:
            for word, vtype in sorted(VEHICLE_WORDS.items(), key=lambda kv: -len(kv[0])):
                match = re.search(rf"\b{re.escape(word)}s?\b", clause)
                if not match:
                    continue
                # "worker carrying a bike" is still a bicycle; "bike lane" is not worth special-casing.
                preceding = re.findall(r"[a-z0-9\-]+", clause[: match.start()])
                color = next((w for w in reversed(preceding[-3:]) if w in COLORS), None)
                vehicle = Observation(
                    "vehicle", vtype, color=COLOR_CANON.get(color or "", color),
                    action=action, attributes=attributes,
                )
                break
        if vehicle is not None:
            vehicle.same_as_before = same
            key = ("vehicle", vehicle.object_type, vehicle.color, vehicle.model)
            if key not in seen_keys:
                observations.append(vehicle)
                seen_keys.add(key)
            found_subject = True
            previous_subject = vehicle

        # People.
        for word, default_count in sorted(PERSON_WORDS.items(), key=lambda kv: -len(kv[0])):
            match = re.search(rf"\b{word}\b", clause)
            if not match:
                continue
            if word in ("driver", "courier") and vehicle is not None:
                # The driver of a vehicle already observed is context, not a separate subject,
                # unless the clause makes them act on their own.
                if action not in ("carrying", "walking", "surveilling", "running"):
                    break
            count = _count_before(clause, match.start()) or default_count
            group_match = re.search(r"group of (\w+)", clause)
            if group_match:
                count = NUMBER_WORDS.get(group_match.group(1), None) or (
                    int(group_match.group(1)) if group_match.group(1).isdigit() else count
                )
            after = clause[match.end():]
            color = next((c for c in COLORS if re.search(rf"\b{c}\b", after[:30])), None)
            person = Observation(
                "person", "person", color=COLOR_CANON.get(color or "", color),
                action=action, count=count, attributes=attributes, same_as_before=same,
            )
            key = ("person", "person", person.color, str(count))
            if key not in seen_keys:
                observations.append(person)
                seen_keys.add(key)
            found_subject = True
            previous_subject = person
            break

        # Carried or left objects.
        for word, otype in OBJECT_WORDS.items():
            if not re.search(rf"\b{word}\b", clause):
                continue
            if otype == "backpack" and "backpack" in attributes and re.search(r"\bwith\b|\bwearing\b", clause):
                continue
            if otype == "package" and action in ("unloading", "loading", "delivering", "carrying"):
                # Boxes being handled by workers are activity, not an unattended object.
                continue
            color = _word_index(tokens, tokens.index(word), 2, COLORS) if word in tokens else None
            left = action == "left_behind" or bool(re.search(r"\b(unattended|left|abandoned)\b", clause))
            obj = Observation("object", otype, color=COLOR_CANON.get(color or "", color),
                              action="left_behind" if left else action,
                              attributes=attributes, same_as_before=same)
            key = ("object", otype, obj.color, None)
            if key not in seen_keys:
                observations.append(obj)
                seen_keys.add(key)
            found_subject = True
            break

        if OPEN_STATE.search(clause) and not CLOSED_STATE.search(clause):
            for word, atype in ACCESS_WORDS.items():
                if re.search(rf"\b{word}\b", clause):
                    access = Observation("access", atype, action="open", attributes=attributes)
                    key = ("access", atype, None, None)
                    if key not in seen_keys:
                        observations.append(access)
                        seen_keys.add(key)
                    found_subject = True
                    break

        hazard_text = _NON_ACTION_PHRASES.sub(" ", clause)
        for word, htype in HAZARD_WORDS.items():
            if re.search(rf"\b{word}\b", hazard_text):
                hazard = Observation("hazard", htype, action=action or "active", attributes=attributes)
                key = ("hazard", htype, None, None)
                if key not in seen_keys:
                    observations.append(hazard)
                    seen_keys.add(key)
                found_subject = True
                break

        # A clause with only a verb ("still pacing") continues the previous subject.
        if not found_subject and previous_subject is not None:
            if action and not previous_subject.action:
                previous_subject.action = action
            for attribute in attributes:
                if attribute not in previous_subject.attributes:
                    previous_subject.attributes.append(attribute)
    return observations


LLM_SYSTEM = """You are the perception module of a drone security agent. You read one
text description of a drone camera frame and extract every person, vehicle, left
object and hazard in it, and any gate, door, shutter or window that is stated to be
open. Return only JSON. Do not add things that are not stated. A gate or door that is
only mentioned as a place, or is closed, is not an observation."""

LLM_SCHEMA = """Return JSON: {"observations": [{
  "category": "person|vehicle|object|hazard|access",
  "object_type": "person | car|sedan|suv|pickup|van|truck|bus|motorcycle|bicycle | backpack|bag|package|ladder | smoke|fire|flooding | gate|door|shutter|hatch|window",
  "color": "lowercase colour or null",
  "make": "lowercase make or null", "model": "model as written, e.g. F150, or null",
  "action": "one of: entering, exiting, parked, stopped, standing, walking, running, loitering, climbing, tampering, surveilling, carrying, unloading, delivering, left_behind, active, subsiding, open (for access points), or null",
  "count": 1,
  "attributes": ["e.g. hoodie, mask, flashlight, engine running, lights off"],
  "same_as_before": false
}]}
Rules: a vehicle that is not moving (sitting, waiting, idling, parked) is "parked" or "stopped".
An object nobody is with (sits alone, still there, abandoned) is "left_behind". Climbing, hopping
or scaling a fence is "climbing"; prying, forcing or cutting is "tampering". "Nobody" or "no one"
is not a person: leave it out."""

_ALLOWED_ACTIONS = {a for _, a in ACTIONS} | {"loading", "open"}


def _canonical_attribute(text: str) -> str:
    """Map free phrasing ("lights are off", "engine idling") onto the rule vocabulary."""
    lowered = text.lower().strip()
    words = set(re.findall(r"[a-z]+", lowered))
    if "off" in words and any(w.endswith("lights") or w == "light" for w in words):
        return "headlights off" if any(w.startswith("headlight") for w in words) else "lights off"
    if "engine" in words and words & {"running", "on", "idling", "idle"}:
        return "engine running"
    if "no" in words and any(w.startswith("marking") for w in words):
        return "no markings"
    if words & {"unmarked"}:
        return "no markings"
    if "no" in words and any(w.startswith("plate") for w in words):
        return "no plates"
    return lowered


def extract_with_llm(llm: LLMClient, description: str) -> list[Observation]:
    """LLM extraction with the deterministic parser as the fallback."""
    return extract_with_llm_detailed(llm, description)[0]


def extract_with_llm_detailed(llm: LLMClient, description: str) -> tuple[list[Observation], bool]:
    """As `extract_with_llm`, also saying whether it fell back to the parser."""
    try:
        data = llm.complete_json(LLM_SYSTEM, f"Frame description: {description}\n\n{LLM_SCHEMA}")
        raw = data.get("observations")
        if not isinstance(raw, list):
            raise LLMError("observations missing")
        result: list[Observation] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            category = str(item.get("category", "")).lower()
            object_type = str(item.get("object_type", "")).lower() or category
            if category not in ("person", "vehicle", "object", "hazard", "access"):
                category = CATEGORY_BY_TYPE.get(object_type, "object")
            make = (item.get("make") or None)
            model = item.get("model") or None
            if make and model:
                # Canonicalise "f-150" -> "F150" using the parser's table.
                model = MAKES.get(str(make).lower(), {}).get(str(model).lower(), model)
            raw_count = item.get("count")
            if raw_count is not None and str(raw_count).strip() in ("0", "0.0"):
                continue  # "nobody near it" is the absence of a person, not a person
            action = item.get("action")
            if category == "access" and action != "open":
                continue  # a closed or merely mentioned gate is not an observation
            color = item.get("color")
            result.append(
                Observation(
                    category=category,
                    object_type=object_type,
                    color=COLOR_CANON.get(str(color).lower(), str(color).lower()) if color else None,
                    make=str(make).lower() if make else None,
                    model=str(model) if model else None,
                    action=action if action in _ALLOWED_ACTIONS else None,
                    count=max(1, int(item.get("count") or 1)),
                    attributes=list(dict.fromkeys(
                        _canonical_attribute(str(a)) for a in (item.get("attributes") or [])
                    ))[:8],
                    same_as_before=bool(item.get("same_as_before")),
                )
            )
        return result, False
    except (LLMError, ValueError, TypeError) as exc:
        logger.warning("LLM perception failed, using parser: %s", exc)
        return parse_description(description), True
