"""Measure the patrol pipeline against labelled scenarios, and the agent against the index.

Perception and rules
    Every case in `dataset.CASES` runs through a fresh analyzer with one
    perception mode: the deterministic parser, or the language model with the
    parser as fallback. A raised alert matches a label with the same rule key
    within `MATCH_WINDOW` minutes (a rule may fire on a later frame than the
    label, for example when dwell crosses a threshold). Unmatched alerts are
    false alarms; unmatched labels are misses.

Latency
    Wall time per frame from description in to alerts out (perception plus
    memory plus rules), reported as p50, p95 and max.

Agent citations
    Questions about the scripted patrol day with the times a correct answer
    must mention. Every HH:MM in an answer must be a real frame time (or the
    site's opening hours): `grounded` is the share of cited times that exist,
    `recall` is the share of required times the answer mentions.
"""

from __future__ import annotations

import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.models import ScenarioFrame
from app.evaluation.dataset import CASES, CRITICAL_RULES, EvalCase
from app.llm.client import LLMClient
from app.scenario.analyzer import AlertOut, FrameInput, PatrolAnalyzer
from app.scenario.perception import Observation, extract_with_llm_detailed, parse_description
from app.scenario.site import DEFAULT_SITE

MATCH_WINDOW = timedelta(minutes=15)
EVAL_DATE = datetime(2026, 12, 21)
CLOCK = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)\b")


def _ts(clock: str) -> datetime:
    hour, minute = (int(p) for p in clock.split(":"))
    return EVAL_DATE + timedelta(hours=hour, minutes=minute)


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def as_dict(self) -> dict[str, Any]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": _r(precision), "recall": _r(recall), "f1": _r(f1)}


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


@dataclass
class CaseResult:
    case: EvalCase
    predicted: list[tuple[str, str, str]] = field(default_factory=list)  # rule, HH:MM, message
    matched: list[tuple[str, str, str, float]] = field(default_factory=list)  # rule, expected, got, delay min
    missed: list[tuple[str, str]] = field(default_factory=list)
    false_alarms: list[tuple[str, str, str]] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    fallbacks: int = 0


def _match(case: EvalCase, alerts: list[tuple[AlertOut, datetime]]) -> CaseResult:
    result = CaseResult(case)
    result.predicted = [(a.rule_key, f"{ts:%H:%M}", a.message) for a, ts in alerts]
    remaining = list(alerts)
    for rule, clock in sorted(case.expected, key=lambda e: e[1]):
        expected_ts = _ts(clock)
        candidates = [
            (abs((ts - expected_ts).total_seconds()), i)
            for i, (a, ts) in enumerate(remaining)
            if a.rule_key == rule and abs(ts - expected_ts) <= MATCH_WINDOW
        ]
        if not candidates:
            result.missed.append((rule, clock))
            continue
        _, index = min(candidates)
        _, ts = remaining.pop(index)
        result.matched.append((rule, clock, f"{ts:%H:%M}", (ts - expected_ts).total_seconds() / 60))
    result.false_alarms = [(a.rule_key, f"{ts:%H:%M}", a.message) for a, ts in remaining]
    return result


def _perceive_all(llm: LLMClient | None, workers: int) -> dict[str, tuple[list[Observation], float, bool]]:
    """Perception for every frame up front: description -> (observations, ms, fell back)."""
    descriptions = sorted({f.description for case in CASES for f in case.frames})

    def one(description: str) -> tuple[str, tuple[list[Observation], float, bool]]:
        started = time.perf_counter()
        if llm is None:
            observations, fell_back = parse_description(description), False
        else:
            observations, fell_back = extract_with_llm_detailed(llm, description)
        return description, (observations, (time.perf_counter() - started) * 1000, fell_back)

    if llm is None:
        return dict(one(d) for d in descriptions)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, descriptions))


def run_cases(llm: LLMClient | None = None, *, workers: int = 6) -> dict[str, Any]:
    """Score one perception mode over every case."""
    perceived = _perceive_all(llm, workers)
    results: list[CaseResult] = []
    for case in CASES:
        analyzer = PatrolAnalyzer(DEFAULT_SITE)
        alerts: list[tuple[AlertOut, datetime]] = []
        latencies: list[float] = []
        fallbacks = 0
        for number, frame in enumerate(case.frames, start=1):
            observations, perception_ms, fell_back = perceived[frame.description]
            started = time.perf_counter()
            place = DEFAULT_SITE.location(frame.location)
            out = analyzer.process(
                FrameInput(
                    number, _ts(frame.time), frame.location, frame.description,
                    {"lat": place.lat if place else 0.0, "lon": place.lon if place else 0.0,
                     "battery_pct": frame.battery_pct, "wind_mps": frame.wind_mps},
                ),
                # Copies: the analyzer may annotate observations, and frames repeat across cases.
                [Observation(**o.as_dict()) for o in observations],
            )
            latencies.append(perception_ms + (time.perf_counter() - started) * 1000)
            fallbacks += int(fell_back)
            alerts.extend((a, _ts(frame.time)) for a in out.alerts)
        result = _match(case, alerts)
        result.latencies_ms = latencies
        result.fallbacks = fallbacks
        results.append(result)
    return _summarise(results, "llm" if llm else "parser", llm.model if llm else "deterministic parser")


def _summarise(results: list[CaseResult], mode: str, model: str) -> dict[str, Any]:
    overall = Counts()
    critical = Counts()
    by_rule: dict[str, Counts] = {}
    by_group: dict[str, Counts] = {}
    delays: list[float] = []
    latencies: list[float] = []
    for result in results:
        group = by_group.setdefault(result.case.group, Counts())
        for rule, _, _, delay in result.matched:
            for bucket in (overall, group, by_rule.setdefault(rule, Counts())):
                bucket.tp += 1
            if rule in CRITICAL_RULES:
                critical.tp += 1
            delays.append(delay)
        for rule, _ in result.missed:
            for bucket in (overall, group, by_rule.setdefault(rule, Counts())):
                bucket.fn += 1
            if rule in CRITICAL_RULES:
                critical.fn += 1
        for rule, _, _ in result.false_alarms:
            for bucket in (overall, group, by_rule.setdefault(rule, Counts())):
                bucket.fp += 1
            if rule in CRITICAL_RULES:
                critical.fp += 1
        latencies.extend(result.latencies_ms)
    latencies.sort()
    benign = [r for r in results if r.case.group == "benign"]
    return {
        "mode": mode,
        "model": model,
        "cases": len(results),
        "frames": len(latencies),
        "expected_alerts": sum(len(r.case.expected) for r in results),
        "overall": overall.as_dict(),
        "critical": critical.as_dict(),
        "by_group": {g: c.as_dict() for g, c in sorted(by_group.items())},
        "by_rule": {r: c.as_dict() for r, c in sorted(by_rule.items())},
        "false_alarms_per_patrol": round(overall.fp / len(results), 3),
        "benign_false_alarms": sum(len(r.false_alarms) for r in benign),
        "parser_fallbacks": sum(r.fallbacks for r in results),
        "mean_detection_delay_min": round(statistics.mean(delays), 2) if delays else None,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 2),
            "p95": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2),
            "max": round(latencies[-1], 2),
        },
        "case_results": [
            {
                "case_id": r.case.case_id,
                "title": r.case.title,
                "group": r.case.group,
                "note": r.case.note,
                "expected": [list(e) for e in r.case.expected],
                "predicted": [list(p) for p in r.predicted],
                "missed": [list(m) for m in r.missed],
                "false_alarms": [list(f) for f in r.false_alarms],
                "passed": not r.missed and not r.false_alarms,
            }
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# Agent citation grounding
# ---------------------------------------------------------------------------
AGENT_QUESTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Was anyone loitering at the main gate around midnight?", ("00:07",)),
    ("Did the blue F150 visit more than once? When?", ("07:45", "16:30")),
    ("What happened at the north fence during the night?", ("02:30",)),
    ("Was there any fire or smoke today?", ("15:40",)),
    ("Show all truck events.", ("07:45", "07:50", "12:00", "14:05", "16:30")),
    ("Was any door or gate left open after closing?", ("20:40",)),
)


def run_agent(session: Session, settings: Settings, run_id: str) -> dict[str, Any]:
    from app.agent.orchestrator import answer_question  # local: the agent imports the store

    valid = {f"{ts:%H:%M}" for ts in session.scalars(select(ScenarioFrame.ts).where(ScenarioFrame.run_id == run_id))}
    valid |= {f"{DEFAULT_SITE.open_from:%H:%M}", f"{DEFAULT_SITE.open_until:%H:%M}"}
    rows = []
    cited_total = cited_valid = required_total = required_found = 0
    for question, required in AGENT_QUESTIONS:
        started = time.perf_counter()
        answer = answer_question(session, settings, question, scope="patrol")
        seconds = time.perf_counter() - started
        cited = sorted({m.group(0) for m in CLOCK.finditer(answer.answer)})
        invalid = [c for c in cited if c not in valid]
        found = [r for r in required if r in cited]
        cited_total += len(cited)
        cited_valid += len(cited) - len(invalid)
        required_total += len(required)
        required_found += len(found)
        rows.append(
            {
                "question": question,
                "required_times": list(required),
                "cited_times": cited,
                "unsupported_times": invalid,
                "missing_times": [r for r in required if r not in found],
                "seconds": round(seconds, 2),
                "provider": answer.provider,
                "tools_used": answer.tools_used,
            }
        )
    return {
        "provider": rows[0]["provider"] if rows else None,
        "questions": len(rows),
        "grounded": _r(cited_valid / cited_total) if cited_total else None,
        "recall": _r(required_found / required_total) if required_total else None,
        "unsupported_citations": cited_total - cited_valid,
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 2) if rows else None,
        "rows": rows,
    }


def stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
