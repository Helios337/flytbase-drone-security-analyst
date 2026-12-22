"""Run the evaluation and write seeds/eval_results.json.

    python -m app.evaluation                 # parser only, no key needed
    python -m app.evaluation --llm --agent   # also Gemini perception and the agent

Results for modes that are not rerun are kept from the existing file, so a
parser-only run never discards measured LLM numbers.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.evaluation.dataset import CASES
from app.evaluation.harness import MATCH_WINDOW, run_agent, run_cases, stamp

RESULTS_PATH = Path(__file__).resolve().parents[2] / "seeds" / "eval_results.json"

# Targets from the planning stage, kept next to the measurements they judge.
TARGETS = {
    "critical_recall": 0.95,
    "latency_p95_ms_cloud": 2500,
    "citation_grounded": 1.0,
}


def load_results(path: Path = RESULTS_PATH) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="Also score LLM perception (needs a key)")
    parser.add_argument("--agent", action="store_true", help="Also score agent citations against the demo day")
    parser.add_argument("--repeats", type=int, default=3, help="LLM perception runs, to show run-to-run spread")
    parser.add_argument("--no-write", action="store_true", help="Print only")
    args = parser.parse_args(argv)

    from app.llm.client import get_llm

    settings = get_settings()
    results = load_results()
    results.setdefault("perception", {})
    results.setdefault("agent", {})
    results["dataset"] = {
        "cases": len(CASES),
        "frames": sum(len(c.frames) for c in CASES),
        "expected_alerts": sum(len(c.expected) for c in CASES),
        "groups": sorted({c.group for c in CASES}),
        "match_window_min": MATCH_WINDOW.total_seconds() / 60,
    }
    results["targets"] = TARGETS

    results["perception"]["parser"] = {**run_cases(None), "measured_at": stamp()}
    llm = get_llm(settings) if args.llm or args.agent else None
    if (args.llm or args.agent) and llm is None:
        print("No LLM key configured; skipping --llm and the LLM agent", file=sys.stderr)
    if args.llm and llm is not None:
        runs = [run_cases(llm) for _ in range(max(1, args.repeats))]
        spread = {
            "recall": [run["overall"]["recall"] for run in runs],
            "precision": [run["overall"]["precision"] for run in runs],
            "critical_recall": [run["critical"]["recall"] for run in runs],
            "false_alarms_per_patrol": [run["false_alarms_per_patrol"] for run in runs],
            "latency_p95_ms": [run["latency_ms"]["p95"] for run in runs],
        }
        # Details shown are from the median-recall run, so one lucky or unlucky run does not lead.
        ordered = sorted(runs, key=lambda run: run["overall"]["recall"] or 0)
        results["perception"]["llm"] = {
            **ordered[len(ordered) // 2], "repeats": len(runs), "spread": spread, "measured_at": stamp(),
        }

    if args.agent:
        from app.database.connection import session_scope
        from app.scenario import store

        deterministic = settings.model_copy(update={"agent_provider": "deterministic"})
        with session_scope() as session:
            store.ensure_demo_run(session)
            session.commit()
            results["agent"]["deterministic"] = {
                **run_agent(session, deterministic, store.DEMO_RUN_ID), "measured_at": stamp()
            }
            if llm is not None:
                results["agent"]["llm"] = {**run_agent(session, settings, store.DEMO_RUN_ID), "measured_at": stamp()}

    for mode, data in results["perception"].items():
        o, c = data["overall"], data["critical"]
        print(
            f"perception/{mode:<6} recall {o['recall']} precision {o['precision']} "
            f"critical recall {c['recall']} false alarms/patrol {data['false_alarms_per_patrol']} "
            f"latency p95 {data['latency_ms']['p95']} ms"
        )
    for mode, data in results["agent"].items():
        print(f"agent/{mode:<13} grounded {data['grounded']} recall {data['recall']} mean {data['mean_seconds']} s")

    if not args.no_write:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
