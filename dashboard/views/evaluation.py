"""Evaluation: measured recall, false alarms, latency and citation grounding."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from lib import api_get, hero, kpi_row, page_header

page_header(
    "Evaluation",
    "Stored results of python -m app.evaluation --llm --agent",
    "How often perception plus rules catch what they should, how often they raise a false alarm, how fast "
    "they are, and whether the agent cites only real frames.",
)

try:
    results = api_get("/api/evaluation")
except Exception:  # noqa: BLE001
    st.info("No evaluation results yet. Run `python -m app.evaluation` on the API host.")
    st.stop()

dataset = results["dataset"]
targets = results.get("targets", {})
parser = results["perception"].get("parser")
llm = results["perception"].get("llm")
agent_llm = results.get("agent", {}).get("llm")
agent_det = results.get("agent", {}).get("deterministic")
best = llm or parser


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def seconds(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.1f} ms"


hero(
    f"{dataset['cases']} labelled patrols · {dataset['frames']} frames · {dataset['expected_alerts']} expected alerts",
    (
        f"With {best['model']} reading the frames, the agent caught {pct(best['critical']['recall'])} of "
        f"intrusion and fire alerts and {pct(best['overall']['recall'])} of all expected alerts, with "
        f"{best['false_alarms_per_patrol']:.2f} false alarms per patrol."
    ),
    "Groups: the brief's own examples, the scripted wording, paraphrases the parser was never written for, "
    "and benign patrols that must stay quiet.",
)

agent = agent_llm or agent_det
kpi_row(
    [
        ("Critical recall", pct(best["critical"]["recall"]), f"target {pct(targets.get('critical_recall'))}"),
        ("Overall recall", pct(best["overall"]["recall"]), f"precision {pct(best['overall']['precision'])}"),
        ("False alarms / patrol", f"{best['false_alarms_per_patrol']:.2f}",
         f"{best['benign_false_alarms']} on benign patrols"),
        ("Latency p95", seconds(best["latency_ms"]["p95"]),
         f"target {seconds(targets.get('latency_p95_ms_cloud', 0))}"
         + (" · not met" if best["latency_ms"]["p95"] > targets.get("latency_p95_ms_cloud", 0) else " · met")),
        ("Citations grounded", pct(agent["grounded"]) if agent else "n/a",
         f"recall {pct(agent['recall'])}" if agent else ""),
    ]
)

st.write("")
st.subheader("Parser or language model?")
st.caption(
    "Same rules, same memory, different perception. The parser is instant and exact on wording it was "
    "built for; the model generalises to new wording at the cost of seconds per frame."
)
rows = []
for label, key, fmt in (
    ("Overall recall", ("overall", "recall"), pct),
    ("Overall precision", ("overall", "precision"), pct),
    ("Critical recall (intrusion, fire)", ("critical", "recall"), pct),
    ("Recall on paraphrased frames", ("by_group", "paraphrase", "recall"), pct),
    ("Recall on the brief's examples", ("by_group", "assignment", "recall"), pct),
):
    def get(data, path=key):
        value = data
        for part in path:
            value = (value or {}).get(part)
        return value

    rows.append({"Metric": label, "Parser": fmt(get(parser)) if parser else "n/a",
                 "Language model": fmt(get(llm)) if llm else "not measured"})
rows.append({"Metric": "False alarms per patrol", "Parser": f"{parser['false_alarms_per_patrol']:.2f}",
             "Language model": f"{llm['false_alarms_per_patrol']:.2f}" if llm else "not measured"})
rows.append({"Metric": "Latency per frame, p50 / p95",
             "Parser": f"{seconds(parser['latency_ms']['p50'])} / {seconds(parser['latency_ms']['p95'])}",
             "Language model": (f"{seconds(llm['latency_ms']['p50'])} / {seconds(llm['latency_ms']['p95'])}"
                                if llm else "not measured")})
st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    use_container_width=True,
    column_config={
        "Metric": st.column_config.TextColumn(width=320),
        "Parser": st.column_config.TextColumn(width=150),
        "Language model": st.column_config.TextColumn(width=150),
    },
)
if llm and llm.get("spread"):
    spread = llm["spread"]
    st.caption(
        f"Model numbers are the median of {llm['repeats']} runs at temperature 0. Recall across runs: "
        + ", ".join(pct(v) for v in spread["recall"])
        + "; p95 latency: " + ", ".join(seconds(v) for v in spread["latency_p95_ms"]) + "."
    )
groups = []
for mode, data in (("parser", parser), ("language model", llm)):
    if not data:
        continue
    for group, counts in data["by_group"].items():
        if counts["recall"] is not None:
            groups.append({"group": group, "mode": mode, "recall": counts["recall"],
                           "row": f"{group.capitalize()} · {mode}"})
if groups:
    order = [f"{g.capitalize()} · {m}" for g in ("assignment", "scripted", "paraphrase")
             for m in ("parser", "language model")]
    chart = (
        alt.Chart(pd.DataFrame(groups))
        .mark_bar(cornerRadiusEnd=4, height=16)
        .encode(
            y=alt.Y("row:N", title=None, sort=order, axis=alt.Axis(labelLimit=220)),
            x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color(
                "mode:N", title=None,
                scale=alt.Scale(domain=["parser", "language model"], range=["#E76624", "#338CED"]),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("mode:N", title="Read by"),
                     alt.Tooltip("recall:Q", title="Recall", format=".0%")],
        )
        .properties(height=300)
    )
    chart_col, note_col = st.columns([3, 2], gap="large", vertical_alignment="center")
    with chart_col:
        st.markdown("**Recall by group**")
        st.altair_chart(chart, use_container_width=True)
    note_col.caption(
        "Assignment: the brief's own examples. Scripted: the demo day's wording. Paraphrase: the same "
        "events in wording the parser was never written for, which is where the language model earns its "
        "latency. Benign patrols have nothing to catch, so they count only towards false alarms."
    )

st.subheader("Case by case")
cases = []
llm_cases = {c["case_id"]: c for c in (llm or {}).get("case_results", [])}


def verdict(case: dict | None) -> str:
    if case is None:
        return "-"
    if case["passed"]:
        return "✓"
    bits = []
    if case["missed"]:
        bits.append(f"{len(case['missed'])} missed")
    if case["false_alarms"]:
        bits.append(f"{len(case['false_alarms'])} false alarm" + ("s" if len(case["false_alarms"]) > 1 else ""))
    return "✗ " + ", ".join(bits)


for case in parser["case_results"]:
    cases.append(
        {
            "Case": case["title"],
            "Group": case["group"],
            "Parser": verdict(case),
            "Language model": verdict(llm_cases.get(case["case_id"])),
            "Expected alerts": ", ".join(f"{r} {t}" for r, t in case["expected"]) or "none: must stay quiet",
        }
    )
st.dataframe(
    pd.DataFrame(cases),
    hide_index=True,
    use_container_width=True,
    height=600,
    column_config={
        "Case": st.column_config.TextColumn(width=310),
        "Group": st.column_config.TextColumn(width=90),
        "Parser": st.column_config.TextColumn(width=115, help="✓ means every expected alert and nothing else"),
        "Language model": st.column_config.TextColumn(width=115),
        "Expected alerts": st.column_config.TextColumn(width=520),
    },
)

misses = []
for mode, data in (("parser", parser), ("language model", llm)):
    for case in (data or {}).get("case_results", []):
        for rule, at in case["missed"]:
            misses.append(f"**{mode}** · {case['title']}: missed `{rule}` at {at}.")
        for rule, at, message in case["false_alarms"]:
            misses.append(f"**{mode}** · {case['title']}: raised `{rule}` at {at} that nobody labelled: {message}")
if misses:
    with st.expander(f"What went wrong ({len(misses)})", expanded=True):
        for line in misses:
            st.markdown(f"- {line}")

notes = [c for c in parser["case_results"] if c.get("note")]
if notes:
    with st.expander("Notes on specific cases"):
        for case in notes:
            st.markdown(f"- **{case['title']}**: {case['note']}")

st.subheader("Does the agent cite real frames?")
st.caption(
    "Questions about the patrol day with the times a correct answer must mention. Every HH:MM in an "
    "answer is checked against the frame index; a time that is not a real frame is an unsupported citation."
)
if agent:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "question": row["question"],
                    "must mention": ", ".join(row["required_times"]),
                    "cited": ", ".join(row["cited_times"]),
                    "unsupported": ", ".join(row["unsupported_times"]) or "none",
                    "missing": ", ".join(row["missing_times"]) or "none",
                    "seconds": row["seconds"],
                }
                for row in agent["rows"]
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Provider: {agent['provider']}. Deterministic agent: grounded "
               f"{pct(agent_det['grounded']) if agent_det else 'n/a'}, recall {pct(agent_det['recall']) if agent_det else 'n/a'}.")

with st.expander("Method and caveats"):
    st.markdown(
        f"""
- Each case is an independent patrol with a fresh memory. An alert matches a label with the same rule
  within {dataset['match_window_min']:.0f} minutes; anything else raised is a false alarm.
- Labels were written from the rule definitions, not copied from the output. One label was corrected
  after the first run: a bag case had sightings further apart than the rules' presence gap.
- The extraction prompt gained explicit wording rules after the first model run, so the paraphrase
  numbers are optimistic for wording nobody has seen. The set is small: treat it as a regression
  suite with honest numbers, not a benchmark.
- The one standing false alarm is the site's own guard: the rules have no staff roster yet.
- Latency is wall time from description to alerts, measured with six model requests in flight.
"""
    )
