"""Prepare the intelligence layer once per deployment. Idempotent.

    python -m app.intelligence.bootstrap            # demo patrol + any missing AI output
    python -m app.intelligence.bootstrap --force    # also rebuild summaries

1. Seeds the scripted patrol day (no model needed).
2. Imports seeds/ai_seed.json (captions and briefs from a reviewed run) into
   a database that has none.
3. With a configured key: captions every keyframe of each analysed video that
   has no caption yet, rebuilds the rolling summaries, and writes the AI brief
   for the patrol day. Without a key it stops after step 2.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from sqlalchemy import func, select

from app.config import get_settings
from app.database import repository
from app.database.connection import session_scope
from app.database.models import Frame, FrameCaption, ScenarioRun, VideoInsight
from app.intelligence.video_intel import enrich_video
from app.llm.client import LLMError, get_llm
from app.response.actions import ensure_actions
from app.scenario import store

logger = logging.getLogger("bootstrap")

AI_SEED_PATH = Path(__file__).resolve().parents[2] / "seeds" / "ai_seed.json"


def export_ai_seed(path: Path = AI_SEED_PATH) -> dict[str, int]:
    """Write every caption, video insight and AI patrol brief to a JSON seed file."""
    with session_scope() as session:
        captions = [
            {c.name: getattr(row, c.name) for c in FrameCaption.__table__.columns if c.name not in ("id", "created_at")}
            for row in session.scalars(select(FrameCaption).order_by(FrameCaption.video_id, FrameCaption.frame_index))
        ]
        insights = [
            {c.name: getattr(row, c.name) for c in VideoInsight.__table__.columns if c.name not in ("id", "created_at")}
            for row in session.scalars(select(VideoInsight).order_by(VideoInsight.video_id, VideoInsight.scope, VideoInsight.start_s))
        ]
        demo = session.get(ScenarioRun, store.DEMO_RUN_ID)
        patrol = (
            {"summary": demo.summary, "summary_data": demo.summary_data, "template_version": demo.template_version}
            if demo else None
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"captions": captions, "insights": insights, "patrol_summary": patrol}, indent=1, default=str),
        encoding="utf-8",
    )
    return {"captions": len(captions), "insights": len(insights)}


def import_ai_seed(path: Path = AI_SEED_PATH) -> dict[str, int]:
    """Load seeded AI rows for any video that has none yet. Idempotent."""
    if not path.is_file():
        return {"captions": 0, "insights": 0}
    data = json.loads(path.read_text(encoding="utf-8"))
    written = {"captions": 0, "insights": 0}
    with session_scope() as session:
        known_videos = {v.id for v in repository.list_videos(session)}
        has_captions = set(session.scalars(select(FrameCaption.video_id).distinct()))
        has_insights = set(session.scalars(select(VideoInsight.video_id).distinct()))
        for row in data.get("captions", []):
            if row["video_id"] in known_videos and row["video_id"] not in has_captions:
                session.add(FrameCaption(**row))
                written["captions"] += 1
        for row in data.get("insights", []):
            if row["video_id"] in known_videos and row["video_id"] not in has_insights:
                session.add(VideoInsight(**row))
                written["insights"] += 1
        demo = session.get(ScenarioRun, store.DEMO_RUN_ID)
        patrol = data.get("patrol_summary")
        # A brief written for an older script or rule set would describe events that no longer exist.
        if (
            demo is not None and patrol
            and patrol.get("template_version") == demo.template_version
            and (demo.summary_data or {}).get("provider") in (None, "deterministic")
        ):
            demo.summary = patrol["summary"]
            demo.summary_data = patrol["summary_data"]
    return written


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild summaries even if present")
    parser.add_argument("--rebuild-demo", action="store_true", help="Recreate the scripted patrol day")
    parser.add_argument("--export-seed", action="store_true", help="Write AI rows to seeds/ai_seed.json and exit")
    args = parser.parse_args(argv)

    if args.export_seed:
        logger.info("Exported AI seed: %s", export_ai_seed())
        return 0

    settings = get_settings()
    with session_scope() as session:
        run = store.ensure_demo_run(session, rebuild=args.rebuild_demo)
        logger.info("Patrol demo run %s ready (template %s)", run.id, run.template_version)
        for other in store.list_runs(session):
            proposed = ensure_actions(session, other.id)
            if proposed:
                logger.info("Proposed %d response actions for older alerts in %s", proposed, other.id)

    # Reuse verified AI output when this database has none, so a fresh deployment shows the
    # same captions and briefs as the run that was reviewed, without paying for them again.
    logger.info("AI seed import: %s", import_ai_seed())

    llm = get_llm(settings)
    if llm is None:
        logger.info("No LLM key configured; skipping captions and AI summaries")
        return 0

    with session_scope() as session:
        videos = repository.list_videos(session)
        for video in videos:
            analysed = session.scalar(
                select(func.count(Frame.id)).where(
                    Frame.video_id == video.id,
                    Frame.inference_status.in_(["processed", "no_objects_detected"]),
                )
            )
            if not analysed:
                logger.info("Video %s has no analysed frames yet; skipping captions", video.id)
                continue
            try:
                result = enrich_video(session, settings, llm, video.id, force_summary=args.force)
                logger.info("Video %s enriched: %s", video.id, result)
            except (LLMError, FileNotFoundError, ValueError) as exc:
                logger.error("Video %s enrichment failed: %s", video.id, exc)
                session.rollback()

    with session_scope() as session:
        demo = session.get(ScenarioRun, store.DEMO_RUN_ID)
        provider = (demo.summary_data or {}).get("provider") if demo else None
        if demo is not None and (args.force or provider in (None, "deterministic")):
            data = store.refresh_summary(session, demo.id, llm)
            logger.info("Patrol summary (%s): %s", data.get("provider"), data.get("one_sentence"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
