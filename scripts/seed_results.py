"""Restore the results of a verified run from a SQL dump.

This exists for deployments: a cold inference pass over the full clip takes
about two hours on a small CPU container, so a release can be preloaded with
the rows produced by a run that was already verified locally. The rows are a
dump of real processed output, not example data.

Usage:
    python scripts/seed_results.py /data/seed.sql
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import psycopg

from app.config import get_settings

logger = logging.getLogger("seed_results")


def _driver_url(database_url: str) -> str:
    """psycopg wants a plain postgres:// URL, not the SQLAlchemy dialect form."""
    return database_url.replace("postgresql+psycopg://", "postgresql://")


def seed(sql_path: Path, *, artifacts_root: Path, marker_path: Path) -> dict[str, int] | None:
    if marker_path.exists():
        logger.info("Seed marker %s present, not seeding again", marker_path)
        return None

    text = sql_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"{sql_path} is empty")

    url = _driver_url(get_settings().database_url)
    with psycopg.connect(url) as connection:
        with connection.cursor() as cursor:
            cursor.execute("DROP SCHEMA IF EXISTS public CASCADE")
            cursor.execute("CREATE SCHEMA public")
            cursor.execute(text)
            # The dump sets search_path to '' for the session, so name the
            # schema explicitly from here on.
            cursor.execute("SET search_path TO public")
        connection.commit()

        with connection.cursor() as cursor:
            counts = {}
            for table in (
                "video_assets",
                "frames",
                "telemetry_samples",
                "detections",
                "tracks",
                "track_observations",
                "zones",
                "rules",
                "events",
                "event_evidence",
                "alerts",
                "processing_jobs",
            ):
                cursor.execute(f"SELECT count(*) FROM {table}")  # noqa: S608 - fixed names
                counts[table] = cursor.fetchone()[0]

            cursor.execute("SELECT image_path FROM event_evidence")
            image_paths = [row[0] for row in cursor.fetchall()]

    # The evidence endpoint resolves paths under the artifacts root. Create the
    # folders so a subsequent file upload has somewhere to land.
    for image_path in image_paths:
        (artifacts_root / image_path).parent.mkdir(parents=True, exist_ok=True)

    marker_path.write_text(
        f"seeded from {sql_path.name} at {datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )
    return counts


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sql_path", type=Path)
    args = parser.parse_args()

    if not args.sql_path.is_file():
        logger.error("No such dump: %s", args.sql_path)
        return 1

    settings = get_settings()
    counts = seed(
        args.sql_path,
        artifacts_root=settings.artifacts_root,
        marker_path=settings.artifacts_root.parent / ".seed_complete",
    )
    if counts is None:
        logger.info("Database already seeded; nothing to do")
        return 0
    logger.info(
        "Seeded %s videos, %s frames, %s detections, %s tracks, %s events, %s alerts",
        counts["video_assets"],
        counts["frames"],
        counts["detections"],
        counts["tracks"],
        counts["events"],
        counts["alerts"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
