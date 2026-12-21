"""Shared fixtures.

Unit fixtures use synthetic media so the test suite runs without the dataset.
Anything requiring the real AirLock+ files is marked `realdata`.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import os

import pytest

# Tests must never call a paid model, even when a developer's .env holds a key.
os.environ["AGENT_PROVIDER"] = "deterministic"

from app.config import get_settings  # noqa: E402
from app.ingestion.video_reader import VideoMetadata, probe_video  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny CFR H.264 clip. Test fixture only; never used as a demonstration."""
    path = tmp_path_factory.mktemp("media") / "synthetic_10fps.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "10",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.fixture(scope="session")
def synthetic_metadata(synthetic_video: Path) -> VideoMetadata:
    return probe_video(synthetic_video, compute_checksum=False)


@pytest.fixture(scope="session")
def synthetic_const_30fps(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """29.97 fps clip, which is the frame rate that breaks naive integer math."""
    path = tmp_path_factory.mktemp("media29") / "synthetic_2997.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30000/1001:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _has_real_dataset() -> bool:
    settings = get_settings()
    return settings.video_path.exists() and settings.sync_telemetry_path.exists()


requires_real_data = pytest.mark.skipif(
    not _has_real_dataset(),
    reason="AirLock+ dataset not present; set DATA_ROOT in .env",
)


@pytest.fixture(scope="session")
def real_settings():
    if not _has_real_dataset():
        pytest.skip("AirLock+ dataset not present")
    return get_settings()


# ---------------------------------------------------------------------------
# PostgreSQL fixtures
#
# Database tests run against a throwaway database created here, never against
# the application database. Each test rolls back, so order cannot matter.
# ---------------------------------------------------------------------------
TEST_DATABASE_URL = "postgresql+psycopg://localhost:5432/flytbase_analyst_test"


def _postgres_available() -> bool:
    from sqlalchemy import create_engine, text

    try:
        engine = create_engine("postgresql+psycopg://localhost:5432/postgres")
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:  # noqa: BLE001 - absence of PostgreSQL is a skip, not a failure
        return False


@pytest.fixture(scope="session")
def db_engine():
    from sqlalchemy import create_engine, text

    if not _postgres_available():
        pytest.skip("PostgreSQL is not available for database tests")
    from app.database.models import Base

    database = TEST_DATABASE_URL.rsplit("/", 1)[1]
    admin = create_engine(
        TEST_DATABASE_URL.rsplit("/", 1)[0] + "/postgres", isolation_level="AUTOCOMMIT"
    )
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)'))
        connection.execute(text(f'CREATE DATABASE "{database}"'))
    admin.dispose()

    engine = create_engine(TEST_DATABASE_URL)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def db_session(db_engine):
    """A session whose work is rolled back at the end of the test."""
    from sqlalchemy.orm import Session

    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()

