"""Normalized schema for video, telemetry, perception, security and job state.

Design notes that affect every downstream query:

* Every source frame is indexed, whether or not inference ran on it.
  `inference_status` separates "analysed and nothing found" from "never analysed".
* A processing job is also a result scope. Results carry `job_id`; promoting a
  job to success removes any other job's results for that video, so a retry or a
  reprocess can never double-count detections or alerts.
* Telemetry stores provenance per group of values, so an interpolated vehicle
  position is never presented as a measurement.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON}


class VideoAsset(Base):
    __tablename__ = "video_assets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_path: Mapped[str] = mapped_column(String(1024))
    relative_source_path: Mapped[str] = mapped_column(String(512), default="")
    checksum_sha256: Mapped[str] = mapped_column(String(64), unique=True)
    codec: Mapped[str] = mapped_column(String(32))
    container: Mapped[str] = mapped_column(String(64), default="")
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    fps_num: Mapped[int] = mapped_column(Integer)
    fps_den: Mapped[int] = mapped_column(Integer)
    frame_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)

    # Provenance: recorded footage replayed through a live-style pipeline.
    record_type: Mapped[str] = mapped_column(String(16), default="recorded")
    replayed: Mapped[bool] = mapped_column(Boolean, default=True)

    dataset_name: Mapped[str] = mapped_column(String(64), default="")
    dataset_license: Mapped[str] = mapped_column(String(64), default="")
    dataset_url: Mapped[str] = mapped_column(String(512), default="")
    manifest_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    frames: Mapped[list["Frame"]] = relationship(back_populates="video", cascade="all, delete-orphan")
    jobs: Mapped[list["ProcessingJob"]] = relationship(back_populates="video", cascade="all, delete-orphan")

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den


class Frame(Base):
    """Frame-by-frame index. One row per source frame, processed or not."""

    __tablename__ = "frames"
    __table_args__ = (
        UniqueConstraint("video_id", "frame_index", name="uq_frames_video_index"),
        Index("ix_frames_video_pts", "video_id", "pts_s"),
        Index("ix_frames_video_inference", "video_id", "inference_status"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    pts_s: Mapped[float] = mapped_column(Float)

    telemetry_frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sync_status: Mapped[str] = mapped_column(String(32), default="unmatched")

    # not_processed | processed | no_objects_detected | decode_failed
    inference_status: Mapped[str] = mapped_column(String(32), default="not_processed")
    job_id: Mapped[str | None] = mapped_column(
        ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True
    )

    video: Mapped[VideoAsset] = relationship(back_populates="frames")


class TelemetrySample(Base):
    __tablename__ = "telemetry_samples"
    __table_args__ = (
        UniqueConstraint("video_id", "frame_index", name="uq_telemetry_video_index"),
        Index("ix_telemetry_video_index", "video_id", "frame_index"),
        Index("ix_telemetry_video_time", "video_id", "video_time_s"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    video_time_s: Mapped[float] = mapped_column(Float)
    timestamp_local: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)

    drone_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_altitude_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_provenance: Mapped[str] = mapped_column(String(16), default="source")

    vehicle_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_altitude_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_altitude_wgs84_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_speed: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_provenance: Mapped[str] = mapped_column(String(16), default="unknown")

    source_row: Mapped[int] = mapped_column(Integer, default=0)
    source_file: Mapped[str] = mapped_column(String(512), default="")


class ProcessingJob(Base):
    """Queue entry and result scope. `config_hash` defines the reproducibility key."""

    __tablename__ = "processing_jobs"
    __table_args__ = (
        Index("ix_jobs_status_created", "status", "created_at"),
        Index("ix_jobs_video_status", "video_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)

    job_type: Mapped[str] = mapped_column(String(32), default="video_analysis")
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    # queued | running | succeeded | failed | cancelled
    status: Mapped[str] = mapped_column(String(16), default="queued")
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=2)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    leased_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    video: Mapped[VideoAsset] = relationship(back_populates="jobs")


class Detection(Base):
    """One detector output. Pixel coordinates, origin top-left, xyxy."""

    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_video_frame", "video_id", "frame_index"),
        Index("ix_detections_video_class", "video_id", "class_name"),
        UniqueConstraint(
            "job_id", "frame_index", "detection_ordinal", name="uq_detections_job_frame_ordinal"
        ),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_det_call_conf"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("processing_jobs.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    pts_s: Mapped[float] = mapped_column(Float)
    detection_ordinal: Mapped[int] = mapped_column(Integer, default=0)

    class_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float)

    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    bbox_format: Mapped[str] = mapped_column(String(32), default="pixel_xyxy_topleft")
    image_width: Mapped[int] = mapped_column(Integer, default=0)
    image_height: Mapped[int] = mapped_column(Integer, default=0)

    model_name: Mapped[str] = mapped_column(String(64), default="")
    model_version: Mapped[str] = mapped_column(String(64), default="")
    inference_config_hash: Mapped[str] = mapped_column(String(64), default="")

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Track(Base):
    """A tracker ID scoped to one video and one tracker session. Never a real identity."""

    __tablename__ = "tracks"
    __table_args__ = (
        UniqueConstraint("job_id", "video_id", "track_serial", name="uq_tracks_job_serial"),
        Index("ix_tracks_video_first", "video_id", "first_pts_s"),
        Index("ix_tracks_video_class", "video_id", "class_name"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("processing_jobs.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    track_serial: Mapped[int] = mapped_column(Integer)

    class_name: Mapped[str] = mapped_column(String(32))
    first_frame_index: Mapped[int] = mapped_column(Integer)
    last_frame_index: Mapped[int] = mapped_column(Integer)
    first_pts_s: Mapped[float] = mapped_column(Float)
    last_pts_s: Mapped[float] = mapped_column(Float)
    observation_count: Mapped[int] = mapped_column(Integer, default=0)

    # active | lost | terminated
    status: Mapped[str] = mapped_column(String(16), default="active")
    tracker_name: Mapped[str] = mapped_column(String(32), default="bytetrack")
    tracker_config_hash: Mapped[str] = mapped_column(String(64), default="")

    observations: Mapped[list["TrackObservation"]] = relationship(
        back_populates="track", cascade="all, delete-orphan"
    )

    @property
    def duration_s(self) -> float:
        return self.last_pts_s - self.first_pts_s


class TrackObservation(Base):
    __tablename__ = "track_observations"
    __table_args__ = (
        UniqueConstraint("track_id", "frame_index", name="uq_obs_track_frame"),
        Index("ix_obs_track_time", "track_id", "pts_s"),
        Index("ix_obs_video_time", "video_id", "pts_s"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    track_id: Mapped[int] = mapped_column(ForeignKey("tracks.id", ondelete="CASCADE"), index=True)
    detection_id: Mapped[int | None] = mapped_column(
        ForeignKey("detections.id", ondelete="SET NULL"), nullable=True
    )
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    pts_s: Mapped[float] = mapped_column(Float)
    class_name: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)

    drone_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_altitude_m: Mapped[float | None] = mapped_column(Float, nullable=True)

    track: Mapped[Track] = relationship(back_populates="observations")

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class Zone(Base):
    """An operator-configured polygon. Not dataset ground truth."""

    __tablename__ = "zones"
    __table_args__ = (UniqueConstraint("video_id", "name", name="uq_zones_video_name"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    video_id: Mapped[str | None] = mapped_column(
        ForeignKey("video_assets.id", ondelete="CASCADE"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(32), default="polygon")
    # "geo" for WGS84 (lon, lat) polygons, "image" for pixel (x, y) polygons.
    space: Mapped[str] = mapped_column(String(8), default="geo")
    # Polygon points as a list of two-element lists, in the space above.
    polygon: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    description: Mapped[str] = mapped_column(Text, default="")
    is_assumption: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Rule(Base):
    __tablename__ = "rules"
    __table_args__ = (UniqueConstraint("rule_key", "version", name="uq_rules_key_version"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    rule_key: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    name: Mapped[str] = mapped_column(String(128))
    rule_type: Mapped[str] = mapped_column(String(32))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    severity: Mapped[str] = mapped_column(String(16), default="medium")
    description: Mapped[str] = mapped_column(Text, default="")
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (
        UniqueConstraint("job_id", "dedupe_key", name="uq_events_job_dedupe"),
        Index("ix_events_type_start", "event_type", "start_pts_s"),
        Index("ix_events_video_start", "video_id", "start_pts_s"),
        Index("ix_events_status_severity", "status", "severity"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("processing_jobs.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)

    rule_key: Mapped[str] = mapped_column(String(64))
    rule_version: Mapped[int] = mapped_column(Integer, default=1)
    event_type: Mapped[str] = mapped_column(String(48))
    track_id: Mapped[int | None] = mapped_column(
        ForeignKey("tracks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    zone_id: Mapped[str | None] = mapped_column(
        ForeignKey("zones.id", ondelete="SET NULL"), nullable=True
    )

    start_pts_s: Mapped[float] = mapped_column(Float)
    end_pts_s: Mapped[float] = mapped_column(Float)
    first_frame_index: Mapped[int] = mapped_column(Integer)
    last_frame_index: Mapped[int] = mapped_column(Integer)

    severity: Mapped[str] = mapped_column(String(16), default="medium")
    score: Mapped[float] = mapped_column(Float, default=0.0)
    score_definition: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")

    # candidate | validating | triggered | active | resolved
    status: Mapped[str] = mapped_column(String(16), default="triggered")
    review_status: Mapped[str] = mapped_column(String(16), default="unreviewed")

    dedupe_key: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    evidence: Mapped[list["EventEvidence"]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )
    alerts: Mapped[list["Alert"]] = relationship(back_populates="event", cascade="all, delete-orphan")


class EventEvidence(Base):
    """Pointers to stored image crops. Never blobs in the database."""

    __tablename__ = "event_evidence"
    __table_args__ = (
        UniqueConstraint("event_id", "frame_index", "kind", name="uq_evidence_event_frame_kind"),
        Index("ix_evidence_event", "event_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    pts_s: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(16), default="crop")  # crop | frame
    image_path: Mapped[str] = mapped_column(String(1024), default="")
    bbox: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    event: Mapped[Event] = relationship(back_populates="evidence")


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_status_severity_created", "status", "severity", "created_at"),
        UniqueConstraint("event_id", name="uq_alerts_event"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)

    severity: Mapped[str] = mapped_column(String(16), default="medium")
    headline: Mapped[str] = mapped_column(Text, default="")
    # open | acknowledged | dismissed | resolved
    status: Mapped[str] = mapped_column(String(16), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    event: Mapped[Event] = relationship(back_populates="alerts")



# ---------------------------------------------------------------------------
# Video intelligence: vision-language captions and rolling context summaries.
# These sit on top of the detector index. A caption is a model description of
# one keyframe; it is stored with the model name so it is never mistaken for a
# rule-engine fact.
# ---------------------------------------------------------------------------
class FrameCaption(Base):
    __tablename__ = "frame_captions"
    __table_args__ = (
        UniqueConstraint("video_id", "frame_index", name="uq_captions_video_frame"),
        Index("ix_captions_video_pts", "video_id", "pts_s"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    pts_s: Mapped[float] = mapped_column(Float)
    caption: Mapped[str] = mapped_column(Text, default="")
    scene: Mapped[str] = mapped_column(String(64), default="")
    activity: Mapped[str] = mapped_column(Text, default="")
    # List of {"type", "color", "count", "description", "position"} from the model.
    objects: Mapped[dict[str, Any]] = mapped_column(JSON, default=list)
    tags: Mapped[dict[str, Any]] = mapped_column(JSON, default=list)
    risk_level: Mapped[str] = mapped_column(String(16), default="none")
    risk_reason: Mapped[str] = mapped_column(Text, default="")
    detector_counts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    model: Mapped[str] = mapped_column(String(128), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class VideoInsight(Base):
    """A rolling segment summary or the whole-video summary, produced by the agent."""

    __tablename__ = "video_insights"
    __table_args__ = (
        UniqueConstraint("video_id", "scope", "start_s", name="uq_insights_video_scope_start"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_assets.id", ondelete="CASCADE"), index=True)
    # segment | video
    scope: Mapped[str] = mapped_column(String(16))
    start_s: Mapped[float] = mapped_column(Float, default=0.0)
    end_s: Mapped[float] = mapped_column(Float, default=0.0)
    summary: Mapped[str] = mapped_column(Text, default="")
    data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    model: Mapped[str] = mapped_column(String(128), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ---------------------------------------------------------------------------
# Property-patrol scenarios: simulated frames given as text descriptions plus
# telemetry, exactly the input format the assignment describes. A run is one
# patrol day (or one live session); its frames, detections and alerts are
# indexed so they can be queried by time, object, colour or location.
# ---------------------------------------------------------------------------
class ScenarioRun(Base):
    __tablename__ = "scenario_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    property_name: Mapped[str] = mapped_column(String(128), default="")
    source: Mapped[str] = mapped_column(String(32), default="template")  # template | live
    status: Mapped[str] = mapped_column(String(16), default="ready")
    summary: Mapped[str] = mapped_column(Text, default="")
    summary_data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # Script and rules version a template run was built from; a mismatch triggers a rebuild.
    template_version: Mapped[str] = mapped_column(String(32), default="", server_default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    frames: Mapped[list["ScenarioFrame"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class ScenarioFrame(Base):
    __tablename__ = "scenario_frames"
    __table_args__ = (
        UniqueConstraint("run_id", "frame_no", name="uq_scenario_frames_run_no"),
        Index("ix_scenario_frames_run_ts", "run_id", "ts"),
        Index("ix_scenario_frames_run_location", "run_id", "location"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("scenario_runs.id", ondelete="CASCADE"), index=True)
    frame_no: Mapped[int] = mapped_column(Integer)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=False))
    location: Mapped[str] = mapped_column(String(64), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    telemetry: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # Analyst-facing description written after perception and memory, e.g.
    # "Blue Ford F150 entering at main gate (2nd visit today)".
    analysis: Mapped[str] = mapped_column(Text, default="")
    perception_source: Mapped[str] = mapped_column(String(16), default="parser")

    run: Mapped[ScenarioRun] = relationship(back_populates="frames")
    detections: Mapped[list["ScenarioDetection"]] = relationship(
        back_populates="frame", cascade="all, delete-orphan"
    )


class ScenarioDetection(Base):
    __tablename__ = "scenario_detections"
    __table_args__ = (
        Index("ix_scenario_det_run_type", "run_id", "object_type"),
        Index("ix_scenario_det_run_entity", "run_id", "entity_key"),
        Index("ix_scenario_det_run_ts", "run_id", "ts"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("scenario_runs.id", ondelete="CASCADE"), index=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("scenario_frames.id", ondelete="CASCADE"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=False))
    location: Mapped[str] = mapped_column(String(64), default="")
    category: Mapped[str] = mapped_column(String(16), default="object")  # person | vehicle | object | hazard
    object_type: Mapped[str] = mapped_column(String(32))
    color: Mapped[str | None] = mapped_column(String(32), nullable=True)
    make: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(32), nullable=True)
    action: Mapped[str | None] = mapped_column(String(32), nullable=True)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, default=list)
    label: Mapped[str] = mapped_column(String(128), default="")
    entity_key: Mapped[str] = mapped_column(String(128), default="")
    visit_no: Mapped[int | None] = mapped_column(Integer, nullable=True)

    frame: Mapped[ScenarioFrame] = relationship(back_populates="detections")


class ScenarioAlert(Base):
    __tablename__ = "scenario_alerts"
    __table_args__ = (
        Index("ix_scenario_alerts_run_ts", "run_id", "ts"),
        Index("ix_scenario_alerts_run_severity", "run_id", "severity"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("scenario_runs.id", ondelete="CASCADE"), index=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("scenario_frames.id", ondelete="CASCADE"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=False))
    rule_key: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(16), default="security")  # security | safety
    severity: Mapped[str] = mapped_column(String(16), default="medium")
    location: Mapped[str] = mapped_column(String(64), default="")
    entity_key: Mapped[str] = mapped_column(String(128), default="")
    message: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    recommendation: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="open")

    actions: Mapped[list["ScenarioAction"]] = relationship(
        back_populates="alert", cascade="all, delete-orphan", order_by="ScenarioAction.id"
    )


class ScenarioAction(Base):
    """A drone or notification response proposed for one alert.

    Safety actions (return to dock) run at once. Everything that affects people,
    leaves the system or changes the flight plan waits for an operator decision.
    `command` is the payload the dispatch adapter sent; `result` is its reply.
    """

    __tablename__ = "scenario_actions"
    __table_args__ = (Index("ix_scenario_actions_run_status", "run_id", "status"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("scenario_runs.id", ondelete="CASCADE"), index=True)
    alert_id: Mapped[int] = mapped_column(ForeignKey("scenario_alerts.id", ondelete="CASCADE"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=False))
    action_type: Mapped[str] = mapped_column(String(32))
    title: Mapped[str] = mapped_column(String(160), default="")
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    requires_approval: Mapped[bool] = mapped_column(Boolean, default=True)
    # pending | executed | rejected
    status: Mapped[str] = mapped_column(String(16), default="pending")
    command: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    decided_by: Mapped[str] = mapped_column(String(64), default="")
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")

    alert: Mapped[ScenarioAlert] = relationship(back_populates="actions")


__all__ = [
    "Alert",
    "Base",
    "Detection",
    "Event",
    "EventEvidence",
    "Frame",
    "FrameCaption",
    "ScenarioAction",
    "ScenarioAlert",
    "ScenarioDetection",
    "ScenarioFrame",
    "ScenarioRun",
    "ProcessingJob",
    "Rule",
    "TelemetrySample",
    "Track",
    "TrackObservation",
    "VideoAsset",
    "VideoInsight",
    "Zone",
    "func",
    "utcnow",
]
