"""Application configuration.

Every path, threshold and model choice is configurable so that no dataset
fact is hardcoded into the implementation. Values come from environment
variables or `.env`, never from literals spread across modules.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Storage ---
    database_url: str = "postgresql+psycopg://localhost:5432/flytbase_analyst"
    data_root: Path = PROJECT_ROOT / "data" / "raw" / "airlock"
    artifacts_root: Path = PROJECT_ROOT / "artifacts"

    @field_validator("database_url")
    @classmethod
    def _use_psycopg_driver(cls, value: str) -> str:
        """Managed providers hand out plain postgres URLs; SQLAlchemy needs the driver named."""
        for prefix in ("postgresql+psycopg://", "postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix) :]
        return value

    # --- Selected real dataset sequence (paths relative to data_root) ---
    video_relpath: str = "uav-video/1080p/DJI_1002_1080p.mp4"
    sync_telemetry_relpath: str = "telemetry/synchronized/DJI_1002.csv"
    raw_telemetry_relpath: str | None = "telemetry/uav/DJI_1002.csv"
    calibration_relpath: str | None = "uav-video/calibration/dji_air2s_1080p.yaml"

    # --- Video / replay ---
    inference_fps: float = Field(default=5.0, description="Experiment variable, not a fixed truth.")
    max_frames: int | None = Field(
        default=None, description="Optional cap on source frames considered, for smoke runs."
    )

    # --- Detector ---
    detector_backend: str = Field(default="yolo", description="'yolo' or 'mock' (tests only).")
    model_weights: str = "models/visdrone-yolo11s/yolo11s-visdrone.pt"
    model_source: str = "https://huggingface.co/erbayat/yolov11s-visdrone"
    model_license_note: str = (
        "VisDrone-tuned YOLO11s weights published by erbayat on Hugging Face under MIT; "
        "trained with the Ultralytics framework, whose code is AGPL-3.0. Commercial use "
        "of these weights has not been legally reviewed. Not asserted as cleared."
    )
    imgsz: int = 1280
    conf_threshold: float = 0.25
    iou_threshold: float = 0.70
    max_detections: int = 300
    device: str = Field(default="auto", description="'auto', 'mps', 'cuda', or 'cpu'.")
    # VisDrone class ids: 0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck,
    # 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor. All kept; rules choose names.
    detection_classes: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    # --- Tracker (ByteTrack) ---
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = Field(default=15, description="Lost-frame budget in PROCESSED frames.")
    match_thresh: float = 0.8
    fuse_score: bool = True

    # --- Security rules (zones + rules in one versioned file) ---
    security_rules_path: str = "app/security/rules.yaml"

    # --- Evidence ---
    evidence_format: str = "jpg"
    evidence_jpeg_quality: int = 88
    evidence_padding_px: int = 24

    # --- Language and vision models (OpenAI-compatible API, OpenRouter by default) ---
    # "auto" uses the LLM when a key is configured and the deterministic router otherwise.
    agent_provider: str = Field(
        default="auto", description="'auto', 'llm' (alias 'openai') or 'deterministic'."
    )
    agent_model: str = Field(
        default="google/gemini-3.8-flash",
        validation_alias=AliasChoices("LLM_MODEL", "AGENT_MODEL"),
    )
    vision_model: str = Field(
        default="google/gemini-3.8-flash",
        validation_alias=AliasChoices("VISION_MODEL", "VLM_MODEL"),
    )
    agent_base_url: str | None = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "AGENT_BASE_URL"),
    )
    agent_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "LLM_API_KEY", "AGENT_API_KEY"),
    )
    agent_temperature: float = 0.0
    agent_max_tool_rounds: int = 8
    llm_timeout_s: float = 60.0

    # --- Video intelligence (VLM captions and rolling summaries) ---
    caption_interval_s: float = Field(
        default=5.0, description="Seconds of video between captioned keyframes."
    )
    summary_segment_s: float = Field(
        default=60.0, description="Length of one rolling-context summary segment."
    )
    caption_workers: int = 6

    @property
    def llm_enabled(self) -> bool:
        if self.agent_provider == "deterministic":
            return False
        return bool(self.agent_api_key)

    # --- Worker ---
    worker_poll_interval_s: float = 2.0
    worker_lease_s: int = 600
    worker_max_attempts: int = 2

    # --- API ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    @property
    def video_path(self) -> Path:
        return self.data_root / self.video_relpath

    @property
    def sync_telemetry_path(self) -> Path:
        return self.data_root / self.sync_telemetry_relpath

    @property
    def raw_telemetry_path(self) -> Path | None:
        if not self.raw_telemetry_relpath:
            return None
        return self.data_root / self.raw_telemetry_relpath

    @property
    def calibration_path(self) -> Path | None:
        if not self.calibration_relpath:
            return None
        return self.data_root / self.calibration_relpath

    @property
    def security_rules_file(self) -> Path:
        path = Path(self.security_rules_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def model_weights_path(self) -> Path:
        path = Path(self.model_weights)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
