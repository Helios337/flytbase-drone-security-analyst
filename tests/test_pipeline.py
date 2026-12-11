"""Processing config and tracker construction tests."""

from __future__ import annotations

import pytest

from app.perception.tracker import ByteTrackTracker, TrackerConfig
from app.pipeline import ProcessingConfig, build_tracker


def test_config_hash_changes_with_any_meaningful_field():
    base = ProcessingConfig(inference_fps=5.0)
    assert base.config_hash() == ProcessingConfig(inference_fps=5.0).config_hash()
    assert base.config_hash() != ProcessingConfig(inference_fps=10.0).config_hash()
    assert base.config_hash() != ProcessingConfig(start_frame=12).config_hash()
    assert base.config_hash() != ProcessingConfig(max_frames=120).config_hash()


def test_config_accepts_numeric_strings_from_a_request(tmp_path):
    config = ProcessingConfig.from_dict(
        {"start_frame": "12", "max_frames": "240", "inference_fps": "2.5"}
    )
    assert config == ProcessingConfig(start_frame=12, max_frames=240, inference_fps=2.5)
    assert config.as_dict() == {
        "start_frame": 12,
        "max_frames": 240,
        "inference_fps": 2.5,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"inference_fps": 0},
        {"inference_fps": -1},
        {"start_frame": -1},
        {"max_frames": 0},
    ],
)
def test_invalid_config_values_are_rejected(payload):
    with pytest.raises((ValueError, AssertionError)):
        ProcessingConfig.from_dict(payload)


def test_build_tracker_maps_settings(real_settings):
    tracker = build_tracker(real_settings, inference_fps=5.0)

    assert isinstance(tracker, ByteTrackTracker)
    config = tracker.config
    assert config.inference_fps == 5.0
    assert config.track_buffer == real_settings.track_buffer
    # The buffer is in processed frames, so its real-time meaning is metric-dependent.
    assert config.as_dict()["track_buffer_seconds"] == round(
        real_settings.track_buffer / 5.0, 3
    )


def test_tracker_config_hash_is_stable_across_instances():
    first = TrackerConfig(inference_fps=5.0).config_hash()
    second = TrackerConfig(inference_fps=5.0).config_hash()
    assert first == second
    assert first != TrackerConfig(inference_fps=10.0).config_hash()
