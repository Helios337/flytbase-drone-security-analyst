"""Replay planning tests.

A skipped frame must never be reported as an empty frame, so the plan has to be
explicit, deterministic and inspectable.
"""

from __future__ import annotations

import pytest

from app.ingestion.replay_controller import contiguous_segments, plan_replay


def test_stride_is_derived_from_real_frame_rate():
    plan = plan_replay(source_fps=59.94006, target_fps=5.0, frame_count=23372)

    assert plan.stride == 12
    assert plan.effective_fps == pytest.approx(4.995, abs=1e-3)
    assert plan.sampled_indices[0] == 0
    assert plan.sampled_indices[1] == 12
    assert plan.sampled_count == 1948


def test_plan_is_deterministic_for_the_same_inputs():
    first = plan_replay(source_fps=59.94, target_fps=10.0, frame_count=500)
    second = plan_replay(source_fps=59.94, target_fps=10.0, frame_count=500)
    assert first.sampled_indices == second.sampled_indices


def test_no_frame_is_counted_as_both_processed_and_skipped():
    plan = plan_replay(source_fps=30.0, target_fps=10.0, frame_count=300)
    processed = set(plan.sampled_indices)
    skipped = set(range(plan.frame_count)) - processed
    assert processed.isdisjoint(skipped)
    assert len(processed) + len(skipped) == plan.frame_count
    assert plan.skipped_count() == len(skipped)


def test_target_fps_above_source_rate_does_not_duplicate_frames():
    plan = plan_replay(source_fps=10.0, target_fps=60.0, frame_count=50)
    assert plan.stride == 1
    assert plan.effective_fps == pytest.approx(10.0)
    assert len(set(plan.sampled_indices)) == plan.sampled_count


def test_max_frames_caps_the_horizon():
    plan = plan_replay(source_fps=59.94, target_fps=5.0, frame_count=None, max_frames=120)
    assert plan.frame_count == 120
    assert plan.sampled_indices[-1] < 120


def test_invalid_rates_are_rejected():
    with pytest.raises(ValueError):
        plan_replay(source_fps=0.0, target_fps=5.0, frame_count=10)
    with pytest.raises(ValueError):
        plan_replay(source_fps=30.0, target_fps=0.0, frame_count=10)
    with pytest.raises(ValueError):
        plan_replay(source_fps=30.0, target_fps=5.0, frame_count=None)


def test_describe_exposes_skipped_count_for_the_record():
    plan = plan_replay(source_fps=59.94, target_fps=5.0, frame_count=100)
    described = plan.describe()
    assert described["stride_frames"] == 12
    assert described["skipped_frames"] == 100 - described["sampled_frames"]
    assert described["requested_target_fps"] == 5.0


def test_segments_split_on_a_real_gap():
    assert contiguous_segments((0, 12, 24, 48, 60), stride=12) == [(0, 36), (48, 72)]
    assert contiguous_segments((), stride=12) == []
    assert contiguous_segments((5,), stride=12) == [(5, 17)]
