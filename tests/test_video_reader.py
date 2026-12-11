"""Video metadata and decoding tests.

Metadata must be measured from the file. These tests fail loudly if any of it
is ever hardcoded.
"""

from __future__ import annotations

import pytest

from app.ingestion.video_reader import (
    FrameRef,
    VideoReader,
    probe_video,
)
from tests.conftest import requires_real_data


def test_metadata_is_read_from_the_file(synthetic_metadata):
    meta = synthetic_metadata
    assert meta.width == 320
    assert meta.height == 240
    assert meta.frame_count == 20
    assert meta.codec == "h264"
    assert meta.fps == pytest.approx(10.0, abs=1e-6)
    assert meta.duration_s == pytest.approx(2.0, abs=0.05)


def test_constant_frame_rate_detection(synthetic_metadata):
    assert synthetic_metadata.is_constant_frame_rate is True
    assert synthetic_metadata.frame_interval_s == pytest.approx(0.1, abs=1e-9)


def test_fractional_frame_rate_is_exact_not_rounded(synthetic_const_30fps):
    meta = probe_video(synthetic_const_30fps, compute_checksum=False)
    assert meta.fps_num == 30000
    assert meta.fps_den == 1001
    # 29.97 must not silently become 29.97 as a rounded float of 30.
    assert meta.fps == pytest.approx(29.970, abs=1e-3)
    assert meta.pts_for_index(1) == pytest.approx(1001 / 30000, abs=1e-12)


def test_frame_indices_are_unique_and_ordered(synthetic_metadata):
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        indices = [ref.frame_index for ref, _ in reader.iter_frames()]
    assert indices == sorted(indices)
    assert len(indices) == len(set(indices))
    assert indices == list(range(20))


def test_presentation_timestamps_are_preserved(synthetic_metadata):
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        refs = [ref for ref, _ in reader.iter_frames()]
    interval = synthetic_metadata.frame_interval_s
    for ref in refs:
        assert ref.pts_s == pytest.approx(ref.frame_index * interval, abs=1e-9)


def test_seek_returns_the_requested_frame(synthetic_metadata):
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        frame = reader.read_frame(7)
        assert frame is not None
        assert frame.shape == (240, 320, 3)
        assert reader.decode_errors == []


def test_seek_out_of_range_is_none_not_an_exception(synthetic_metadata):
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        assert reader.read_frame(synthetic_metadata.frame_count + 5) is None


def test_sequential_and_sampled_reads_agree(synthetic_metadata):
    """A sampled replay must decode the same pixels as a dense pass."""
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        sequential = {ref.frame_index: img for ref, img in reader.iter_frames()}
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        sampled = {ref.frame_index: img for ref, img in reader.iter_frames(indices=[0, 5, 11, 19])}
    for index, image in sampled.items():
        assert (sequential[index] == image).all(), f"frame {index} differed between passes"


def test_read_at_time_lands_on_the_covering_frame(synthetic_metadata):
    with VideoReader(synthetic_metadata, video_id="test") as reader:
        result = reader.read_at_time(0.55, tolerance_s=synthetic_metadata.frame_interval_s)
    assert result is not None
    ref, _ = result
    assert ref.frame_index in (5, 6)


def test_frame_ref_carries_no_image_data(synthetic_metadata):
    ref = FrameRef(video_id="vid_test", frame_index=3, pts_s=0.3)
    assert ref.video_id == "vid_test"
    assert not hasattr(ref, "image")


@requires_real_data
@pytest.mark.realdata
def test_real_airlock_video_matches_its_manifest(real_settings):
    """The real file's measured metadata must satisfy the dataset manifest."""
    meta = probe_video(real_settings.video_path)
    assert (meta.width, meta.height) == (1920, 1080)
    assert meta.frame_count == 23372
    assert meta.fps_num / meta.fps_den == pytest.approx(59.94, abs=1e-2)
    assert meta.duration_s == pytest.approx(389.92, abs=0.1)
    assert meta.is_constant_frame_rate
    assert len(meta.checksum_sha256) == 64
