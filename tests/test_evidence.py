"""Evidence writer tests.

Evidence must be reproducible per event (retries overwrite the same folder),
never stored as a BLOB, and must never claim an image for a frame it could not
decode.
"""

from __future__ import annotations

import hashlib

from PIL import Image

from app.ingestion.video_reader import VideoReader
from app.security.evidence import evidence_folder, write_frame_evidence


def _token(dedupe_key: str) -> str:
    return hashlib.sha256(dedupe_key.encode("utf-8")).hexdigest()[:12]


def test_evidence_folder_is_deterministic(tmp_path):
    first = evidence_folder(tmp_path, "vid_x", "rule|7|1000")
    second = evidence_folder(tmp_path, "vid_x", "rule|7|1000")

    assert first == second
    assert first.parent.name == "vid_x"
    assert first.name == _token("rule|7|1000")
    assert evidence_folder(tmp_path, "vid_x", "rule|7|2000") != first


def test_write_frame_evidence_writes_one_jpeg_per_unique_frame(
    tmp_path, synthetic_video, synthetic_metadata
):
    reader = VideoReader(synthetic_metadata, "vid_test")
    root = tmp_path / "artifacts"

    refs = write_frame_evidence(
        reader,
        synthetic_metadata,
        root=root,
        video_id="vid_test",
        dedupe_key="rule|1|500",
        frame_indices=[4, 0, 4, 2],
    )

    assert [ref.frame_index for ref in refs] == [0, 2, 4]
    assert len({ref.image_path for ref in refs}) == 3
    for ref in refs:
        path = root / ref.image_path
        assert path.is_file()
        with Image.open(path) as image:
            assert image.size == (synthetic_metadata.width, synthetic_metadata.height)
        assert ref.kind == "frame"


def test_write_frame_evidence_rerun_overwrites_same_path(
    tmp_path, synthetic_video, synthetic_metadata
):
    reader = VideoReader(synthetic_metadata, "vid_test")
    root = tmp_path / "artifacts"
    kwargs = dict(
        root=root,
        video_id="vid_test",
        dedupe_key="rule|1|500",
        frame_indices=[0],
    )

    first = write_frame_evidence(reader, synthetic_metadata, **kwargs)
    second = write_frame_evidence(reader, synthetic_metadata, **kwargs)

    assert first[0].image_path == second[0].image_path
    assert len(list((root / "evidence").rglob("*.jpg"))) == 1


def test_write_frame_evidence_skips_undecodable_frame(
    tmp_path, synthetic_video, synthetic_metadata
):
    reader = VideoReader(synthetic_metadata, "vid_test")

    refs = write_frame_evidence(
        reader,
        synthetic_metadata,
        root=tmp_path,
        video_id="vid_test",
        dedupe_key="rule|1|500",
        frame_indices=[0, 10_000],
    )

    assert [ref.frame_index for ref in refs] == [0]
    # Out of range is absent evidence, not a decode failure; either way no file.
    assert not list((tmp_path / "evidence").rglob("frame_010000.jpg"))


def test_bbox_marks_crop_kind_and_is_recorded(
    tmp_path, synthetic_video, synthetic_metadata
):
    reader = VideoReader(synthetic_metadata, "vid_test")

    refs = write_frame_evidence(
        reader,
        synthetic_metadata,
        root=tmp_path,
        video_id="vid_test",
        dedupe_key="rule|1|500",
        frame_indices=[1],
        bbox={"x1": 4.0, "y1": 5.0, "x2": 40.0, "y2": 45.0},
    )

    assert refs[0].kind == "crop"
    assert refs[0].as_payload()["bbox"]["x1"] == 4.0
