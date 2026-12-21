"""Video intelligence layer: keyframes, caption search, rolling context. No network."""

from __future__ import annotations

from app.database.models import Frame, FrameCaption, VideoAsset
from app.intelligence import video_intel

VIDEO_ID = "vid_intel_test"


def _video(session, frames: int = 40, fps: float = 2.0) -> None:
    session.add(
        VideoAsset(
            id=VIDEO_ID, source_path="/nope.mp4", checksum_sha256="f" * 64, codec="h264",
            width=1920, height=1080, fps_num=2, fps_den=1, frame_count=frames,
            duration_s=frames / fps, size_bytes=1,
        )
    )
    session.flush()
    for index in range(frames):
        session.add(
            Frame(
                video_id=VIDEO_ID, frame_index=index, pts_s=index / fps,
                inference_status="processed" if index % 2 == 0 else "not_processed",
            )
        )
    session.flush()


def test_keyframes_pick_analysed_frames_nearest_each_interval(db_session):
    _video(db_session)
    keyframes = video_intel.select_keyframes(db_session, VIDEO_ID, interval_s=5.0)
    assert [k.frame_index for k in keyframes] == [0, 10, 20, 30]
    assert all(k.reason == "interval" for k in keyframes)


def test_caption_normalisation_rejects_bad_values():
    result = video_intel._normalise_caption(
        {"caption": " A car. ", "risk_level": "EXTREME", "objects": "not a list", "tags": ["Car", 3]}
    )
    assert result["caption"] == "A car."
    assert result["risk_level"] == "none"
    assert result["objects"] == []
    assert result["tags"] == ["car", "3"]


def _caption(session, index: int, text: str, activity: str = "", risk: str = "none", tags=None) -> None:
    session.add(
        FrameCaption(
            video_id=VIDEO_ID, frame_index=index, pts_s=index / 2.0, caption=text, activity=activity,
            risk_level=risk, tags=tags or [], objects=[], model="fake",
        )
    )


def test_caption_search_full_text_time_and_risk(db_session):
    _video(db_session)
    _caption(db_session, 0, "A white box truck reverses into a loading bay.", risk="low", tags=["truck"])
    _caption(db_session, 10, "Red sedans parked along a residential street.", tags=["sedan"])
    _caption(db_session, 20, "A pickup stops in the middle of the intersection.", risk="medium", tags=["pickup"])
    db_session.flush()

    trucks = video_intel.search_captions(db_session, VIDEO_ID, query="trucks")
    assert [c.frame_index for c in trucks] == [0]  # stemming: "trucks" matches "truck"
    assert [c.frame_index for c in video_intel.search_captions(db_session, VIDEO_ID, query="pickup")] == [20]
    risky = video_intel.search_captions(db_session, VIDEO_ID, risk_at_least="low")
    assert {c.frame_index for c in risky} == {0, 20}
    window = video_intel.search_captions(db_session, VIDEO_ID, start_s=4.0, end_s=9.0)
    assert [c.frame_index for c in window] == [10]


class _RecordingLLM:
    model = "fake/llm"
    vision_model = "fake/vlm"

    def __init__(self):
        self.prompts: list[str] = []

    def complete_json(self, system, user, **_):
        self.prompts.append(user)
        if "Segment summaries" in user:
            return {"one_sentence": "Whole video summary.", "recommendations": ["Do X"]}
        n = len(self.prompts)
        return {"summary": f"segment {n}", "notable": [f"note {n}"], "running_context": f"CONTEXT-{n}"}


def test_rolling_summary_carries_context_forward(db_session, monkeypatch):
    _video(db_session, frames=40, fps=0.5)  # 80 s of video
    for index in (0, 10, 30):  # t = 0, 20 and 60 s
        db_session.add(
            FrameCaption(video_id=VIDEO_ID, frame_index=index, pts_s=index * 2.0, caption=f"cap {index}",
                         objects=[], tags=[], model="fake")
        )
    db_session.flush()
    settings = type("S", (), {"summary_segment_s": 30.0})()
    llm = _RecordingLLM()
    written = video_intel.summarise_video(db_session, settings, llm, VIDEO_ID)
    # Segments with captions: [0,30) and [60,80); [30,60) is empty and skipped.
    assert written == 3
    assert "CONTEXT-1" in llm.prompts[1]  # the second segment saw the first one's memory
    brief = video_intel.video_brief(db_session, VIDEO_ID)
    assert brief["one_sentence"] == "Whole video summary."
    assert [s["start_s"] for s in brief["segments"]] == [0.0, 60.0]
