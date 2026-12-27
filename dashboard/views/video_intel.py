"""Real-video intelligence: AI brief, rolling context and caption search."""

from __future__ import annotations

import html
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import streamlit as st

from lib import SEVERITY_COLORS, api_get, api_image, data_uri, hero, page_header, pick_video, tag, videos_or_warn

page_header(
    "Video intelligence",
    "Real footage · AirLock+ DJI_1002",
    "A vision-language model captions a keyframe every 5 s and every evidence frame, told what the detector "
    "counted and the drone's telemetry. Captions roll up into per-minute summaries, then one brief.",
)

videos = videos_or_warn()
video_id = pick_video(videos)
insights = api_get(f"/api/videos/{video_id}/insights")

if not insights.get("available"):
    st.info(
        "No AI output for this video yet. Set `OPENROUTER_API_KEY` on the API service; the bootstrap "
        "captions the keyframes and writes the summaries once, in the background."
    )
else:
    brief = insights.get("brief") or {}
    hero(f"One-sentence summary by {insights['model']}", insights["one_sentence"])
    if brief.get("objects_seen"):
        st.markdown(
            '<div class="meta" style="margin:-.6rem 0 1rem">Objects seen&nbsp; '
            + "".join(tag(item) for item in brief["objects_seen"]) + "</div>",
            unsafe_allow_html=True,
        )
    if brief.get("overview"):
        st.markdown(f'<div style="max-width:80ch;color:#A7B0BD">{html.escape(brief["overview"])}</div>',
                    unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Observations")
        st.markdown("\n".join(f"- {item}" for item in brief.get("key_observations", [])))
    with b:
        st.subheader("Recommendations")
        st.markdown("\n".join(f"- {item}" for item in brief.get("recommendations", [])))
    if brief.get("security_assessment"):
        st.info(brief["security_assessment"], icon=":material/shield:")

    st.subheader("Rolling context, minute by minute")
    st.caption("Each segment was written with the previous segment's summary as memory.")
    for segment in insights.get("segments", []):
        title = (f"{segment['start_s']:.0f}-{segment['end_s']:.0f} s · "
                 + textwrap.shorten(segment["summary"], width=96, placeholder="..."))
        with st.expander(title):
            st.write(segment["summary"])
            for note in segment.get("notable", []):
                st.markdown(f"- {note}")
            if segment.get("event_ids"):
                st.caption("Rule events in this segment: " + ", ".join(map(str, segment["event_ids"])))

st.divider()
st.subheader("Search the captioned frames")
c1, c2, c3 = st.columns([3, 1, 1])
with c1:
    query = st.text_input("Words", placeholder="white truck, parking lot, intersection, pickup ...")
with c2:
    risk = st.selectbox("Minimum risk", ["(any)", "low", "medium", "high"])
with c3:
    span = st.slider("Video time (s)", 0, int(videos[0].get("duration_s") or 390), (0, int(videos[0].get("duration_s") or 390)))
params = {"start_s": span[0], "end_s": span[1], "limit": 120}
if query:
    params["q"] = query
if risk != "(any)":
    params["risk"] = risk
captions = api_get(f"/api/videos/{video_id}/captions", **params)["captions"]
st.markdown(f"**{len(captions)} captioned frame(s)**" + (" · showing the first 30" if len(captions) > 30 else ""))
captions = captions[:30]
if not captions:
    st.caption("No captions match.")
for start in range(0, len(captions), 3):
    columns = st.columns(3)
    for column, caption in zip(columns, captions[start : start + 3]):
        with column, st.container(border=True):
            try:
                jpeg = api_image(f"/api/videos/{video_id}/frames/{caption['frame_index']}/image?width=640")
                st.image(data_uri(jpeg), use_container_width=True)
            except httpx.HTTPError as exc:
                st.caption(f"Frame image unavailable: {exc}")
            color = SEVERITY_COLORS.get(caption["risk_level"], "#64748B")
            when = tag("t=%.1fs" % caption["pts_s"])
            which = tag("frame %d" % caption["frame_index"])
            badge = '<span class="pill" style="background:%s">%s</span>' % (color, caption["risk_level"])
            st.markdown(when + which + badge, unsafe_allow_html=True)
            st.write(caption["caption"])
            if caption.get("activity"):
                st.caption(caption["activity"])
            counts = caption.get("detector_counts") or {}
            if counts:
                st.caption("Detector: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items(), key=lambda x: -x[1])))
