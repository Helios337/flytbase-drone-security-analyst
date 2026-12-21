"""Real-video intelligence: AI brief, rolling context and caption search."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from lib import SEVERITY_COLORS, api_get, api_url, hero, pick_video, tag, videos_or_warn

st.title("Video intelligence")
st.caption(
    "A vision-language model captions keyframes every 5 s and every evidence frame, grounded in the "
    "detector's counts and the drone telemetry for that frame. Captions roll up into per-minute "
    "summaries that carry context forward, then into one brief for the whole video."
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
    hero("One-sentence summary", insights["one_sentence"], f"Model: {insights['model']}")
    if brief.get("overview"):
        st.write(brief["overview"])
    a, b, c = st.columns(3)
    with a:
        st.subheader("Observations")
        for item in brief.get("key_observations", []):
            st.markdown(f"- {item}")
    with b:
        st.subheader("Objects seen")
        for item in brief.get("objects_seen", []):
            st.markdown(f"- {item}")
    with c:
        st.subheader("Recommendations")
        for item in brief.get("recommendations", []):
            st.markdown(f"- {item}")
    if brief.get("security_assessment"):
        st.info(brief["security_assessment"], icon=":material/shield:")

    st.subheader("Rolling context, minute by minute")
    st.caption("Each segment was written with the previous segment's summary as memory.")
    for segment in insights.get("segments", []):
        title = f"t = {segment['start_s']:.0f}-{segment['end_s']:.0f} s · {segment['summary'][:110]}"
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
            st.image(api_url(f"/api/videos/{video_id}/frames/{caption['frame_index']}/image?width=640"), use_container_width=True)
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
