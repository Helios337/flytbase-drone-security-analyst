# Video script (spoken, about 7 minutes 30 seconds)

The brief asks for a 5 to 8 minute video, so this script is timed at a calm 145 words a minute, which leaves room for pauses while pages load.
Lines in *italics* tell you what to show; every other line is meant to be spoken.
Speak in your own voice; if a line feels stiff, say the same fact your way.

## Before you record

- Open the live dashboard and wait for the sidebar to show "AI online".
- On the Command center, press "Reset decisions" so the queue starts full.
- On the Live patrol feed, press "Reset".
- Use a browser window at least 1280 pixels wide and close other tabs.
- If Gemini takes a few seconds to answer, keep talking about what it is doing; do not cut.

## 0:00-0:25 Introduction

*Command center, top of the page.*

Hi, I'm [your name], and this is my second submission for the FlytBase Drone Security Analyst assignment.
The agent watches one property through a docked drone.
It describes every frame, remembers what it saw, raises alerts from rules, proposes responses, and answers questions.
I'll cover the data, how I built it, a live demo, and how well it measures.

## 0:25-1:45 The data

*README, "Dataset" section, then the Telemetry page.*

The project uses three sources of data, kept clearly apart.
The first is real: AirLock+, a public dataset from WACV 2026 by Deng, Case and Sentis, licensed CC BY 4.0: recorded DJI Air 2S flights over Austin, Texas.
I use one sequence, DJI 1002: six and a half minutes of 1080p video at 60 frames per second, 23,372 frames, flown 118 to 156 metres above the ground.
It comes with drone telemetry for every frame, and a GPS track for the car the drone follows, recorded once a second.
Before writing any feature, I audited it: 23,370 of 23,372 frames match their telemetry, with at most 15.6 milliseconds of drift.
Every value is labelled as source, interpolated or unavailable, so nothing is silently invented.
The second source is the format the assignment describes: text frames with telemetry.
I wrote a 24-hour patrol day for a fictional logistics yard: 34 frames with a time, place, description, and simulated battery and wind.
The third is a labelled test set I wrote for evaluation: 16 short patrols, 45 frames and 24 expected alerts.
Real and scripted data are labelled as such everywhere.

## 1:45-2:55 How I built it, step by step

*Scroll to "How it works" at the bottom of the Command center.*

Step one, ingestion: decode the video with FFmpeg and OpenCV, and parse the telemetry into typed rows.
Step two, detection: the standard COCO YOLO model found almost no cars from 120 metres, sometimes none on a frame with fifteen.
So I measured and switched to YOLO11s trained on VisDrone, an aerial benchmark, which found up to 56 on the same frames.
Step three, tracking with ByteTrack, so one car keeps one ID across frames.
Step four, storage: PostgreSQL indexes every frame, detection and telemetry row, with full-text search, behind FastAPI.
Step five, rules: deterministic and versioned, so every alert is reproducible.
Step six, the agent: Gemini, through OpenRouter, captions frames, reads free text, writes summaries, and answers questions by calling tools.
Steps seven and eight, the response layer and the evaluation, are in the demo.
The dashboard is Streamlit, it runs in Docker, and it is deployed on Railway.
One principle runs through all of it: rules decide alerts, the model describes and recommends, and a person approves anything that acts.

## 2:55-3:20 Command center

*Top of the Command center.*

This is the live deployment, with the day brief Gemini wrote at the top.
Below it: 14 alerts, 3 critical, 20 actions waiting for me, and 10 that ran automatically.
The page opens on what needs a decision, most serious first, and each card says why the rule fired: here, a person loitering at the main gate for six minutes after midnight.
On the right are the agent's recommendations.

## 3:20-4:00 Response queue

*Scroll to the North fence card.*

The policy: returning to dock, recording and photographing a plate run automatically, because they change nothing in the world.
Flying at people, the spotlight, the loudspeaker and calling anyone wait for a person.
I approve "Station the drone over north fence at 30 m".
It shows the command sent, GOTO_WAYPOINT, through a simulated dispatch adapter that a real FlytBase integration would replace.
I reject "Call the police", because the guard is already going.
Every decision is audited, and repeats at one place within 30 minutes are merged.

## 4:00-4:35 Live patrol feed

*Live patrol feed: set Speed to 0.2 s/frame and press "Play the day".*

The scripted day streams through the real pipeline: perception, memory, rules, alerts.
At 02:30 a fence climb raises a perimeter breach, and at 02:31 the agent links a person at the warehouse to it, marked as inference.

*Scroll to "Inject a frame", type the frame, set battery to 12, and send.*

Now my own frame: "Two people in dark jackets climbing over the north fence", battery 12 percent.
Gemini reads it, a critical breach and low battery fire, and the drone returns to dock on its own.

*In the approval queue, press Approve on the fly-to action.*

If I now try to send the drone to the fence, it refuses: the drone is grounded, send the guard instead.

## 4:35-5:05 Patrol index

*Patrol index, Frame index tab, Object set to "truck".*

Object "truck" returns five frames: 07:45 at the gate, 07:50 at the loading dock, noon at the garage, leaving at 14:05, and back at 16:30.
The return raised a repeat-vehicle alert, because the agent remembered the first visit.
The noon sighting is the assignment's test "truck logged correctly", and the hoodie at the gate is "alert raised at midnight"; both are automated tests.

## 5:05-5:35 Real drone video

*Video intelligence, then Frame explorer with the boxes drawn.*

On the real footage, the detector ran on 1,948 frames, five per second, and stored 32,822 detections in 885 tracks.
Gemini captioned 84 keyframes, each given the detector's counts so it does not invent objects, and per-minute summaries roll up into one brief.
The rules raised four events, and one is confirmed independently: the car waited at the gate 105 seconds in, and its own GPS shows a stop at that moment.

## 5:35-6:00 Ask the agent

*Ask the agent: click "Was anyone loitering at the main gate around midnight?"*

I'll ask: "Was anyone loitering at the main gate around midnight?"
It calls tools over the index, answers with a timeline, and cites the frames it used.

*Type the follow-up.*

Follow-up: "Is the person at 02:31 likely the one who climbed the fence?"
It remembers the conversation and labels its reasoning as inference.
It can read the response queue, but it cannot approve anything.

## 6:00-6:55 Evaluation

*Evaluation page.*

Tests prove the code does what I wrote, so this page measures how often the agent is right on the 16 labelled patrols, including paraphrases and normal patrols that must stay quiet.
The rule parser is instant and exact on wording it knows, but overall it catches only 57 percent of critical alerts, and only half the alerts written in new wording.
With Gemini reading the frames, critical recall is 100 percent, overall recall 100 percent, precision 96 percent, and 0.06 false alarms per patrol, as the median of three runs.
Two honest results: Gemini takes 7.1 seconds per frame at the 95th percentile, over my 2.5 second target, and the site's own guard on a night round still raises an alert, because there is no staff roster.
And the agent cites only frame times that really exist, checked automatically.

## 6:55-7:30 How I worked, and close

*GitHub commit history, then back to the Command center.*

My first round had a measured video pipeline but a template assistant with no memory.
I kept the pipeline, built the agent on top, then added responses, the evaluation and the redesign, each in its own commit.
Every number here comes from a test, the database or the running app, and there are 158 automated tests.
I used Claude Code as a pair programmer, and Gemini inside the product.
Next, I would connect a real FlytBase dispatch and add a staff roster.
Thanks for watching.
