# Video walkthrough script (about 7 minutes)

Target split: about 80 percent demo, 20 percent process.
Speak in your own words; the lines below are a guide, not a teleprompter.
Before recording, open the live dashboard, wait for the sidebar to show "AI online", and reset the Live patrol feed.

## 0:00-0:30 Intro (screen: Command center)

Hi, I'm [name], and this is my second submission for the FlytBase Drone Security Analyst assignment.
The agent watches one property through a docked drone.
It describes what each frame shows, remembers every vehicle and person across the day, raises an alert the moment a rule fires, and answers follow-up questions.
It works on two inputs: the text-frame patrol feed the assignment describes, and a real 6.5 minute drone video.

## 0:30-1:30 Command center

This is the day brief for a fictional logistics yard, written by Gemini from the indexed frames.
Here are the counts: 32 frames, 13 alerts, 3 critical.
Each alert card shows what happened, why the rule fired, and what a guard should do next.
For example, the person in the dark hoodie loitered at the main gate just after midnight for six minutes, and the system recommends dispatching the guard.
On the right are the agent's recommendations and the patterns it linked, marked as inference.

## 1:30-2:45 Live patrol feed

Now the live feed.
I press play and frames stream in one by one, with simulated telemetry: battery, altitude and wind.
Watch the toasts: at 00:07 the loitering alert fires; at 02:30 the fence climb raises a perimeter breach.
Notice the log line for the warehouse at 02:31: it says this is possibly the intruder from the north fence, and that it is an inference.
I can also inject my own frame.
Type "Blue Ford F150 spotted at the garage", leave Location on Auto, set the time to 12:00, and the log reads "Blue Ford F150 spotted at Garage, 12:00", exactly the assignment's example.
The memory table below shows every entity: visits, first and last seen, and whether it is still on site.

## 2:45-3:45 Patrol index and alerts

This is the index.
I pick object "truck" and get five frames: entering at 07:45, at the dock, the garage at noon, leaving at 14:05 and returning at 16:30.
That return raised the repeat-vehicle alert, because the analyzer remembered the first visit.
Text search "hoodie" between midnight and one gives the loitering sequence.
The Alerts tab shows the whole day on one timeline, coloured by severity: security at night, the dumpster fire in the afternoon, and drone battery and wind alerts.

## 3:45-4:45 Real drone video

The same ideas on real footage.
The detector is a VisDrone-tuned YOLO11s, because the stock COCO model found almost no cars from above; I measured that.
Gemini captioned 84 keyframes and wrote a summary per minute, each one carrying the story so far.
Here's the one-sentence summary: a red vehicle breached the property perimeter, dwelled at the access gate, then left southbound.
I can search the captions, for example "red car", and filter by risk level.
The Rule events page shows the deterministic events with evidence frames and tracks.

## 4:45-6:00 Ask the agent

Now the agent.
"Show all truck events and tell me if any look suspicious."
It calls tools over both sources: the F150 visits on the patrol day, and truck tracks in the real video, with citations and a recommendation.
Follow-up: "Is the person at 02:31 likely the one who climbed the fence?"
It remembers the conversation, links the climb, the warehouse sighting and the getaway sedan, and labels the link as inference.
It cannot create or delete alerts; those come only from rules.

## 6:00-7:00 Process

Briefly, how I got here.
I looked at why my first attempt fell short: the assistant was a template, there was no summary, and nothing was remembered across frames.
I kept the measured video pipeline and built the agentic layer on top.
Key choice: rules decide alerts, the model describes, links and recommends, so alerts stay testable and explainable.
There are 137 automated tests, including "truck logged correctly" and "alert raised at midnight".
I used Claude Code as a pair programmer and Gemini inside the product, and checked every number against tests, database queries or the running app.
To scale, captions are gated by keyframes and events, summaries roll up hierarchically, and a queue with per-site workers would handle a fleet.
Thanks for watching.
