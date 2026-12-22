# Video walkthrough script (about 7 minutes 30 seconds)

Target split: about 80 percent demo, 20 percent process.
Speak in your own words; the lines below are a guide, not a teleprompter.
Before recording, open the live dashboard and wait for the sidebar to show "AI online".
On the Command center, press "Reset decisions" so the response queue starts full, and reset the Live patrol feed.

## 0:00-0:25 Intro (screen: Command center)

Hi, I'm [name], and this is my second submission for the FlytBase Drone Security Analyst assignment.
The agent watches one property through a docked drone.
It describes each frame, remembers every vehicle and person across the day, raises an alert the moment a rule fires, proposes what to do about it, and answers follow-up questions.
It works on two inputs: the text-frame patrol feed the assignment describes, and a real 6.5 minute drone video.

## 0:25-1:15 Command center

This is the day brief for a fictional logistics yard, written by Gemini from the indexed frames.
The counts: 14 alerts, 3 critical, 20 actions waiting for me and 10 that ran automatically.
The page opens on what needs a decision, most severe first.
Each card shows what happened and why the rule fired.
A tick marks what already ran, such as the evidence recording; every other action has its own Approve and Reject.
For example, the person loitering at the main gate just after midnight: recording started on its own, and the loudspeaker warning waits for me.

## 1:15-2:15 Response queue

Stay on the queue.
The policy is simple: returning to dock on a safety fault and passive recording run automatically, because they cannot wait and change nothing in the world.
Anything that flies the drone at people, lights them, speaks to them or calls someone waits for a person.
I approve "Station the drone over north fence at 30 m".
The toast shows the command that went out: GOTO_WAYPOINT, ETA about 15 seconds, simulated through a mock dispatch adapter that a real FlytBase or MAVLink integration would replace.
I reject "Call the police" because the guard is already going.
The Actions tab on the patrol index is the audit log: who decided, when, and the exact command.

## 2:15-3:15 Live patrol feed

Now the live feed.
I press play and frames stream in with simulated telemetry: battery, altitude and wind.
At 00:07 the loitering alert fires; at 02:30 the fence climb raises a perimeter breach.
The warehouse log at 02:31 says this is possibly the intruder from the north fence, marked as inference.
Now I inject my own frame: "Two people in dark jackets climbing over the north fence", battery 12 percent.
Two alerts: a critical breach, and low battery, and the drone returns to dock on its own.
If I try to approve sending the drone to the fence, it refuses: the drone is grounded, send the guard instead.
That is the kind of check an autonomous system needs before it acts.

## 3:15-3:55 Patrol index

The index answers the assignment's queries.
Object "truck" gives five frames: 07:45, the dock, the garage at noon, leaving at 14:05 and returning at 16:30.
That return raised the repeat-vehicle alert, because the analyzer remembered the first visit.
The Alerts tab shows the day on one timeline: security at night, the dumpster fire, the warehouse door left open at 20:40, and the drone safety events.

## 3:55-4:40 Real drone video

The same ideas on real footage.
The detector is a VisDrone-tuned YOLO11s, because the stock COCO model found almost no cars from above; I measured that.
Gemini captioned 84 keyframes and wrote a summary per minute, each carrying the story so far.
The one-sentence summary: a red vehicle breached the property perimeter, dwelled at the access gate, then left southbound.

## 4:40-5:35 Ask the agent

"Show all truck events and tell me if any look suspicious."
It calls tools over both sources, cites frames and times, and recommends checking the delivery manifest.
Follow-up: "Is the person at 02:31 likely the one who climbed the fence?"
It remembers the conversation and links the climb, the warehouse sighting and the getaway sedan, labelled as inference.
It can read the response queue but cannot approve anything; that stays with the operator.

## 5:35-6:40 Evaluation

Tests prove the code does what I wrote, not how often the agent is right on input I did not write.
So I labelled 16 patrols: the brief's examples, my scripted wording, paraphrases, and benign patrols that must stay quiet.
The rule parser is perfect on wording it knows but catches only 57 percent of critical alerts on new wording.
With Gemini reading the frames, critical recall is 100 percent, overall 100 percent, with 0.06 false alarms per patrol, over three runs.
The first model run was 95.8 percent; the misses showed one labelling mistake of mine and one extraction gap, and the page lists every miss.
Two honest results: cloud extraction takes about 7 seconds at p95, over the 2.5 second target, and the site's own guard on a night round still raises an alert because there is no staff roster.
The agent's answers cite only real frame times, checked automatically.

## 6:40-7:30 Process

How I got here.
My first attempt had a template assistant, no summary and no memory across frames.
I kept the measured video pipeline and built the agentic layer on top.
Key choice: rules decide alerts, the model describes, links and recommends, and a person approves anything that acts on the world.
There are 158 automated tests, including "truck logged correctly" and "alert raised at midnight".
I used Claude Code as a pair programmer and Gemini inside the product, and checked every number against tests, the database or the running app.
Thanks for watching.
