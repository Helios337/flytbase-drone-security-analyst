"""Property-patrol scenarios: simulated drone frames as text plus telemetry.

The assignment describes the input as text frame descriptions with telemetry
("Frame 1: blue truck at gate", "Time 00:01, location: gate"). This package
processes exactly that stream with the same shape as the real-video pipeline:
perception -> entity memory -> rules -> alerts -> indexed storage -> agent.
"""
