"""Athletics: whom to follow and what can be said about the running.

This is the running (sprint) analysis. Jumps and throws are separate modes (analysis/events.py).
Tracking and video output are in pipeline/analyse.py.
"""
from analysis import cues, sprint
from analysis.gait import find_running
from analysis.signals import Body, split_at_jumps

MIN_TRACK_S = 0.5
CLOSE = 0.8          # a second runner with this share of the steps makes the choice arbitrary
SUPPORTED = [
    "running cadence, knee drive, swing knee bend and trunk lean (side or angled view)",
    "left/right differences (true side view only)",
    "per-frame knee, hip and trunk angles of the followed person (metrics.csv)",
    "step and stride frequency; stride length, speed, acceleration and sprint phases (true side view)",
    "sprints of any distance (100, 200, 400 m), for the part of the race that is filmed",
    "first movement from a still set position, and a few unvalidated posture cues at top speed",
]
UNSUPPORTED = [
    "jumps and throws in this mode (choose the long jump, high jump, javelin or discus mode)",
    "ground contact time and running flight time",
    "speed or length in metres or m/s (needs camera calibration; a height is not enough)",
    "movement towards or away from the camera",
    "starting reaction time (the start signal is not in the picture)",
    "race distance, race or split times, and telling 100, 200 and 400 m apart",
    "validated technique verdicts or scores",
]


def running_of(poses, clip):
    """The longest running stretch in one person's {frame: (kp, sc)}, or None."""
    fps, best = clip["fps"], None
    if len(poses) < MIN_TRACK_S * fps:
        return None
    for a, b in split_at_jumps(poses, fps):
        if b - a < 0.4 * fps:
            continue
        found = find_running(Body(poses, fps, a, b, clip["w"], clip["h"], clip["camera"]))
        if found and (best is None or found["steps"] > best["steps"]):
            best = found
    return best


def find_runners(tracks, clip):
    """[(track, running)] of everybody seen running, most steps first."""
    found = [(t, r) for t in tracks if (r := running_of(t.poses, clip))]
    return sorted(found, key=lambda x: -x[1]["steps"])


def report(src_name, clip, poses, running, runners, chosen_by_running, height=None):
    """review.json of an athletics clip with running in it."""
    reason = ("This person shows the longest stretch of running." if chosen_by_running
              else "The followed person is the one selected by size and position.")
    findings = []
    if chosen_by_running and len(runners) > 1 and runners[1][1]["steps"] >= CLOSE * running["steps"]:
        findings.append({"level": "note", "topic": "several runners",
                         "text": f"{len(runners)} people were seen running; only one of them is measured.",
                         "advice": "Upload a clip with one athlete to be sure who is measured."})
    block = sprint.analyse(poses, clip, running)
    for phase in block["phases"]:
        if phase["name"] == "top speed" or phase["name"] == "steady speed":
            findings += [cues.finding(f"Sprint, {phase['name']}", seen, advice)
                         for seen, advice in cues.cues("sprint_top", phase["measurements"])]
    return {
        "schema": "athletics-1", "sport": "athletics", "clip": src_name, "result": "analysed",
        "player": {"reason": reason, "seen_in_frames": len(poses), "coverage": round(len(poses) / clip["n"], 2)},
        "runners_seen": len(runners), "fps": round(clip["fps"], 2), "total_frames": clip["n"],
        "scene_cuts": clip["cuts"], "running": running, "video_quality": findings,
        "sprint": block,
        "conclusion": {"rating": "Measured only",
                       "text": f"Found {running['steps']} running steps. Measured, not judged."},
        "supported": SUPPORTED, "unsupported": UNSUPPORTED,
        "disclaimer": "Experimental 2D video measurements, not medical or scientific standards. "
                      "Angles are angles in the picture.",
    }
