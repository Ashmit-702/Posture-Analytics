"""Sprinting: step and stride frequency, stride length, speed, acceleration and phases.

Speed and length are the sideways movement of the hips with the camera movement removed, so they
need a side view. "Top speed" means the fastest stretch seen in the clip, which is not
necessarily the athlete's maximum.
"""
import numpy as np

from analysis.gait import find_running
from analysis.metrics import L_HIP, R_HIP
from analysis.motion import LEGS, NAMES, Motion, largest, measure, median, quiet
from analysis.signals import Body, runs, split_at_jumps

SPRINT = {
    "smooth_s": 0.5,
    "top": 0.93,            # within this share of the fastest speed
    "steady": 0.85,         # the slowest speed above this share: no phases to tell apart
    "rise": 0.15, "fall": 0.10,     # share of the top speed gained or lost
    "drive_lean": 30.0,     # forward lean of the first steps
    "min_phase_s": 0.3,
    # the start: still and folded ("set"), then moving
    "set_speed": 0.4, "set_s": 0.5, "set_knee": 60.0, "set_lean": 45.0, "go_speed": 1.0, "go_frames": 3,
}


def _motion_of(poses, clip, running):
    for a, b in split_at_jumps(poses, clip["fps"]):
        if a <= running["start_frame"] <= b:
            return Motion(Body(poses, clip["fps"], a, b, clip["w"], clip["h"], clip["camera"]))
    return None


def first_movement(m, before):
    """Index of the first movement out of a still, folded set position that ends near index `before`."""
    speed = m.smooth(m.speed_of(m.hip), 0.1)
    with np.errstate(invalid="ignore"):
        folded = (np.fmax(m.knee_bend("L"), m.knee_bend("R")) >= SPRINT["set_knee"]) | (np.abs(m.lean(1.0)) >= SPRINT["set_lean"])
        still = (speed <= SPRINT["set_speed"]) & folded
        moving = speed >= SPRINT["go_speed"]
    sets = [(a, b) for a, b in runs(still) if (b - a + 1) / m.fps >= SPRINT["set_s"] and b <= before + m.fps]
    if not sets:
        return None
    hold = SPRINT["go_frames"]
    return next((i for i in range(sets[-1][1] + 1, m.n - hold) if moving[i:i + hold].all()), None)


def analyse(poses, clip, running):
    """The "sprint" block of an athletics report."""
    m = _motion_of(poses, clip, running)
    cadence = running["measurements"]["cadence"]["value"]
    hz = None if cadence is None else cadence / 60
    out = {"measurements": {
        "step_frequency": measure("Step frequency", hz, unit="Hz"),
        "stride_frequency": measure("Stride frequency (one stride = two steps)", None if hz is None else hz / 2, unit="Hz")},
        "phases": []}
    if m is None:
        return out
    a, b = running["start_frame"] - m.start, running["end_frame"] - m.start
    side = running["view"] == "side"
    why = "needs a true side view"
    go = first_movement(m, a)
    out["measurements"]["first_movement"] = measure(
        "First movement from the set position (time in the clip)", None if go is None else (m.start + go) / m.fps,
        "no still set position was seen before the running", "s")
    out["measurements"]["reaction_time"] = measure(
        "Starting reaction time", None,
        "the start signal is not in the picture; subtract its time in the clip from the first movement", "s")
    vx = m.speed_x(SPRINT["smooth_s"])
    d = float(np.sign(quiet(np.nanmedian, vx[a:b + 1])) or 1)
    v = d * vx
    part = v[a:b + 1]
    mean = median(part) if side else None
    if mean is not None and mean < 0.5:
        side, why, mean = False, "the athlete does not move across the picture (treadmill or towards the camera)", None
    top = float(quiet(np.nanpercentile, part, 98)) if side else None
    stride = None if mean is None or not hz else mean / (hz / 2)
    out["measurements"].update({
        "speed_mean": measure("Speed across the picture (median)", mean, why, "torso lengths/s"),
        "speed_top": measure("Fastest speed seen in the clip", top, why, "torso lengths/s"),
        "stride_length": measure("Stride length (two steps)", stride, why, "torso lengths")})
    if not side:
        out["measurements"]["acceleration"] = measure("Acceleration", None, why, "torso lengths/s²")
        return out

    lean = m.lean(d)
    slowest = float(quiet(np.nanpercentile, part, 5))
    if slowest >= SPRINT["steady"] * top:
        spans = [("steady speed", a, b)]
    else:
        with np.errstate(invalid="ignore"):
            fast = v[a:b + 1] >= SPRINT["top"] * top
        found = max(runs(fast), key=lambda r: r[1] - r[0], default=(0, 0))
        t0, t1 = a + found[0], a + found[1]
        spans = []
        if t0 > a and top - quiet(np.nanmin, v[a:t0 + 1]) >= SPRINT["rise"] * top:
            driving = [f for f in range(a, t0) if lean[f] >= SPRINT["drive_lean"]]
            split = max(driving) + 1 if driving else a
            spans += [("drive (early acceleration)", a, split - 1), ("acceleration", split, t0 - 1)]
        spans.append(("top speed", t0, t1))
        if t1 < b and top - quiet(np.nanmin, v[t1:b + 1]) >= SPRINT["fall"] * top:
            spans.append(("deceleration", t1 + 1, b))
    spans = [s for s in spans if (s[2] - s[1] + 1) / m.fps >= SPRINT["min_phase_s"]]

    gain = [s for s in spans if "acceleration" in s[0]]
    slope = None
    if gain:
        lo, hi = gain[0][1], gain[-1][2]
        t, y = np.arange(lo, hi + 1) / m.fps, v[lo:hi + 1]
        ok = np.isfinite(y)
        slope = float(np.polyfit(t[ok], y[ok], 1)[0]) if ok.sum() >= 5 else None
    none = "no accelerating stretch was seen"
    out["measurements"]["acceleration"] = measure("Acceleration", slope, none, "torso lengths/s²")

    for name, lo, hi in spans:
        w = slice(lo, hi + 1)
        ms = {"speed": measure("Speed (median)", median(v[w]), unit="torso lengths/s"),
              "trunk_lean": measure("Forward trunk lean", median(lean[w]))}
        for s, (hip, knee, _) in ((k, LEGS[k]) for k in NAMES):
            thigh = m.k[w, knee] - m.k[w, hip]
            ms[f"knee_drive_{NAMES[s]}"] = measure(f"Furthest {NAMES[s]} thigh forward",
                                                   largest(np.degrees(np.arctan2(d * thigh[:, 0], thigh[:, 1]))))
            ms[f"knee_bend_{NAMES[s]}"] = measure(f"Largest {NAMES[s]} knee bend", largest(m.knee_bend(s)[w]))
        hips = (m.k[w, L_HIP, 1] + m.k[w, R_HIP, 1]) / 2
        trend = np.polyval(np.polyfit(np.arange(len(hips))[np.isfinite(hips)], hips[np.isfinite(hips)], 1), np.arange(len(hips))) \
            if np.isfinite(hips).sum() >= 5 else np.full(len(hips), np.nan)
        ms["hip_bounce"] = measure("Up and down movement of the hips",
                                   float(quiet(np.nanpercentile, (hips - trend) / m.s[w], 95)
                                         - quiet(np.nanpercentile, (hips - trend) / m.s[w], 5)), unit="torso lengths")
        out["phases"].append({"name": name, "start_frame": m.start + lo, "end_frame": m.start + hi,
                              "start_seconds": round((m.start + lo) / m.fps, 2),
                              "end_seconds": round((m.start + hi) / m.fps, 2), "measurements": ms})
    return out
