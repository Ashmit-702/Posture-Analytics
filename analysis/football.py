"""Football: find kicks and running in body keypoints, and choose whom to report on.

There is no ball detection. A "kick" is a kick-shaped leg swing and the "strike" is the frame in
which the swinging foot passes the planted foot: an ESTIMATE, never confirmed ball contact.
Both detectors read sideways movement in the picture, so they need a side or angled view; a kick
or a run towards the camera is not seen.

Nothing here is judged good or bad: there are no validated football limits in this project.
All numbers below are experimental detection settings. Lengths are in torso lengths
(mid-shoulder to mid-hip), angles in degrees, times in seconds.
"""
import warnings

import numpy as np

from analysis.basketball_config import METRIC_CONF
from analysis.measurements import camera_view, facing
from analysis.metrics import L_ANK, L_HIP, L_KNE, L_SHO, R_ANK, R_HIP, R_KNE, R_SHO
from analysis.signals import Body, split_at_jumps

KICK = {
    "min_foot_speed": 10.0,     # torso lengths per second, camera movement removed
    "max_plant_ratio": 0.35,    # planted foot speed as a share of the swinging foot's peak
    "max_pass_height": 0.35,    # the kicking foot passes low; a running stride passes high
    "min_backswing": 60.0,      # knee bend reached before the strike
    "max_strike_bend": 65.0,    # the knee has opened again at the strike; a running stride has not
    "min_extension": 35.0,      # knee opening from the backswing through the strike
    "min_behind": 0.5,          # foot this far behind the plant foot before ...
    "min_ahead": 0.5,           # ... and this far in front of it after
    "max_reversal": 0.15,       # a real swing moves one way; ankles swapping left/right jump back and forth
    "min_cover": 0.7,           # share of frames around the strike with both legs seen
    "sure_cover": 0.8,
    "sure_confidence": 0.5,
    "min_gap_s": 0.8,
}
RUN = {
    "min_step_s": 0.2, "max_step_s": 0.5,   # 120-300 steps per minute
    "min_crossings": 5,                     # four full steps
    "max_irregularity": 0.3,                # spread of step times / mean
    "min_stride": 0.5,                      # feet at least this far apart between two crossings
    "min_lift": 0.25,                       # one foot clearly higher while passing; walking is not
}
MIN_FPS = 24.0
MIN_TORSO_PX = 25.0
MIN_TRACK_S = 0.5
AMBIGUOUS_MARGIN = 0.1
FRONT_HIPS = 0.30           # hip width / torso length below this cannot be a front-on view
SELECTED = ("identified", "manual", "only_person")

LEGS = {"L": (L_SHO, L_HIP, L_KNE, L_ANK), "R": (R_SHO, R_HIP, R_KNE, R_ANK)}
NAMES = {"L": "left", "R": "right"}

SUPPORTED = [
    "kick-like leg swing, with the kicking leg and estimated phases",
    "knee bend, thigh angle and trunk lean at the backswing and the estimated strike (side or angled view)",
    "plant-foot position relative to the hips",
    "running cadence, knee drive, trunk lean and left/right differences (side or angled view)",
]
UNSUPPORTED = [
    "ball contact, ball speed or shot direction (the ball is not detected)",
    "running speed, stride length in metres (no calibration)",
    "ground contact time and flight phases (not reliable at this frame rate and without a ground model)",
    "good/bad technique verdicts or scores (no validated limits)",
    "movement towards or away from the camera",
]


def _quiet(fn, *a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(fn(*a))


class Legs:
    """Leg signals of one Body with the camera movement removed."""

    def __init__(self, body):
        self.b = body
        self.fps, self.n = body.fps, body.n
        self.k = body.kp - body.camera[:, None, :]
        self.s = body.scale
        self.speed, self.flex = {}, {}
        for side, (_, _, _, ank) in LEGS.items():
            step = np.gradient(self.k[:, ank], axis=0) if self.n > 1 else np.zeros((self.n, 2))
            self.speed[side] = np.linalg.norm(step, axis=1) * self.fps / self.s
            self.flex[side] = 180 - body.knee(side)

    def seen(self, joints, i, spread=1):
        """True when the joints were clearly seen around frame i."""
        lo, hi = max(0, i - spread), min(self.n, i + spread + 1)
        ok = (self.b.conf[lo:hi][:, joints] >= METRIC_CONF) & self.b.inside[lo:hi][:, joints]
        return bool(ok.all(axis=1).mean() >= 0.6)


def _value(value, reason="", unit="deg"):
    ok = value is not None and np.isfinite(value)
    digits = 0 if unit == "deg" else 2
    return {"value": (int(round(value)) if digits == 0 else round(float(value), digits)) if ok else None,
            "unit": unit, "reason": "" if ok else reason}


def _forward_angle(from_pt, to_pt, direction):
    """Angle of from->to against the downward vertical, positive towards the direction of movement."""
    v = to_pt - from_pt
    return float(np.degrees(np.arctan2(direction * v[0], v[1])))


def _trunk(k, i, direction):
    v = (k[i, L_SHO] + k[i, R_SHO] - k[i, L_HIP] - k[i, R_HIP]) / 2
    return float(np.degrees(np.arctan2(direction * v[0], -v[1])))


def _view(body, lo, hi):
    """camera_view, but front-on only when the hips agree: in a kick or a stride the shoulders
    twist against the hips and can look square to the camera when the legs are not."""
    view, ratio = camera_view(body, lo, hi)
    if view == "front":
        k = body.kp[max(0, lo):hi + 1]
        hips = np.abs(k[:, L_HIP, 0] - k[:, R_HIP, 0]) / body.scale[max(0, lo):hi + 1]
        if np.isfinite(hips).any() and _quiet(np.nanmedian, hips) < FRONT_HIPS:
            view = "oblique"
    return view, ratio


def _kick_at(legs, i, swing, plant):
    """A kick whose swinging foot passes the planted foot at frame i, or None."""
    fps, k, s = legs.fps, legs.k, legs.s
    a_s, a_p = LEGS[swing][3], LEGS[plant][3]
    rel = (k[:, a_s, 0] - k[:, a_p, 0]) / s
    if not (np.isfinite(rel[i - 1]) and np.isfinite(rel[i]) and (rel[i - 1] < 0) != (rel[i] < 0)):
        return None
    d = 1.0 if rel[i] > rel[i - 1] else -1.0
    near = slice(max(0, i - 2), i + 3)
    if not np.isfinite(legs.speed[swing][near]).any() or not np.isfinite(legs.speed[plant][near]).any():
        return None
    peak = _quiet(np.nanmax, legs.speed[swing][near])
    if peak < KICK["min_foot_speed"]:
        return None
    ratio = _quiet(np.nanmedian, legs.speed[plant][near]) / peak
    if ratio > KICK["max_plant_ratio"]:
        return None
    height = float((k[i, a_p, 1] - k[i, a_s, 1]) / s[i])        # positive = swinging foot higher
    if not height <= KICK["max_pass_height"]:
        return None
    back = slice(max(0, i - int(0.4 * fps)), i + 1)
    ahead = slice(i, i + int(round(0.2 * fps)) + 1)
    if not np.isfinite(legs.flex[swing][back]).any() or not np.isfinite(legs.flex[swing][ahead]).any():
        return None
    bend = _quiet(np.nanmax, legs.flex[swing][back])
    opening = bend - _quiet(np.nanmin, legs.flex[swing][ahead])
    if (bend < KICK["min_backswing"] or opening < KICK["min_extension"]
            or not legs.flex[swing][i] <= KICK["max_strike_bend"]):
        return None
    before = d * rel[max(0, i - int(0.35 * fps)):i + 1]
    after = d * rel[i:i + int(0.35 * fps) + 1]
    if not (np.isfinite(before).any() and np.isfinite(after).any()):
        return None
    if _quiet(np.nanmin, before) > -KICK["min_behind"] or _quiet(np.nanmax, after) < KICK["min_ahead"]:
        return None
    lo, hi = max(0, i - int(0.3 * fps)), min(legs.n, i + int(0.2 * fps) + 1)
    # measured keypoints, not the smoothed ones, which would hide the jumps
    raw = legs.b.raw - legs.b.camera[:, None, :]
    around = d * (raw[max(0, i - 4):i + 3, a_s, 0] - raw[max(0, i - 4):i + 3, a_p, 0]) / s[i]
    if np.any(np.diff(around[np.isfinite(around)]) < -KICK["max_reversal"]):
        return None
    both = [LEGS[swing][1], LEGS[swing][2], a_s, a_p]
    cover = float(legs.b.measured[lo:hi][:, both].all(axis=1).mean())
    if cover < KICK["min_cover"]:
        return None
    clip01 = lambda x: float(np.clip(x, 0, 1))
    confidence = (0.25 * clip01((peak - KICK["min_foot_speed"]) / 8) + 0.25 * clip01(1 - ratio / KICK["max_plant_ratio"])
                  + 0.20 * clip01((bend - KICK["min_backswing"]) / 40)
                  + 0.15 * clip01((KICK["max_pass_height"] - height) / KICK["max_pass_height"]) + 0.15 * cover)
    return {"i": i, "swing": swing, "plant": plant, "d": d, "peak": peak, "cover": cover, "confidence": confidence, "rel": rel}


def find_kicks(body):
    """Kicks of one Body, frames given as clip frames."""
    if body.fps < MIN_FPS or body.n < int(0.5 * body.fps) or not np.isfinite(body.scale).any():
        return []
    if np.nanmedian(body.scale) < MIN_TORSO_PX or not body.torso_seen:
        return []
    legs = Legs(body)
    found = [c for swing, plant in (("L", "R"), ("R", "L")) for i in range(1, body.n)
             if (c := _kick_at(legs, i, swing, plant))]
    kept = []
    for c in sorted(found, key=lambda c: -c["confidence"]):
        if all(abs(c["i"] - o["i"]) >= KICK["min_gap_s"] * body.fps for o in kept):
            kept.append(c)
    return [_describe(legs, c) for c in sorted(kept, key=lambda c: c["i"])]


def _describe(legs, c):
    """Phases and measurements of one detected kick."""
    body, fps, k, i, d = legs.b, legs.fps, legs.k, c["i"], c["d"]
    swing, plant = c["swing"], c["plant"]
    _, hip, knee, ankle = LEGS[swing]
    rel = d * c["rel"]
    lo = max(0, i - int(0.4 * fps))
    top = lo + int(np.nanargmin(rel[lo:i + 1]))
    # the backswing starts where the foot began to move back
    start = top
    while start > max(0, top - int(0.5 * fps)) and rel[start - 1] - rel[start] > 0.02:
        start -= 1
    start = start if top - start >= 2 else None
    stop = min(legs.n, i + int(0.6 * fps) + 1)
    finish = i + int(np.nanargmax(rel[i:stop]))
    clip = body.start

    phases = []
    if start is not None and start < top:
        phases.append(("backswing", start, top))
    if i - 1 >= top + 1:
        phases.append(("forward swing", top + 1, i - 1))
    phases.append(("strike (estimated)", i, i))
    if finish > i:
        phases.append(("follow-through", i + 1, finish))

    view, ratio = _view(body, (start if start is not None else top) - int(0.3 * fps), i)
    bad_view = None if view in ("side", "oblique") else (
        "the camera view could not be determined" if view is None else f"needs a side or angled view, this one is from the {view}")

    def measure(joints, at, fn, unit="deg"):
        if bad_view:
            return _value(None, bad_view, unit)
        if not legs.seen(joints, at):
            return _value(None, "the joints were hidden, blurred or out of the frame", unit)
        return _value(fn(at), "not visible", unit)

    bend_at = lo + int(np.nanargmax(legs.flex[swing][lo:i + 1]))
    leg = [hip, knee, ankle]
    thigh = lambda f: _forward_angle(k[f, hip], k[f, knee], d)
    trunk = [L_SHO, R_SHO, L_HIP, R_HIP]
    at_strike = measure(leg, i, lambda f: legs.flex[swing][f])
    backswing = measure(leg, bend_at, lambda f: legs.flex[swing][f])
    extension = (_value(backswing["value"] - at_strike["value"])
                 if backswing["value"] is not None and at_strike["value"] is not None
                 else _value(None, backswing["reason"] or at_strike["reason"]))
    measurements = {
        "knee_bend_backswing": {"name": "Kicking knee bend in the backswing", **backswing},
        "knee_bend_strike": {"name": "Kicking knee bend at the strike", **at_strike},
        "knee_extension": {"name": "Knee extension, backswing to strike", **extension},
        "thigh_angle_backswing": {"name": "Thigh angle at the end of the backswing (negative = behind the body)",
                                  **measure([hip, knee], top, thigh)},
        "thigh_angle_strike": {"name": "Thigh angle at the strike", **measure([hip, knee], i, thigh)},
        "thigh_angle_follow": {"name": "Thigh angle at the end of the follow-through",
                               **measure([hip, knee], finish, thigh)},
        "trunk_lean_strike": {"name": "Trunk lean at the strike (positive = forwards)",
                              **measure(trunk, i, lambda f: _trunk(k, f, d))},
        "plant_knee_bend": {"name": "Plant-leg knee bend at the strike",
                            **measure(list(LEGS[plant][1:]), i, lambda f: legs.flex[plant][f])},
        "plant_foot_offset": {"name": "Plant foot ahead of the hips at the strike (negative = behind)",
                              **measure([LEGS[plant][3], L_HIP, R_HIP], i, lambda f: d * (
                                  k[f, LEGS[plant][3], 0] - (k[f, L_HIP, 0] + k[f, R_HIP, 0]) / 2) / legs.s[f],
                                  unit="torso lengths")},
    }
    sure = c["confidence"] >= KICK["sure_confidence"] and c["cover"] >= KICK["sure_cover"] and not bad_view
    end = phases[-1][2]
    return {
        "status": "detected" if sure else "uncertain", "confidence": round(float(c["confidence"]), 2),
        "kicking_leg": NAMES[swing], "plant_leg": NAMES[plant], "direction": "right" if d > 0 else "left",
        "view": view, "view_ratio": ratio,
        "start_frame": clip + phases[0][1], "end_frame": clip + end, "strike_frame": clip + i,
        "strike_seconds": round((clip + i) / fps, 2), "strike_uncertainty_frames": max(1, int(round(0.07 * fps))),
        "contact_confirmed": False,
        "phases": [{"name": n, "start_frame": clip + a, "end_frame": clip + b, "start_seconds": round((clip + a) / fps, 2),
                    "end_seconds": round((clip + b) / fps, 2)} for n, a, b in phases],
        "measurements": measurements,
    }


def find_running(body):
    """The longest stretch of running in one Body, or None."""
    if body.fps < MIN_FPS or not np.isfinite(body.scale).any() or np.nanmedian(body.scale) < MIN_TORSO_PX:
        return None
    legs = Legs(body)
    fps, k, s = legs.fps, legs.k, legs.s
    rel = (k[:, R_ANK, 0] - k[:, L_ANK, 0]) / s
    crossings = [i for i in range(1, body.n)
                 if np.isfinite(rel[i - 1]) and np.isfinite(rel[i]) and (rel[i - 1] < 0) != (rel[i] < 0)]

    def stride(a, b):
        return np.isfinite(rel[a:b]).all() and np.abs(rel[a:b]).max() >= RUN["min_stride"]

    runs, run = [], crossings[:1]
    for a, b in zip(crossings, crossings[1:]):
        if RUN["min_step_s"] <= (b - a) / fps <= RUN["max_step_s"] and stride(a, b):
            run.append(b)
        else:
            runs.append(run)
            run = [b]
    runs.append(run)
    lift = np.abs(k[:, L_ANK, 1] - k[:, R_ANK, 1]) / s
    good = []
    for r in runs:
        if len(r) < RUN["min_crossings"]:
            continue
        steps = np.diff(r) / fps
        passing = [_quiet(np.nanmax, lift[i - 1:i + 1]) for i in r]
        if steps.std() / steps.mean() <= RUN["max_irregularity"] and np.median(passing) >= RUN["min_lift"]:
            good.append(r)
    if not good:
        return None
    r = max(good, key=len)
    a, b = r[0], r[-1]
    steps = np.diff(r) / fps
    view, ratio = _view(body, a, b)
    travel = (k[b, L_HIP, 0] + k[b, R_HIP, 0] - k[a, L_HIP, 0] - k[a, R_HIP, 0]) / 2 / _quiet(np.nanmedian, s[a:b + 1])
    d = float(np.sign(travel)) if abs(travel) / ((b - a) / fps) > 0.5 else float(facing(body, a, b))
    bad_view = None if view in ("side", "oblique") else "needs a side or angled view"

    def leg_peak(side, fn):
        """Median over strides of the largest value of one leg, clearly seen frames only."""
        joints = list(LEGS[side][1:])
        ok = ((body.conf[:, joints] >= METRIC_CONF) & body.inside[:, joints]).all(axis=1)
        series = np.where(ok, fn(side), np.nan)
        peaks = [_quiet(np.nanmax, series[x:y + 1]) for x, y in zip(r[::2], r[2::2])
                 if np.isfinite(series[x:y + 1]).mean() > 0.6]
        return float(np.median(peaks)) if peaks else None

    def thigh(side):
        _, hip, knee, _ = LEGS[side]
        v = k[:, knee] - k[:, hip]
        return np.degrees(np.arctan2(d * v[:, 0], v[:, 1]))

    hidden = bad_view or (None if d else "it is unclear which way the player moves")
    measurements = {"cadence": {"name": "Cadence", **_value(60 / steps.mean(), unit="steps/min")}}
    drive, bend = {}, {}
    for side, name in NAMES.items():
        drive[side] = leg_peak(side, thigh) if not hidden else None
        bend[side] = leg_peak(side, lambda x: legs.flex[x]) if not bad_view else None
        measurements[f"knee_drive_{name}"] = {"name": f"Knee drive, {name} thigh forward",
                                              **_value(drive[side], hidden or "the leg was not clearly visible")}
        measurements[f"swing_knee_bend_{name}"] = {"name": f"Largest {name} knee bend in the swing",
                                                   **_value(bend[side], bad_view or "the leg was not clearly visible")}
    for mid, label, values in (("knee_drive_difference", "Knee drive, left minus right", drive),
                               ("knee_bend_difference", "Swing knee bend, left minus right", bend)):
        ok = view == "side" and None not in values.values()
        measurements[mid] = {"name": label, **_value(values["L"] - values["R"] if ok else None,
                                                     "needs a true side view and both legs visible")}
    lean = [_trunk(k, i, d) for i in range(a, b + 1) if legs.seen([L_SHO, R_SHO, L_HIP, R_HIP], i, 0)] if not hidden else []
    measurements["trunk_lean"] = {"name": "Trunk lean (positive = forwards)",
                                  **_value(float(np.median(lean)) if lean else None, hidden or "the trunk was not clearly visible")}
    return {"start_frame": body.start + a, "end_frame": body.start + b, "steps": len(r) - 1,
            "start_seconds": round((body.start + a) / fps, 2), "end_seconds": round((body.start + b) / fps, 2),
            "leg_passing_frames": [body.start + i for i in r], "view": view, "view_ratio": ratio,
            "measurements": measurements}


class Player:
    def __init__(self, track, kicks, running):
        self.track, self.kicks, self.running = track, kicks, running
        self.number = None

    @property
    def frames(self):
        return min(self.track.poses), max(self.track.poses)


def build_players(clip):
    """Tracked people seen long enough, numbered 1.. by size, centrality and time on screen."""
    fps, w, h = clip["fps"], clip["w"], clip["h"]
    players = []
    for t in clip["tracks"]:
        if len(t.poses) < MIN_TRACK_S * fps:
            continue
        kicks, running = [], None
        for a, b in split_at_jumps(t.poses, fps):
            if b - a < 0.4 * fps:
                continue
            body = Body(t.poses, fps, a, b, w, h, clip["camera"])
            kicks += find_kicks(body)
            r = find_running(body)
            if r and (running is None or r["steps"] > running["steps"]):
                running = r
        players.append(Player(t, kicks, running))

    def prominence(p):
        boxes = np.array([p.track.boxes[f] for f in p.track.poses if f in p.track.boxes])
        bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        off = np.hypot((boxes[:, 0] + bw / 2) / w - 0.5, (boxes[:, 1] + bh / 2) / h - 0.5)
        return float(np.median(bw * bh * (1 - np.minimum(off, 0.7)))) * len(boxes) ** 0.5

    players.sort(key=prominence, reverse=True)
    for i, p in enumerate(players):
        p.number = i + 1
    return players


def choose(players, person="auto"):
    """(status, player or None, reason). Nobody is picked by size when nothing shows who to report on."""
    if not players:
        return "no_person", None, "No person was seen clearly enough to follow."
    if person != "auto":
        pick = next((p for p in players if p.number == int(person)), None)
        if pick is None:
            return "not_found", None, f"Person {person} does not exist. {len(players)} people can be selected."
        return "manual", pick, f"Person {person} was selected by the user."
    for label, score, close in (
            ("kick", lambda p: max((k["confidence"] for k in p.kicks), default=0.0),
             lambda best, other: best - other < AMBIGUOUS_MARGIN),
            ("run", lambda p: p.running["steps"] if p.running else 0, lambda best, other: other >= 0.8 * best)):
        ranked = sorted((p for p in players if score(p) > 0), key=score, reverse=True)
        if not ranked:
            continue
        if len(ranked) > 1 and close(score(ranked[0]), score(ranked[1])):
            return "ambiguous", None, (f"More than one person shows a clear {label}: numbers {ranked[0].number} and "
                                       f"{ranked[1].number}. Choose the person to follow.")
        return "identified", ranked[0], f"This person shows the clearest {label}."
    if len(players) == 1:
        return "only_person", players[0], "Only one person is visible; no kick or running was recognised."
    return "no_movement", None, "No kick or running was recognised. Choose a person to follow, or upload another clip."


def analyse_people(clip, person="auto"):
    """Everything about a tracked clip that needs no video access."""
    players = build_players(clip)
    status, pick, reason = choose(players, person)
    kicks = [{"number": i + 1, **k} for i, k in enumerate(pick.kicks)] if pick else []
    running = pick.running if pick else None
    findings = []
    if clip["fps"] < MIN_FPS:
        findings.append({"level": "blocking", "topic": "frame rate",
                         "text": f"{clip['fps']:.0f} frames per second is too low to follow a leg swing.",
                         "advice": "Record at 30 fps or more, ideally 60."})
    if clip["cuts"]:
        findings.append({"level": "note", "topic": "editing", "text": f"The clip has {len(clip['cuts'])} scene cut(s). "
                         "People are not matched across cuts.", "advice": "Upload one unedited recording."})
    if pick:
        boxes = [pick.track.boxes[f] for f in pick.track.poses if f in pick.track.boxes]
        height = float(np.median([b[3] - b[1] for b in boxes]))
        if height < 150:
            findings.append({"level": "limit", "topic": "distance", "text": f"The player is only {height:.0f} pixels tall.",
                             "advice": "Move closer or zoom in."})
    sure = [k for k in kicks if k["status"] == "detected"]
    analysed = status in SELECTED and bool(kicks or running)
    if not analysed:
        rating = "Not enough data"
        text = "Not assessed. " + (reason if status not in SELECTED else
                                   "No kick or running was recognised. Film from the side with the whole body in view.")
    else:
        parts = []
        if kicks:
            parts.append(f"{len(sure)} clear and {len(kicks) - len(sure)} uncertain kick-like swing(s)")
        if running:
            parts.append(f"{running['steps']} running steps")
        rating = "Measured only"
        text = f"Found {' and '.join(parts)}. Measured, not judged. Ball contact is not detected."
    return {"players": players, "status": status, "pick": pick, "reason": reason, "kicks": kicks, "running": running,
            "findings": findings, "result": "analysed" if analysed else "insufficient_data",
            "conclusion": {"rating": rating, "text": text}}
