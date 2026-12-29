"""Football: find kicks and running in body keypoints, and choose whom to report on.

A "kick" is a kick-shaped leg swing and the "strike" is the frame in which the swinging foot
passes the planted foot: an ESTIMATE, never confirmed ball contact. When the optional ball model
is installed (pipeline/ball.py) a candidate stays "detected" only if a ball left the kicking foot.
Both detectors read sideways movement in the picture, so they need a side or angled view; a kick
or a run towards the camera is not seen.

Nothing here is judged good or bad: there are no validated football limits in this project.
All numbers below are experimental detection settings. Lengths are in torso lengths
(mid-shoulder to mid-hip), angles in degrees, times in seconds.
"""
import numpy as np

from analysis.gait import (LEGS, MIN_FPS, MIN_TORSO_PX, NAMES, Legs, _quiet, _trunk, _value, _view,
                           find_running)
from analysis.measurements import facing
from analysis.metrics import L_ANK, L_HIP, L_SHO, R_HIP, R_SHO
from analysis.signals import Body, split_at_jumps

KICK = {
    "min_foot_speed": 10.0,     # torso lengths per second, camera movement removed
    "max_plant_ratio": 0.35,    # planted foot speed as a share of the swinging foot's peak
    "max_pass_height": 0.35,    # the kicking foot passes low; a running stride passes high
    "min_backswing": 60.0,      # knee bend reached before the strike
    "max_strike_bend": 65.0,    # the knee has opened again at the strike; a running stride has not
    "min_extension": 35.0,      # knee opening from the backswing through the strike
    "min_behind": 0.8,          # the feet at least this far apart (in the picture) before the strike
    "min_travel": 1.2,          # how far the foot moves, from there to just after the strike
    "max_reversal": 0.15,       # two steps this long in opposite directions are jitter, not a swing
    "running_margin_s": 0.3,    # a swing this far inside a stretch of running is a stride
    "min_cover": 0.7,           # share of frames around the strike with both legs seen
    "sure_cover": 0.8,
    "sure_confidence": 0.5,
    "min_gap_s": 0.8,
    "clear_torso_px": 60.0,     # keypoints of smaller players are less reliable when choosing whom to report
}
MIN_TRACK_S = 0.5
AMBIGUOUS_MARGIN = 0.1
SELECTED = ("identified", "manual", "only_person")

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


def _forward_angle(from_pt, to_pt, direction):
    """Angle of from->to against the downward vertical, positive towards the direction of movement."""
    v = to_pt - from_pt
    return float(np.degrees(np.arctan2(direction * v[0], v[1])))


def _kick_at(legs, j, swing, plant):
    """A kick whose swinging foot is fastest around frame j, or None.

    Works on distances in the picture, not on left/right movement, so it does not matter which way
    the player faces and a follow-through across the body still counts. Movement straight towards
    or away from the camera stays invisible.
    """
    fps, k, s = legs.fps, legs.k, legs.s
    speed, other = legs.speed[swing], legs.speed[plant]
    if not (speed[j] >= KICK["min_foot_speed"] and speed[j] >= _quiet(np.nanmax, speed[max(0, j - 3):j + 4])):
        return None
    a_s, a_p = LEGS[swing][3], LEGS[plant][3]
    apart = (k[:, a_s] - k[:, a_p]) / s[:, None]
    sep = np.linalg.norm(apart, axis=1)
    near = slice(max(0, j - 2), j + 3)
    if not np.isfinite(other[near]).any():
        return None
    peak = float(speed[j])
    ratio = _quiet(np.nanmedian, other[near]) / peak
    if ratio > KICK["max_plant_ratio"]:
        return None
    # the strike: the frame near the speed peak in which the foot comes closest to the planted one
    around = [f for f in range(max(1, j - 2), min(legs.n, j + 4)) if np.isfinite(sep[f])]
    if not around:
        return None
    i = min(around, key=lambda f: sep[f])
    height = float((k[i, a_p, 1] - k[i, a_s, 1]) / s[i])        # positive = swinging foot higher
    if not height <= KICK["max_pass_height"]:
        return None
    lo = max(0, i - int(0.4 * fps))
    ahead = slice(i, i + int(round(0.2 * fps)) + 1)
    if not np.isfinite(sep[lo:i + 1]).any():
        return None
    top = lo + int(np.nanargmax(sep[lo:i + 1]))
    if sep[top] < KICK["min_behind"] or top >= i:
        return None
    if not np.isfinite(legs.flex[swing][lo:i + 1]).any() or not np.isfinite(legs.flex[swing][ahead]).any():
        return None
    bend = _quiet(np.nanmax, legs.flex[swing][lo:i + 1])
    opening = bend - _quiet(np.nanmin, legs.flex[swing][ahead])
    if (bend < KICK["min_backswing"] or opening < KICK["min_extension"]
            or not legs.flex[swing][i] <= KICK["max_strike_bend"]):
        return None
    moved = apart[i:i + int(0.25 * fps) + 1] - apart[top]
    moved = moved[np.isfinite(moved).all(axis=1)]
    if not len(moved):
        return None
    far = moved[np.argmax(np.linalg.norm(moved, axis=1))]
    travel = float(np.linalg.norm(far))
    if travel < KICK["min_travel"]:
        return None
    # measured keypoints, not the smoothed ones, which would hide the jumps. A swing is a curve;
    # swapped or jumping ankles go out and straight back again.
    steps = np.diff((legs.b.raw[:, a_s] - legs.b.camera)[max(0, i - 4):i + 1], axis=0) / s[i]
    for one, two in zip(steps, steps[1:]):
        sizes = np.linalg.norm(one), np.linalg.norm(two)
        if np.isfinite(sizes).all() and min(sizes) > KICK["max_reversal"] and one @ two < -0.5 * sizes[0] * sizes[1]:
            return None
    lo_c, hi = max(0, i - int(0.3 * fps)), min(legs.n, i + int(0.2 * fps) + 1)
    both = [LEGS[swing][1], LEGS[swing][2], a_s, a_p]
    cover = float(legs.b.measured[lo_c:hi][:, both].all(axis=1).mean())
    if cover < KICK["min_cover"]:
        return None
    d = float(np.sign(far[0])) if abs(far[0]) > 0.3 else float(facing(legs.b, top, i) or np.sign(far[0]) or 1)
    clip01 = lambda x: float(np.clip(x, 0, 1))
    confidence = (0.25 * clip01((peak - KICK["min_foot_speed"]) / 8) + 0.25 * clip01(1 - ratio / KICK["max_plant_ratio"])
                  + 0.20 * clip01((bend - KICK["min_backswing"]) / 40)
                  + 0.15 * clip01((KICK["max_pass_height"] - height) / KICK["max_pass_height"]) + 0.15 * cover)
    return {"i": i, "swing": swing, "plant": plant, "d": d, "peak": peak, "cover": cover, "confidence": confidence,
            "rel": apart[:, 0]}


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
    if kept and (running := find_running(body)):
        margin = KICK["running_margin_s"] * body.fps
        # a kick at the end of a run-up is the last step or later; anything earlier is a stride
        kept = [c for c in kept if not (running["start_frame"] - body.start - margin <= c["i"]
                                        <= running["end_frame"] - body.start - margin / 3)]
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
        "contact_confirmed": False, "source": "pose", "torso_pixels": int(round(float(np.nanmedian(legs.s)))),
        "phases": [{"name": n, "start_frame": clip + a, "end_frame": clip + b, "start_seconds": round((clip + a) / fps, 2),
                    "end_seconds": round((clip + b) / fps, 2)} for n, a, b in phases],
        "measurements": measurements,
    }


def ball_kick(player, clip, frame, evidence):
    """A kick known only from the ball leaving a player's legs: the pose showed no usable swing."""
    fps = clip["fps"]
    poses = player.track.poses
    kp, sc = poses[min(poses, key=lambda f: abs(f - frame))]
    ankles = {side: float(kp[LEGS[side][3]][1]) for side in ("L", "R") if sc[LEGS[side][3]] >= 0.5}
    leg = NAMES[max(ankles, key=ankles.get)] if len(ankles) == 2 else "unclear"
    start, end = max(0, frame - int(0.3 * fps)), min(clip["n"] - 1, frame + int(0.3 * fps))
    reason = "found from the ball's movement; the leg swing itself could not be measured"
    names = {"knee_bend_backswing": "Kicking knee bend in the backswing", "knee_bend_strike": "Kicking knee bend at the strike",
             "knee_extension": "Knee extension, backswing to strike", "trunk_lean_strike": "Trunk lean at the strike"}
    torso = [np.linalg.norm((k[L_SHO] + k[R_SHO] - k[L_HIP] - k[R_HIP]) / 2) for f, (k, _) in poses.items()
             if abs(f - frame) <= fps]
    return {
        "status": "uncertain", "confidence": 0.5, "kicking_leg": leg,
        "plant_leg": {"left": "right", "right": "left"}.get(leg, "unclear"), "direction": "unclear",
        "view": None, "view_ratio": None, "start_frame": start, "end_frame": end, "strike_frame": frame,
        "strike_seconds": round(frame / fps, 2), "strike_uncertainty_frames": max(2, int(round(0.1 * fps))),
        "contact_confirmed": False, "torso_pixels": int(round(float(np.median(torso)))), "source": "ball", "ball": evidence,
        "phases": [{"name": "strike (estimated)", "start_frame": frame, "end_frame": frame,
                    "start_seconds": round(frame / fps, 2), "end_seconds": round(frame / fps, 2)}],
        "measurements": {k: {"name": v, **_value(None, reason)} for k, v in names.items()},
    }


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
            ("kick", lambda p: max((k["confidence"] * _clarity(k) + _ball_left(k) for k in p.kicks), default=0.0),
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


def _clarity(kick):
    return float(np.clip(kick.get("torso_pixels", KICK["clear_torso_px"]) / KICK["clear_torso_px"], 0.4, 1.0))


def _ball_left(kick):
    return 1.0 if kick.get("ball", {}).get("status") == "left_foot" else 0.0


def analyse_people(clip, person="auto", ball_check=None):
    """Everything about a tracked clip that needs no video access.

    ball_check(players) may look for the ball and attach evidence to their kicks.
    """
    players = build_players(clip)
    if ball_check:
        ball_check(players)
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
        left = int(sum(map(_ball_left, kicks)))
        ball = "Ball contact is not detected."
        if ball_check and kicks:
            ball = (f"A ball left the kicking foot in {left} of them; contact is not confirmed." if left
                    else "No ball was seen leaving the kicking foot, so nothing shows that a ball was struck.")
        text = f"Found {' and '.join(parts)}. Measured, not judged. {ball}"
    return {"players": players, "status": status, "pick": pick, "reason": reason, "kicks": kicks, "running": running,
            "findings": findings, "result": "analysed" if analysed else "insufficient_data",
            "ball_checked": bool(ball_check),
            "conclusion": {"rating": rating, "text": text}}
