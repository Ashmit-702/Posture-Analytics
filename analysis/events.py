"""The event analyses: which modes exist, what each finds and what it cannot measure.

analyse(clip, sport, mode, ...) works on tracked keypoints only, so it can be tested without video.
The optional `ball(requests)` callable returns ball sightings {clip frame: [(score, x, y)]} with the
camera movement removed. Nothing here judges technique as good or bad: there are no validated limits.
"""
import warnings

import numpy as np

from analysis import ballflight, cues, dribble, stance
from analysis.gait import MIN_FPS, find_running
from analysis.metrics import L_ANK, L_HIP, L_KNE, L_SHO, L_WRI, R_ANK, R_HIP, R_KNE, R_SHO, R_WRI
from analysis.motion import (LEGS, NAMES, choose, event, jumps, largest, measure, median, people, quiet, throws)
from analysis.signals import runs
from analysis.throwing import throw_event

BODY = (L_SHO, R_SHO, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK)
COMMON_UNSUPPORTED = ["validated technique verdicts or scores (the technique cues are unvalidated rules of thumb)",
                      "distances and speeds in metres or m/s (needs camera calibration; a height is not enough)",
                      "3D joint angles (every angle is an angle in the picture)"]
NEEDS_BALL = "needs the optional ball model (models/ball.onnx)"


def _best(person, find):
    return [x for m in person.stretches for x in ((m, f) for f in find(m))]


# A painted figure, poster or statue is detected as a person but never changes its pose or place.
PICTURE = {"pose_change": 0.05, "travel": 0.3, "min_s": 0.5}
_JOINTS = [L_SHO, R_SHO, 7, 8, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK]


def is_picture(person):
    """True when this "person" stayed perfectly still in every stretch long enough to tell."""
    told = False
    for m in person.stretches:
        if m.n < PICTURE["min_s"] * m.fps:
            continue
        rel = (m.k[:, _JOINTS] - m.hip[:, None]) / m.s[:, None, None]
        rel = np.where((m.b.conf[:, _JOINTS] >= 0.5)[:, :, None], rel, np.nan)
        away = np.hypot(*((m.hip - np.nanmedian(m.hip, axis=0)) / np.nanmedian(m.s)).T)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # the median joint: a painting partly hidden behind lettering has a few joints that jitter
            change, travel = np.nanmedian(np.hypot(*np.nanstd(rel, axis=0).T)), np.nanpercentile(away, 95)
        if not (change < PICTURE["pose_change"] and travel < PICTURE["travel"]):
            return False
        told = True
    return told


def _pick(clip, person, score, what, fallback=True):
    found = people(clip)
    if clip.get("skip_pictures") and person == "auto":
        # only where somebody is moving: a lone player holding still must not be thrown away
        found = [p for p in found if not is_picture(p)] or found
    status, pick, reason = choose(found, person, score, what, fallback)
    return {"people": found, "status": status, "pick": pick, "reason": reason, "events": [], "summary": {}, "notes": []}


def _flight_lift(m, i):
    with np.errstate(invalid="ignore"):
        lift = m.lift[i]
    return float(lift) if np.isfinite(lift) else None


# ---------------------------------------------------------------- basketball

def _dribbling(clip, person, height, ball):
    res = _pick(clip, person, lambda p: sum(len(g) for _, g in _best(p, dribble.sequences)), "a dribble")
    if not res["pick"]:
        return res
    for m, group in _best(res["pick"], dribble.sequences):
        ev = dribble.dribble_event(m, group)
        if ball:
            dribble.confirm(m, ev, ball(dribble.requests(m, ev)))
        else:
            ev["measurements"]["crossovers"] = measure("Crossovers seen on the ball", None, NEEDS_BALL, "count")
            for key, name in (("ball_bounce_depth", "Ball below the hips at the bounce (median)"),
                              ("ball_bounce_variation", "Spread of the bounce depth (lower = steadier)")):
                ev["measurements"][key] = measure(name, None, NEEDS_BALL, "torso lengths")
        others, first, last = _others(res), ev["start_frame"], ev["end_frame"]
        gaps = [_spacing(m, others, f, f) for f in range(first, last + 1)]
        known = [g for g in gaps if g is not None]
        ev["measurements"]["spacing"] = _nearest(m, others, first, last)
        ev["measurements"]["time_close"] = measure(
            "Share of the dribble with another person close (opponent or not is unknown)",
            100 * sum(g <= CLOSE for g in known) / len(known) if known else None,
            "nobody else was followed at a similar distance from the camera", "%")
        res["events"].append(ev)
    return res


# people whose torso looks this much smaller or larger are taken to be nearer or further from the camera
SAME_DEPTH = (0.7, 1.4)
CLOSE = 1.5             # torso lengths across the picture: about within reach


def _others(res):
    return [o for p in res["people"] if p is not res["pick"] for o in p.stretches]


def _nearest(m, others, first, last):
    return measure("Distance across the picture to the nearest other person (not a court distance)",
                   _spacing(m, others, first, last), "nobody else was followed at a similar distance from the camera",
                   "torso lengths")


def _spacing(m, others, first, last):
    gaps = []
    for f in range(first, last + 1):
        i = f - m.start
        near = [abs(o.hip[f - o.start, 0] - m.hip[i, 0]) for o in others
                if 0 <= f - o.start < o.n and SAME_DEPTH[0] <= o.s[f - o.start] / m.s[i] <= SAME_DEPTH[1]]
        near = [x for x in near if np.isfinite(x)]
        if near:
            gaps.append(min(near) / m.s[i])
    return median(gaps) if gaps else None


def _defence(clip, person, height, ball):
    def stances(m):     # a low dribble looks like a stance: leave those frames out
        return stance.stance_events(m, [(g[0]["top"], g[-1]["bottom"]) for g in dribble.sequences(m)])

    def score(p):
        return sum(e["end_frame"] - e["start_frame"] for m in p.stretches for e in stances(m)[0])

    res = _pick(clip, person, score, "a defensive stance")
    pick = res["pick"]
    if not pick:
        return res
    for m in pick.stretches:
        events, summary = stances(m)
        others = [o for p in res["people"] if p is not pick for o in p.stretches]
        for ev in events:
            ev["measurements"]["spacing"] = _nearest(m, others, ev["start_frame"], ev["end_frame"])
        res["events"] += events
        if not res["summary"] or len(m.b.kp) > res["summary"]["_frames"]:
            res["summary"] = {**summary, "_frames": m.n}
    res["summary"].pop("_frames", None)
    releases = _releases(res["people"], pick)
    for number, release in releases:
        for m in pick.stretches:
            if m.start <= release < m.start + m.n:
                seconds, why, onset = stance.reaction(m, release)
                i = release - m.start
                ms = {"reaction_time": measure(f"Reaction after the release of person {number}", seconds, why, "s"),
                      **stance.posture_at(m, i)}
                res["events"].append(event(m, "reaction", "Response to an opponent's release", i, i,
                                           onset if onset is not None else i + int(0.5 * m.fps), ms, BODY,
                                           sure=seconds is not None))
                _estimated(res["events"][-1], "timed from a release estimated from the opponent's arm")
    if not releases:
        res["notes"].append("No opponent's throw was seen, so no reaction time is given.")
    res["events"].sort(key=lambda e: e["start_frame"])
    return res


# ---------------------------------------------------------------- handball

SHOT_THROW = {"min_height": -0.1}
MAX_HAND_PATH = 55.0    # degrees above level: a handball is thrown forwards, a basketball shot goes up
PASS_THROW = {"min_speed": 3.5, "min_height": -0.6, "min_travel": 0.4, "min_elbow": 100.0}
HOP = {"min_lift": 0.2, "min_s": 0.15, "min_hip_rise": 0.08}


def _flat_throws(m, limits, lowest=-90.0):
    """Throws whose hand path is not a steep upward push (nor under `lowest` degrees), made while not dribbling."""
    out = []
    busy = [(g[0]["top"], g[-1]["bottom"]) for g in dribble.sequences(m)]
    for t in throws(m, **limits):
        wri = 9 if t["side"] == "L" else 10
        rel = t["release"]
        if any(a <= rel <= b for a, b in busy):
            continue
        v = m.k[min(m.n - 1, rel + 1), wri] - m.k[max(0, rel - 1), wri]      # as the reported hand path
        if not np.isfinite(v).all() or lowest <= np.degrees(np.arctan2(-v[1], abs(v[0]))) <= MAX_HAND_PATH:
            out.append(t)
    return out


def _estimated(ev, note):
    if ev["status"] == "detected":
        ev["status"], ev["note"] = "estimated", note


def _releases(found, keeper):
    """[(person number, clip frame)] of the throws of everybody else."""
    return sorted(((p.number, m.start + t["release"]) for p in found if p is not keeper
                   for m, t in _best(p, lambda m: _flat_throws(m, SHOT_THROW))), key=lambda x: x[1])


def _jump_shot(clip, person, height, ball):
    find = lambda m: _flat_throws(m, SHOT_THROW)
    res = _pick(clip, person, lambda p: max((t["speed"] for _, t in _best(p, find)), default=0), "a throw")
    if not res["pick"]:
        return res
    for m, t in _best(res["pick"], find):
        rel = t["release"]
        jump = next((j for j in jumps(m, **HOP) if j["takeoff"] < rel <= (j["landing"] or m.n)), None)
        extra = {}
        if jump:
            a, land = jump["takeoff"], jump["landing"]
            low = {s: m.k[a, LEGS[s][2], 1] for s in LEGS}
            foot = NAMES[max(low, key=low.get)] if np.isfinite(list(low.values())).all() else None
            unseen = "the landing was not seen"
            extra = {
                "jump_height": measure("Jump height (rise of the lower foot)", None if land is None else jump["lift"],
                                       unseen, "torso lengths"),
                "flight_time": measure("Jump duration (time in the air)", None if land is None else jump["seconds"], unseen, "s"),
                "release_vs_peak": measure("Release against the top of the jump (negative = before)",
                                           None if land is None else (rel - jump["peak"]) / m.fps, unseen, "s"),
                "landing_knee_bend": measure("Knee bend on landing", None if land is None else largest(
                    np.fmax(m.knee_bend("L"), m.knee_bend("R"))[land:land + int(0.3 * m.fps)]), "the landing was not seen"),
            }
        ev = throw_event(m, t, "jump_shot" if jump else "throw",
                         "Jump shot" if jump else "Overarm throw, feet not seen leaving the ground", extra)
        if jump:
            ev["take_off_foot"] = foot
            ev["phases"] = [{"name": n, "start_frame": m.start + x, "end_frame": m.start + y,
                             "start_seconds": round((m.start + x) / m.fps, 2), "end_seconds": round((m.start + y) / m.fps, 2)}
                            for n, x, y in (("take-off", max(0, jump["takeoff"] - int(0.2 * m.fps)), jump["takeoff"]),
                                            ("flight to release", jump["takeoff"] + 1, rel - 1),
                                            ("release (estimated)", rel, rel),
                                            ("landing", jump["landing"] or m.n, min(m.n - 1, (jump["landing"] or m.n) + int(0.3 * m.fps))))
                            if y >= x and x < m.n]
        if ball:
            ballflight.speed(m, ev, ball(ballflight.requests(m, ev)))
        else:
            ev["measurements"]["ball_speed"] = measure("Ball speed across the picture", None, NEEDS_BALL, "torso lengths/s")
        if ev["status"] == "detected" and ev["measurements"]["ball_speed"]["value"] is None:
            ev["status"] = "estimated"
            ev["note"] = "recognised from the body movement only: the ball was not seen leaving the hand"
        res["events"].append(ev)
    return res


def _passing(clip, person, height, ball):
    find = lambda m: _flat_throws(m, PASS_THROW)
    res = _pick(clip, person, lambda p: len(_best(p, find)), "a throwing motion")
    pick = res["pick"]
    if not pick:
        return res
    reached = []
    for m, t in _best(pick, find):
        ev = throw_event(m, t, "pass", "Throwing motion (pass or shot)")
        if ball:
            seen = ball(ballflight.requests(m, ev))
            others = [(p.number, o) for p in res["people"] if p is not pick for o in p.stretches]
            # the catch can be far from the thrower: look around everybody else too
            for number, o in others:
                wanted = {o.start + i: (float(o.chest[i, 0]), float(o.chest[i, 1]), max(320.0, 4 * float(quiet(np.nanmedian, o.s))))
                          for i in range(max(0, ev["key_frame"] - o.start + 2),
                                         min(o.n, ev["key_frame"] - o.start + int(ballflight.FLIGHT["catch_s"] * o.fps)))
                          if np.isfinite(o.chest[i]).all()}
                for f, found in ball(wanted).items():
                    seen[f] = seen.get(f, []) + found
            ballflight.speed(m, ev, seen)
            in_hand = ballflight.held(m, ev, seen)
            ev["ball_in_hand"] = in_hand
            to, caught = ballflight.reached(m, ev, seen, others) if in_hand else (None, None)
            ev["reached_person"] = to
            ev["measurements"]["flight_to_receiver"] = measure(
                "Release to ball at the receiver's hands", None if to is None else (caught - ev["key_frame"]) / m.fps,
                "the ball was not seen reaching another person", "s")
            if to is not None:
                ev["reception_frame"] = caught
            reached.append(to)
        if not ev.get("reached_person"):        # an arm movement alone does not show that a ball left the hand
            ev["status"] = "uncertain"
            ev["note"] = "the ball was not seen travelling to another person, so this may not be a pass"
            if ball and not ev.get("ball_in_hand"):      # a gesture, a block or a dribble looks the same from the pose
                ev["label"] = "Arm movement like a throw (no ball seen in the hand)"
        res["events"].append(ev)
    res["summary"] = {
        "throws": measure("Throwing motions", len(res["events"]), unit="count"),
        "reached": measure("Ball seen reaching another person's hands",
                           sum(r is not None for r in reached) if reached else None, NEEDS_BALL, "count"),
        "accuracy": measure("Passing accuracy", None,
                            "the intended receiver and target are not known from one camera", "%")}
    return res


def _goalkeeper(clip, person, height, ball):
    found = people(clip)
    throwing = {p.number for p in found if _best(p, lambda m: _flat_throws(m, SHOT_THROW))}
    res = _pick(clip, person, lambda p: 0 if p.number in throwing else 1, "a goalkeeper (a person who does not throw)")
    pick = res["pick"]
    if pick and res["status"] == "identified":
        res["reason"] = "The only person in the clip who does not make a throwing motion."
    if not pick:
        return res
    releases = _releases(res["people"], pick)
    for m in pick.stretches:
        for number, release in releases:
            i = release - m.start
            if not 0 <= i < m.n:
                continue
            seconds, why, onset = stance.reaction(m, release)
            end = min(m.n - 1, i + int(round(0.8 * m.fps)))
            shift = (m.hip[end, 0] - m.hip[i, 0]) / m.s[i]
            ms = {"reaction_time": measure(f"Reaction after the release of person {number}", seconds, why, "s"),
                  **stance.posture_at(m, i),
                  "first_movement": measure("First movement (time in the clip)",
                                            None if onset is None else (m.start + onset) / m.fps, why, "s"),
                  "arm_spread": measure("Widest distance between the hands afterwards", stance.widest(m, i, end), unit="torso lengths"),
                  "lateral_movement": measure("Hips moved across the picture (positive = to the right)", float(shift), unit="torso lengths"),
                  "positioning": measure("Position relative to the goal", None, "the goal is not detected", "torso lengths")}
            res["events"].append(event(m, "save_attempt", "Response to a throw (release estimated)", i,
                                       i - int(round(0.3 * m.fps)), end, ms, stance.BODY_JOINTS,
                                       sure=seconds is not None,
                                       phases=[("set", i - int(round(0.3 * m.fps)), i)]
                                       + ([("reaction", i + 1, onset), ("movement", onset + 1, end)] if onset else [])))
            _estimated(res["events"][-1], "timed from a release estimated from the thrower's arm")
    if not res["events"]:
        res["notes"].append("No throw by another person was seen, so reaction time cannot be measured. "
                            "Only the posture of clear movements is reported.")
        for m in pick.stretches:
            hands = np.fmax(m.speed_of(m.k[:, L_WRI] - m.chest), m.speed_of(m.k[:, R_WRI] - m.chest))
            with np.errstate(invalid="ignore"):
                burst = m.smooth(hands, 0.1) >= 2.5
            for a, b in runs(burst):
                if (b - a + 1) / m.fps < 0.1:
                    continue
                ms = {"reaction_time": measure("Reaction time", None, "no visible release to measure from", "s"),
                      **stance.posture_at(m, a),
                      "arm_spread": measure("Widest distance between the hands", stance.widest(m, a, b), unit="torso lengths")}
                res["events"].append(event(m, "movement", "Blocking movement", a, a - int(0.3 * m.fps), b, ms,
                                           stance.BODY_JOINTS, sure=False))
    res["events"].sort(key=lambda e: e["start_frame"])
    return res


FAST_RUN = 2.5             # torso lengths/s: faster than this across the picture is a fast run


def _sprints(m):
    """[(first, last, direction)] of fast movement across the picture."""
    v = m.speed_x(0.4)
    out = []
    for d in (1, -1):
        with np.errstate(invalid="ignore"):
            fast = d * v >= FAST_RUN
        out += [(a, b, d) for a, b in runs(fast) if (b - a + 1) / m.fps >= 0.6]
    return sorted(out)


def _fast_break(clip, person, height, ball):
    def score(p):
        return sum(abs(m.hip[b, 0] - m.hip[a, 0]) / m.s[b] for m, (a, b, _) in _best(p, _sprints))

    res = _pick(clip, person, score, "a fast run")
    if not res["pick"]:
        return res
    for m, (a, b, d) in _best(res["pick"], _sprints):
        v = d * m.speed_x(0.4)
        peak = a + int(np.nanargmax(v[a:b + 1]))
        running = find_running(m.b)
        inside = running and running["start_frame"] - m.start <= b and running["end_frame"] - m.start >= a
        start = max(0, a - int(0.5 * m.fps))
        before = v[start:a]
        from_slow = bool(np.isfinite(before).sum() >= 0.2 * m.fps and np.nanmin(before) < 0.6 * FAST_RUN)
        no_start = "the run was already under way when this person came into view"
        rise = v[start:peak + 1]
        ok = np.isfinite(rise)
        accel = float(np.polyfit(np.arange(len(rise))[ok] / m.fps, rise[ok], 1)[0]) if ok.sum() >= 5 else None
        fall = v[peak:min(m.n, b + int(0.5 * m.fps) + 1)]
        ok = np.isfinite(fall)
        slowing = -float(np.polyfit(np.arange(len(fall))[ok] / m.fps, fall[ok], 1)[0]) if ok.sum() >= 5 else None
        ms = {"speed_top": measure("Fastest speed across the picture", float(v[peak]), unit="torso lengths/s"),
              "time_to_top": measure("Time from the start of the fast run to the fastest point",
                                     (peak - a) / m.fps if from_slow else None, no_start, "s"),
              "deceleration": measure("Slowing down after the fastest point",
                                      slowing if slowing is not None and slowing > 0 else None,
                                      "no slowing down was seen", "torso lengths/sÂ²"),
              "spacing": _nearest(m, _others(res), m.start + a, m.start + b),
              "speed_mean": measure("Speed (median)", median(v[a:b + 1]), unit="torso lengths/s"),
              "acceleration": measure("Acceleration up to the fastest point", accel if from_slow else None, no_start,
                                      "torso lengths/s²"),
              "distance": measure("Distance across the picture", float(abs(m.hip[b, 0] - m.hip[a, 0]) / m.s[peak]), unit="torso lengths"),
              "cadence": measure("Step rate", running["measurements"]["cadence"]["value"] if inside else None,
                                 "running steps were not recognised", "steps/min"),
              "trunk_lean": measure("Forward trunk lean", median(m.lean(float(d))[a:b + 1]))}
        res["events"].append(event(m, "fast_break", "Fast run " + ("to the right" if d > 0 else "to the left"),
                                   peak, a, b, ms, BODY,
                                   phases=[("acceleration", a, peak), ("after the fastest point", peak + 1, b)]))
    res["events"].sort(key=lambda e: e["start_frame"])
    ways = [e["label"].rsplit(" ", 1)[-1] for e in res["events"]]
    if len(ways) > 1:
        res["summary"] = {"turnarounds": measure("Changes of running direction between fast runs",
                                                 sum(a != b for a, b in zip(ways, ways[1:])), unit="count")}
    return res


# ---------------------------------------------------------------- athletics field events

def _jump_event(m, j, kind):
    a, peak, land, fps = j["takeoff"], j["peak"], j["landing"], m.fps
    step = max(2, int(round(0.15 * fps)))
    low = {s: m.k[a, LEGS[s][2], 1] for s in LEGS}
    leg = max(low, key=low.get) if np.isfinite(list(low.values())).all() else None
    free = {"L": "R", "R": "L"}.get(leg)
    vx = (m.hip[min(m.n - 1, a + step), 0] - m.hip[a, 0]) / m.s[a] * fps / step
    vy = (m.hip[a, 1] - m.hip[min(m.n - 1, a + step), 1]) / m.s[a] * fps / step
    d = float(np.sign(vx) or 1)
    before = slice(max(0, a - int(0.5 * fps)), a + 1)
    approach = median(d * m.speed_x(0.2)[before])
    takeoff_angle = float(np.degrees(np.arctan2(vy, abs(vx)))) if np.isfinite([vx, vy]).all() else None
    hidden = "the take-off leg was not clearly visible"
    drive = None
    if free:
        thigh = m.k[a, LEGS[free][1]] - m.k[a, LEGS[free][0]]
        drive = float(np.degrees(np.arctan2(d * thigh[0], thigh[1]))) if np.isfinite(thigh).all() else None
    ms = {"approach_speed": measure("Approach speed across the picture (last 0.5 s)", approach, unit="torso lengths/s"),
          "takeoff_knee_bend": measure("Take-off leg knee bend at take-off",
                                       median(m.knee_bend(leg)[max(0, a - 2):a + 1]) if leg else None, hidden),
          "free_knee_drive": measure("Free-leg thigh angle at take-off (forward positive)", drive, hidden),
          "trunk_lean_takeoff": measure("Trunk lean at take-off (positive = forwards)", median(m.lean(d)[max(0, a - 1):a + 2])),
          "takeoff_angle": measure("Direction of the hips just after take-off", takeoff_angle),
          "hip_rise": measure("Rise of the hips from take-off to the highest point", j["hip_rise"], unit="torso lengths"),
          "flight_time": measure("Time in the air", j["seconds"], unit="s")}
    if kind == "long_jump":
        ms["flight_distance"] = measure("Hip travel in the air (not the official distance)",
                                        None if land is None else float(abs(m.hip[land, 0] - m.hip[a, 0]) / m.s[a]),
                                        "the landing was not seen", "torso lengths")
        ms["landing_knee_bend"] = measure("Knee bend on landing", None if land is None else largest(
            np.fmax(m.knee_bend("L"), m.knee_bend("R"))[land:land + int(0.3 * fps)]), "the landing was not seen")
    else:
        sho, hip, knee = (m.k[peak, list(x)].mean(axis=0) for x in ((L_SHO, R_SHO), (L_HIP, R_HIP), (L_KNE, R_KNE)))
        u, w = sho - hip, knee - hip
        arch = float(np.degrees(np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9), -1, 1))))
        ms["shape_at_peak"] = measure("Shoulder-hip-knee angle at the highest point (180 = flat or arched)", arch)
        ms["bar_clearance"] = measure("Clearance of the bar", None, "the bar is not detected", "torso lengths")
    followed = land is not None and m.steady(BODY, a - step, land + step)
    end = land if land is not None else min(m.n - 1, a + int(j["seconds"] * fps) + 1)
    first = max(0, a - int(round(0.6 * fps)))
    phases = [("approach", first, a - 1), ("take-off", a, a), ("flight", a + 1, end - 1)]
    if land is not None:
        phases.append(("landing", land, min(m.n - 1, land + int(0.3 * fps))))
    name = "Long jump" if kind == "long_jump" else "High jump"
    if not followed:        # parts of the flight were not seen: these would be wrong
        for key in ("hip_rise", "flight_time", "shape_at_peak", "flight_distance", "landing_knee_bend"):
            if key in ms:
                ms[key] = measure(ms[key]["name"], None, "the athlete was not followed through the flight", ms[key]["unit"])
    complete = followed and j["real_time"]
    ev = event(m, kind, name, peak, first, min(m.n - 1, end + int(0.3 * fps)), ms, BODY, sure=complete,
               phases=phases, take_off_foot=NAMES.get(leg))
    if land is None:
        ev["note"] = "the athlete was lost before the landing, so the flight could not be checked"
    elif not j["real_time"]:
        ev["note"] = "the flight does not look like a real-time jump (slow motion, or not a jump)"
    elif not complete:
        ev["note"] = "the athlete was not tracked clearly"
    return ev


APPROACH = {"long_jump": 1.2, "high_jump": 0.7}     # torso lengths per second across the picture before take-off
MIN_LONG_TRAVEL = 0.8                               # hips carried this far in the air, torso lengths


TAKEOFF_WINDOW_S = 0.25
TAKEOFF_CLIMB = 3.8         # mean upward hip speed over that window, torso lengths/s; running strides stay below
MAX_FLIGHT_S = 1.3


def _takeoff(m, j):
    """The jump re-timed to its take-off (the fastest upward hip movement), or None when there is no burst.

    The feet can seem to leave the ground during the run-up (perspective, camera tilt), so the first
    airborne frame is not trusted. A take-off is followed by a fast climb of the hips.
    """
    up = -m.smooth(m.rate(m.hip[:, 1]) / m.s, 0.15)
    lo, peak = max(0, j["takeoff"] - 3), j["peak"]
    if not np.isfinite(up[lo:peak + 1]).any():
        return None
    with np.errstate(invalid="ignore"):     # the onset of the burst: smoothing puts its very top a few frames late
        a = lo + int(np.flatnonzero(up[lo:peak + 1] >= 0.65 * np.nanmax(up[lo:peak + 1]))[0])
    span = int(round(TAKEOFF_WINDOW_S * m.fps))
    climbs = [(m.hip[x, 1] - m.hip[y, 1]) / m.s[x] / (y - x) * m.fps      # the best window starting about there
              for x in range(max(0, a - 4), a + 1) for y in [min(m.n - 1, x + span)] if y - x >= 3]
    climb = largest(climbs) if climbs else None
    climb = np.nan if climb is None else climb
    seconds = j["seconds"] - (a - j["takeoff"]) / m.fps
    if not 0 < seconds <= MAX_FLIGHT_S or not climb >= TAKEOFF_CLIMB:
        return None
    return {**j, "takeoff": a, "hip_rise": float((m.hip[a, 1] - m.hip[peak, 1]) / m.s[peak]), "seconds": seconds}

def _jumping(kind):
    cfg = {"min_s": 0.25, "min_lift": 0.3, "max_s": 2.5}      # the run-up can inflate it: checked again after

    def run(clip, person, height, ball):
        travel = lambda m, j: abs(m.hip[j["landing"] or j["peak"], 0] - m.hip[j["takeoff"], 0]) / m.s[j["takeoff"]]
        size = (lambda m, j: j["hip_rise"]) if kind == "high_jump" else (lambda m, j: travel(m, j) * j["lift"])

        def find(m):
            out = []
            for j in jumps(m, **cfg):       # a jump on the spot is not an athletics jump
                j = _takeoff(m, j)
                if j is None:
                    continue
                a = j["takeoff"]
                speed = median(np.abs(m.speed_x(0.2)[max(0, a - int(0.5 * m.fps)):a + 1]))
                if (speed is None or speed < APPROACH[kind]
                        or (kind == "long_jump" and not travel(m, j) >= MIN_LONG_TRAVEL)):
                    continue
                out.append(j)
            return out

        res = _pick(clip, person, lambda p: max((float(size(m, j)) for m, j in _best(p, find)), default=0), "a jump")
        if res["pick"]:
            res["events"] = [_jump_event(m, j, kind) for m, j in _best(res["pick"], find)]
        if not res["events"]:       # say why, so that a missed jump is not read as "there was no jump"
            res["notes"].append("A jump is recognised by how fast the hips rise at take-off, so slow-motion footage "
                                "and a take-off hidden from the camera are missed.")
        return res
    return run


DISCUS_THROW = {"min_speed": 4.0, "min_height": -0.6, "min_elbow": 130.0, "other_arm": 10.0, "min_travel": 0.5, "max_height": 0.6}
JAVELIN_RUN_UP = 0.7        # torso lengths per second across the picture
JAVELIN_HEIGHT = 0.2        # the hand is clearly above the shoulder at release
DISCUS_STRAIGHT = 120.0     # the discus arm stays long through the swing; a shot or push bends first
LOWEST_RELEASE = -10.0      # degrees: a javelin or discus leaves the hand upwards


def _javelin_like(m, t):
    rel = t["release"]
    wri, sho = (9, 5) if t["side"] == "L" else (10, 6)
    run_up = median(np.abs(m.speed_x(0.3)[max(0, rel - int(1.0 * m.fps)):max(1, rel - int(0.1 * m.fps))]))
    height = (m.k[rel, sho, 1] - m.k[rel, wri, 1]) / m.s[rel]
    return run_up is not None and run_up >= JAVELIN_RUN_UP and bool(height >= JAVELIN_HEIGHT)


def _discus_like(m, t):
    """A long arm through the swing and a turning body: the shoulders swap sides and back again."""
    rel = t["release"]
    elbow = median(m.elbow(t["side"])[t["cock"]:rel + 1])
    across = (m.k[max(0, rel - int(1.5 * m.fps)):rel + 3, L_SHO, 0] - m.k[max(0, rel - int(1.5 * m.fps)):rel + 3, R_SHO, 0])
    across = across[np.isfinite(across)] / m.s[rel]
    facing = np.sign(across[np.abs(across) > 0.15])
    turned = bool((np.diff(facing) != 0).sum() >= 2)     # a throwing turn shows front, back and front again
    return elbow is not None and elbow >= DISCUS_STRAIGHT and turned


def _throwing(kind):
    limits = SHOT_THROW if kind == "javelin" else DISCUS_THROW

    def run(clip, person, height, ball):
        like = _javelin_like if kind == "javelin" else _discus_like
        find = lambda m: [t for t in _flat_throws(m, limits, LOWEST_RELEASE) if like(m, t)]
        res = _pick(clip, person, lambda p: max((t["speed"] for _, t in _best(p, find)), default=0), "a throw")
        if not res["pick"]:
            return res
        found = _best(res["pick"], find)
        if found:       # one attempt per athlete: the fastest movement; the rest are warm-up swings
            m, t = max(found, key=lambda x: x[1]["speed"])
            rel = t["release"]
            before = slice(max(0, rel - int(1.0 * m.fps)), max(1, rel - int(0.2 * m.fps)))
            ankles = np.abs(m.k[rel, L_ANK, 0] - m.k[rel, R_ANK, 0]) / m.s[rel]
            extra = {"feet_apart": measure("Ankle distance across the picture at the release", float(ankles), unit="torso lengths"),
                     "implement_speed": measure("Release speed of the implement", None, "the implement is not detected", "torso lengths/s"),
                     "implement_angle": measure("Release angle of the implement", None, "the implement is not detected", "deg")}
            if kind == "javelin":
                extra["approach_speed"] = measure("Run-up speed across the picture", median(t["direction"] * m.speed_x(0.3)[before]),
                                                  unit="torso lengths/s")
            else:
                extra["rotation"] = measure("Number of turns", None, "turns cannot be counted reliably from one camera", "count")
            ev = throw_event(m, t, kind, "Javelin throw" if kind == "javelin" else "Discus throw", extra)
            if ev["status"] == "detected":
                ev["status"] = "estimated"
            ev["note"] = "recognised from the body movement only: the implement is not detected"
            res["events"] = [ev]
        return res
    return run


# ---------------------------------------------------------------- registry

def _mode(run, label, supported, unsupported, advice):
    return {"run": run, "label": label, "supported": supported, "unsupported": unsupported + COMMON_UNSUPPORTED,
            "advice": advice}


MODES = {
    ("basketball", "dribbling"): _mode(
        _dribbling, "Dribbling and ball control",
        ["hand pushes, rate, rhythm and hand speed (estimated from the hands)", "hand switches, knee bend, trunk lean",
         "head position as a proxy for court vision (side view)", "ball confirmation and crossovers with the ball model"],
        ["confirmed ball contact without the ball model", "gaze, court vision and tactical decisions"],
        "Film the whole body, from the front for crossovers or from the side for head position."),
    ("basketball", "defence"): _mode(
        _defence, "Defensive stance and footwork",
        ["stance episodes: knee bend, width, hands, trunk lean", "sideways movements and changes of direction (front view)",
         "reaction time after an opponent's one-handed release, when one is seen"],
        ["court position, help defence and tactical analysis (no court calibration or team identification)"],
        "Film the defender from the front with the whole body in view."),
    ("basketball", "fast_break"): _mode(
        _fast_break, "Fast break movement",
        ["fast runs across the picture: speed, acceleration, distance, step rate, lean"],
        ["pick-and-roll pacing and other team plays (players' teams and roles are not identified)",
         "movement towards or away from the camera", "telling a fast break from any other fast run"],
        "Film from the side of the court with the camera as still as possible."),
    ("handball", "auto"): _mode(
        _jump_shot, "Jump shot and shooting mechanics",
        ["overarm throws with an estimated release; jump height, flight and landing", "elbow and arm angles and arm-swing speed",
         "ball speed with the ball model"],
        ["confirmed ball release", "shot direction, target or goal"],
        "Film the shooter from the side, 60 fps or more."),
    ("handball", "goalkeeper"): _mode(
        _goalkeeper, "Goalkeeper",
        ["reaction time after a visible thrower's estimated release", "posture at the release, hand spread and sideways movement"],
        ["position relative to the goal (the goal is not detected)", "whether the ball was saved"],
        "Film the goalkeeper from the front with the thrower also visible, 60 fps or more."),
    ("handball", "fast_break"): _mode(
        _fast_break, "Fast break",
        ["fast runs across the picture: speed, acceleration, distance, step rate, lean"],
        ["tactical positioning (no court calibration or team identification)", "movement towards or away from the camera"],
        "Film from the side of the court with the camera as still as possible."),
    ("handball", "defence"): _mode(
        _defence, "Defence",
        ["stance episodes: knee bend, width, hands, trunk lean", "sideways movements and changes of direction (front view)",
         "reaction time after an opponent's one-handed release, when one is seen"],
        ["blocks, contacts and tactical positioning"], "Film the defender from the front."),
    ("handball", "passing"): _mode(
        _passing, "Passing",
        ["one-handed throwing motions and their arm mechanics", "with the ball model: ball speed and whether it reached a person"],
        ["two-handed and wrist passes", "accuracy against an intended target", "teams: a reached person may be an opponent"],
        "Film from the side with passer and receiver in view."),
    ("athletics", "long_jump"): _mode(
        _jumping("long_jump"), "Long jump",
        ["approach, take-off, flight and landing", "take-off angles, approach speed, hip travel and flight time"],
        ["official jump distance", "take-off board and fouls"], "Film from the side, still camera, 60 fps or more."),
    ("athletics", "high_jump"): _mode(
        _jumping("high_jump"), "High jump",
        ["approach, take-off and flight", "take-off angles, hip rise, body shape at the highest point"],
        ["bar height and clearance"], "Film from the side of the take-off, still camera."),
    ("athletics", "javelin"): _mode(
        _throwing("javelin"), "Javelin",
        ["estimated release, elbow and arm angles, trunk lean, lead-leg bend, run-up speed"],
        ["the javelin: release speed, angle, attitude and distance", "standing throws (a run-up is required)"],
        "Film from the side of the runway."),
    ("athletics", "discus"): _mode(
        _throwing("discus"), "Discus",
        ["estimated release, arm and trunk angles, lead-leg bend, stance width"],
        ["the discus: release speed, angle and distance", "counting turns", "standing throws (a turn is required)"],
        "Film the whole circle."),
}


def analyse(clip, sport, mode, person="auto", height=None, ball=None):
    """Everything about a tracked clip for one event mode."""
    spec = MODES[(sport, mode)]
    if sport == "basketball":
        clip = {**clip, "skip_pictures": True}
    res = spec["run"](clip, person, height, ball)
    for i, e in enumerate(res["events"]):
        e["number"] = i + 1
    findings = []
    if clip["fps"] < MIN_FPS:
        findings.append({"level": "blocking", "topic": "frame rate",
                         "text": f"{clip['fps']:.0f} frames per second is too low.", "advice": "Record at 30 fps or more, ideally 60."})
    if clip["cuts"]:
        findings.append({"level": "note", "topic": "editing", "text": f"The clip has {len(clip['cuts'])} scene cut(s).",
                         "advice": "Upload one unedited recording."})
    if res["pick"] and 0 < res["pick"].torso_px < 60:
        findings.append({"level": "limit", "topic": "distance", "text": "The athlete is small in the picture.",
                         "advice": "Move closer or zoom in."})
    if height:
        res["notes"].append("Athlete height is recorded but not used: metres and m/s need camera calibration.")
    findings += [{"level": "note", "topic": spec["label"].lower(), "text": t, "advice": ""} for t in res["notes"]]
    cued = 0
    for e in res["events"]:
        found = cues.cues(e["kind"], e["measurements"])
        e["cues"] = [{"seen": seen, "advice": advice} for seen, advice in found]
        where = f"{e['number']}. {e['label']}" + (" (the event itself is uncertain)" if e["status"] == "uncertain" else "")
        findings += [cues.finding(where, seen, advice) for seen, advice in found]
        cued += len(found)
    if res["events"]:
        sure = sum(e["status"] == "detected" for e in res["events"])
        count, guessed = len(res["events"]), sum(e["status"] == "estimated" for e in res["events"])
        if sure:
            rating = "Measured only"
            text = f"Found {count} moment(s), {sure} clearly seen. Measured, not judged."
        elif guessed:
            rating = "Estimated only"
            text = (f"{count} moment(s) estimated from body movement alone, without seeing the ball or implement. "
                    "Check them in the video.")
        else:
            rating = "Uncertain"
            text = f"Nothing could be confirmed. {count} possible moment(s) are listed as uncertain: check them in the video."
    else:
        rating = "Not enough data"
        why = res["reason"] if not res["pick"] else f"Nothing for '{spec['label']}' was recognised. {spec['advice']}"
        text = "Not assessed. " + why
    if cued:
        text += f" {cued} posture cue(s) are listed: unvalidated rules of thumb to check in the video."
    res.update(findings=findings, result="analysed" if res["events"] else "insufficient_data",
               conclusion={"rating": rating, "text": text}, label=spec["label"],
               supported=spec["supported"], unsupported=spec["unsupported"])
    return res
