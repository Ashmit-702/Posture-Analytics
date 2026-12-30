"""Basketball dribbling: hand pumps below chest height, hand speed, rhythm and hand switches.

From body keypoints alone a dribble is only ESTIMATED: a hand pumping the air looks the same.
The optional ball model can confirm that a ball was at the hand and went down, and that it
crossed in front of the body (a crossover). Court vision is only approximated by head position;
gaze is not measured.
"""
import numpy as np
from scipy.signal import find_peaks

from analysis.gait import find_running
from analysis.metrics import L_HIP, L_WRI, R_HIP, R_WRI
from analysis.motion import ARMS, NAMES, event, gait, jumps, largest, measure, median, quiet
from analysis.signals import runs
from analysis.stance import view_of

DRIBBLE = {
    "prominence": 0.2,      # the hand moves down and up again, torso lengths
    "min_push": 0.25,
    "max_push_s": 0.6,
    "elbow_opens": 20.0,    # the elbow straightens in the push; a jogging arm stays bent
    "below_chest": 0.2,     # the hand stays this far under the shoulders
    "min_gap_s": 0.22,
    "break_s": 1.2,         # a longer pause ends the dribble
    "min_bounces": 4,       # three wrist movements happen in a layup gather or a scuffle
    "ball_reach": 0.6,      # ball centre this close to the wrist
    "ball_drop": 0.4,       # ... and later this far under it
    "head_down_deg": 30.0,
    "walk_speed": 1.5,      # hips moving this fast (torso lengths/s) with alternating hands may be arm swing ...
    "run_speed": 4.0,       # ... and above this speed, or with small movements, it is taken to be one
    "swing_depth": 0.6,
    "gait_swaps": 2.0,      # feet trading places this often per second ...
    "gait_width": 0.8,      # ... and this far (torso lengths) is running; with pushes shallower than
    "gait_depth": 0.55,     # this the hands are taken to be swinging, not dribbling
    "ball_at_hand": 0.5,    # share of pushes with the ball at the hand that supports a dribble
    "speed_smooth_s": 0.1,
    "cross_width": 0.5,     # the ball moves at least this far across in a crossover, torso lengths
    "cross_gap": 4,         # ... and is not unseen for more frames than this on the way
    "turn_gap": 2,          # a bounce is only timed when the ball was seen just before and after it
}
L_EAR, R_EAR, NOSE = 3, 4, 0


def pumps(m):
    """[{side, top, bottom, depth, height, speed}] downward hand movements, both hands, in time order."""
    out = []
    for side, (_, _, wri) in ARMS.items():
        down = (m.k[:, wri, 1] - m.hip[:, 1]) / m.s             # positive = under the hips
        chest = (m.k[:, wri, 1] - m.chest[:, 1]) / m.s          # positive = under the shoulders
        speed = np.gradient(m.smooth(down, DRIBBLE["speed_smooth_s"])) * m.fps
        sure = m.b.conf[:, wri] >= 0.5
        elbow = m.elbow(side)
        for a, b in runs(np.isfinite(down)):
            if b - a < 4:
                continue
            peaks, _ = find_peaks(down[a:b + 1], prominence=DRIBBLE["prominence"],
                                  distance=max(1, int(round(DRIBBLE["min_gap_s"] * m.fps))))
            for bottom in peaks + a:
                lo = max(a, bottom - int(round(DRIBBLE["max_push_s"] * m.fps)))
                top = lo + int(np.argmin(down[lo:bottom + 1]))
                depth = float(down[bottom] - down[top])
                if depth < DRIBBLE["min_push"] or bottom - top < 2 or not chest[top] >= DRIBBLE["below_chest"]:
                    continue
                across = abs((m.k[bottom, wri, 0] - m.hip[bottom, 0]) - (m.k[top, wri, 0] - m.hip[top, 0])) / m.s[bottom]
                if not across <= depth or not elbow[bottom] - elbow[top] >= DRIBBLE["elbow_opens"]:
                    continue
                out.append({"side": side, "top": int(top), "bottom": int(bottom), "depth": depth,
                            "height": float(-down[top]),
                            "speed": largest(speed[top:bottom + 1]) if sure[top:bottom + 1].mean() >= 0.8 else None})
    out.sort(key=lambda p: p["bottom"])
    # both hands going down together is a lift or a catch, not a dribble
    together = max(1, int(round(0.1 * m.fps)))
    paired = [any(q["side"] != p["side"] and abs(q["bottom"] - p["bottom"]) <= together for q in out) for p in out]
    return [p for p, two in zip(out, paired) if not two] if out and np.mean(paired) > 0.5 else out


def sequences(m):
    """Runs of pumps. A runner's alternating arm swing and movements made in the air are left out."""
    found, group = [], []
    air = [(j["takeoff"], j["landing"] or j["peak"]) for j in jumps(m, min_lift=0.2, min_s=0.15, min_hip_rise=0.08)]
    for p in pumps(m):
        if any(p["top"] <= b and p["bottom"] >= a for a, b in air):
            continue
        if group and (p["bottom"] - group[-1]["bottom"]) / m.fps > DRIBBLE["break_s"]:
            found.append(group)
            group = []
        group.append(p)
    found.append(group)
    found = [g for g in found if len(g) >= DRIBBLE["min_bounces"]]
    if not found:
        return found
    running, pace = find_running(m.b), np.abs(m.speed_x(0.3))

    def swing(g):
        swaps, width = gait(m, g[0]["top"], g[-1]["bottom"])
        if (swaps >= DRIBBLE["gait_swaps"] and width >= DRIBBLE["gait_width"]
                and median([p["depth"] for p in g]) < DRIBBLE["gait_depth"]):
            return True
        if np.mean([a["side"] != b["side"] for a, b in zip(g, g[1:])]) <= 0.6:
            return False
        if running and running["start_frame"] - m.start <= g[-1]["bottom"] and g[0]["top"] <= running["end_frame"] - m.start:
            return True
        speed = median(pace[g[0]["top"]:g[-1]["bottom"] + 1]) or 0.0
        return speed > DRIBBLE["run_speed"] or (speed > DRIBBLE["walk_speed"]
                                                and median([p["depth"] for p in g]) < DRIBBLE["swing_depth"])

    return [g for g in found if not swing(g)]


def head_down(m, a, b, view):
    """Share of the frames with the head clearly tipped forward; None when it cannot be seen."""
    if view not in ("side", "oblique"):
        return None
    k, conf = m.k[a:b + 1], m.b.conf[a:b + 1]
    ear = np.where((conf[:, L_EAR] >= conf[:, R_EAR])[:, None], k[:, L_EAR], k[:, R_EAR])
    nose = k[:, NOSE]
    pitch = np.degrees(np.arctan2(nose[:, 1] - ear[:, 1], np.abs(nose[:, 0] - ear[:, 0]) + 1e-9))
    pitch = pitch[np.isfinite(pitch)]
    return 100 * float((pitch > DRIBBLE["head_down_deg"]).mean()) if len(pitch) >= 5 else None


def dribble_event(m, group):
    a, b = group[0]["top"], group[-1]["bottom"]
    view = view_of(m)
    gaps = np.diff([p["bottom"] for p in group]) / m.fps
    switches = [(x, y) for x, y in zip(group, group[1:]) if x["side"] != y["side"]]
    knee = np.fmax(m.knee_bend("L"), m.knee_bend("R"))[a:b + 1]
    head = head_down(m, a, b, view)
    ms = {"bounces": measure("Hand pushes", len(group), unit="count"),
          "rate": measure("Pushes per second", 1 / gaps.mean(), unit="1/s"),
          "rhythm": measure("Rhythm variation (lower = steadier)", 100 * gaps.std() / gaps.mean(), unit="%"),
          "push_depth": measure("Hand travel per push", median([p["depth"] for p in group]), unit="torso lengths"),
          "hand_height": measure("Top of the push above the hips (negative = below)",
                                 median([p["height"] for p in group]), unit="torso lengths"),
          "hand_switches": measure("Switches between hands", len(switches), unit="count"),
          "knee_bend": measure("Knee bend while dribbling (median)", median(knee)),
          "trunk_lean": measure("Trunk lean from vertical", median(np.abs(m.lean(1.0)[a:b + 1]))),
          "head_down": measure("Time with the head tipped down (a proxy for court vision, not gaze)", head,
                               "needs a side or angled view with the face visible", "%")}
    for side, name in NAMES.items():
        mine = [p for p in group if p["side"] == side]
        ms[f"bounces_{name}"] = measure(f"Pushes with the {name} hand", len(mine), unit="count")
        ms[f"hand_speed_{name}"] = measure(f"Peak downward speed of the {name} hand",
                                           largest([p["speed"] for p in mine if p["speed"] is not None]),
                                           f"no clearly seen push with the {name} hand", "torso lengths/s")
    joints = (L_HIP, R_HIP, ARMS[group[0]["side"]][2])
    ev = event(m, "dribble", "Dribble (estimated from the hands)", (a + b) // 2, a, b, ms, joints, view=view)
    ev["status"] = "estimated"
    ev["pumps"] = [{"hand": NAMES[p["side"]], "top_frame": m.start + p["top"], "bottom_frame": m.start + p["bottom"]}
                   for p in group]
    return ev


def requests(m, ev):
    """Where to look for the ball during one dribble: {clip frame: (x, y, side)} in camera-removed pixels."""
    a, b = ev["start_frame"] - m.start, ev["end_frame"] - m.start
    size = float(quiet(np.nanmedian, m.s))
    return {m.start + i: (float(m.hip[i, 0]), float(m.hip[i, 1]), max(320.0, 5 * size))
            for i in range(a, min(m.n, b + 5)) if np.isfinite(m.hip[i]).all()}


def _track(m, balls):
    """{clip frame: (x, y)}: one ball per frame, the one that continues the path near the player."""
    size = float(quiet(np.nanmedian, m.s))
    out, last = {}, None
    for f in sorted(balls):
        i = f - m.start
        if not 0 <= i < m.n or not np.isfinite(m.hip[i]).all():
            continue
        near = [(x, y) for _, x, y in sorted(balls[f], reverse=True) if abs(x - m.hip[i, 0]) <= 2 * size]
        if not near:
            continue
        if last and f - last[0] <= DRIBBLE["cross_gap"]:
            near.sort(key=lambda p: np.hypot(p[0] - last[1], p[1] - last[2]))
        out[f] = near[0]
        last = (f, *near[0])
    return out


def bounces(track, size):
    """[(frame, x, y)] where the ball was seen going down and then up again (image y grows downwards)."""
    frames, out = sorted(track), []
    for a, f, b in zip(frames, frames[1:], frames[2:]):
        if (f - a <= DRIBBLE["turn_gap"] and b - f <= DRIBBLE["turn_gap"]
                and track[f][1] - track[a][1] > 0.05 * size and track[f][1] - track[b][1] > 0.05 * size):
            out.append((f, *track[f]))
    return out


def crossed_over(m, track, first, second):
    """True when the ball was followed from one side of the body to the other between two clip frames."""
    size = float(quiet(np.nanmedian, m.s))
    seen = [(f, (track[f][0] - m.hip[f - m.start, 0]) / size) for f in sorted(track) if first <= f <= second]
    if len(seen) < 3 or any(b[0] - a[0] > DRIBBLE["cross_gap"] for a, b in zip(seen, seen[1:])):
        return False
    x = [v for _, v in seen]
    return min(x) < 0 < max(x) and abs(x[-1] - x[0]) >= DRIBBLE["cross_width"]


def confirm(m, ev, balls):
    """Attach what the ball did. balls: {clip frame: [(score, x, y)]}, camera removed."""
    size = float(quiet(np.nanmedian, m.s))
    wrists = {"left": L_WRI, "right": R_WRI}
    confirmed, touched, handled = 0, 0, []
    for n, p in enumerate(ev["pumps"]):
        following = ev["pumps"][n + 1]["top_frame"] if n + 1 < len(ev["pumps"]) else p["bottom_frame"] + int(0.5 * m.fps)
        lowest = [(y, f) for f in range(p["top_frame"] + 1, following + 1) for _, x, y in balls.get(f, [])
                  if 0 <= f - m.start < m.n and abs(x - m.hip[f - m.start, 0]) <= 2 * size]
        wri = wrists[p["hand"]]
        at_hand = down = None
        for f in range(p["top_frame"] - 2, p["bottom_frame"] + 5):
            i = f - m.start
            if not 0 <= i < m.n or not np.isfinite(m.k[i, wri]).all():
                continue
            for _, x, y in balls.get(f, []):
                if f <= p["top_frame"] + 2 and np.hypot(x - m.k[i, wri, 0], y - m.k[i, wri, 1]) <= DRIBBLE["ball_reach"] * size:
                    at_hand = (f, x)
                if at_hand and f > at_hand[0] and y - m.k[p["top_frame"] - m.start, wri, 1] >= DRIBBLE["ball_drop"] * size:
                    down = True
        touched += bool(at_hand)
        if at_hand and down:
            if lowest:      # the ball at its lowest under this player; no time is given when it was not seen there
                p["bounce_frame"] = max(lowest)[1]
            confirmed += 1
            handled.append((p["hand"], at_hand[0]))
        else:
            handled.append(None)
    track = _track(m, balls)
    crossed = sum(1 for x, y in zip(handled, handled[1:])
                  if x and y and x[0] != y[0] and crossed_over(m, track, x[1], y[1]))
    share = confirmed / len(ev["pumps"])
    ev["ball"] = {"confirmed_pushes": confirmed, "pushes_with_ball_at_hand": touched, "pushes": len(ev["pumps"])}
    if share >= 0.5:
        ev["status"], ev["label"] = "detected", "Dribble (ball seen)"
    elif touched / len(ev["pumps"]) < DRIBBLE["ball_at_hand"]:
        ev["status"] = "uncertain"
        ev["note"] = "the ball model did not see a ball at the hand: this may be an arm movement, or a ball it missed"
    frontal = view_of(m) in ("front", "oblique")     # from the side, "across the body" is front to back
    first, last = ev["pumps"][0]["top_frame"], ev["pumps"][-1]["bottom_frame"] + int(0.5 * m.fps)
    turned = [(y - m.hip[f - m.start, 1]) / size for f, _, y in bounces(track, size) if first <= f <= last]
    enough = len(turned) >= 3
    reason = "the ball was not seen turning at the floor often enough"
    ev["measurements"]["ball_bounce_depth"] = measure(
        "Ball below the hips at the bounce (median)", median(turned) if enough else None, reason, "torso lengths")
    ev["measurements"]["ball_bounce_variation"] = measure(
        "Spread of the bounce depth (lower = steadier)",
        float(np.std(turned)) if enough else None, reason, "torso lengths")
    ev["measurements"]["crossovers"] = measure("Crossovers seen on the ball", crossed if share >= 0.5 and frontal else None,
                                               "the ball was not followed well enough" if frontal
                                               else "crossovers need a front or angled view", "count")
    return ev
