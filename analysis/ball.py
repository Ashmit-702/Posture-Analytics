"""What the ball did around a hand. No video or model access.

The detector misses small or blurred balls, and a ball can be hidden behind a body, so a missing
ball is no evidence. Lengths are in torso lengths.
"""
import numpy as np

# joining sightings into paths
PATHS = {
    "link": 2.0,            # furthest a ball travels in one frame when joining sightings
    "max_gap": 3,           # frames the ball may be unseen inside one path
}


def paths(balls, torso):
    """Join sightings {frame: [(score, x, y)]} into ball paths [[(frame, x, y)]]."""
    open_, done = [], []
    for f in sorted(balls):
        done += [p for p in open_ if f - p[-1][0] > PATHS["max_gap"]]
        open_ = [p for p in open_ if f - p[-1][0] <= PATHS["max_gap"]]
        free = list(range(len(open_)))
        for _, x, y in sorted(balls[f], reverse=True):
            gaps = [(np.hypot(x - open_[n][-1][1], y - open_[n][-1][2]) / torso / (f - open_[n][-1][0]), n) for n in free]
            gap, n = min(gaps, default=(np.inf, None))
            if gap <= PATHS["link"]:
                free.remove(n)
                open_[n].append((f, x, y))
            else:
                open_.append([(f, x, y)])
    return done + open_


# A basketball release: the last frame the ball is at the hand before it moves away.
RELEASE = {
    "hold": 0.35,           # ball centre this close to a hand or finger keypoint, torso lengths
    "before_s": 0.4,        # the ball must have been held this long before the arm estimate, or ...
    "after_s": 1.0,         # ... a late finish may release this long after it
    "watch_s": 0.35,        # it must then stay away this long
    "min_away": 3,          # sightings away from the hand
    "gone": 0.9,            # and get at least this far
    "held_gap": 3,          # frames the ball may be unseen while it stays in the hand
}


def release(balls, hands, torso, estimate, fps):
    """The release frame seen from the ball, or None when the ball cannot show it.

    balls: {frame: [(score, x, y)]}, hands: {frame: [(x, y)]} of the shooter's wrists and fingers.
    """
    if not torso > 0:
        return None

    def reach(point, f):
        near = hands.get(f) or hands.get(f - 1) or hands.get(f - 2)
        if not near:
            return np.inf
        return float(min(np.hypot(point[0] - x, point[1] - y) for x, y in near)) / torso

    held = sorted(f for f, found in balls.items()
                  if f in hands and any(reach((x, y), f) <= RELEASE["hold"] for _, x, y in found))
    if not any(estimate - RELEASE["before_s"] * fps <= f <= estimate + 0.1 * fps for f in held):
        return None
    watch = int(round(RELEASE["watch_s"] * fps))
    previous = None
    for f in held:
        if not estimate - 0.15 * fps <= f <= estimate + RELEASE["after_s"] * fps:
            continue
        # once the ball has been seen away from the hands, a later touch is not this release
        if previous is not None and sum(bool(balls.get(g)) and g not in held for g in range(previous + 1, f)) >= 2:
            break
        previous = f
        later = [g for g in range(f + 1, f + watch + 1) if balls.get(g)]
        if len(later) < RELEASE["min_away"] or any(g in held for g in later):
            continue
        away = [min(reach((x, y), g) for _, x, y in balls[g]) for g in later]
        if max(away) >= RELEASE["gone"]:
            return f
    return None



def held_until(balls, hands, torso, estimate, fps):
    """The last frame after `estimate` in which the ball was still at the hand without a break, or None.

    The release cannot be earlier than this. It may well be later: the detector loses fast balls.
    """
    if not torso > 0:
        return None
    last, after = None, 0
    for f in sorted(f for f in balls if estimate - RELEASE["before_s"] * fps <= f <= estimate + RELEASE["after_s"] * fps):
        near = hands.get(f)
        if not balls[f] or not near:
            continue
        reach = min(np.hypot(x - a, y - b) for _, x, y in balls[f] for a, b in near) / torso
        if reach <= RELEASE["hold"]:
            if last is None and f > estimate + 0.1 * fps:
                break                       # it only arrived after the arm motion: a catch or a rebound
            if last is not None and f - last > RELEASE["held_gap"] + 1:
                break
            last, after = f, after + (f > estimate)
        elif last is not None and reach >= RELEASE["gone"]:
            break
    return last if after >= 2 else None


# A shot's flight, for the release angle and the arc: a gravity parabola through the sightings.
FLIGHT = {
    "before_s": 0.2,            # search from this long before the release estimate ...
    "after_s": 1.2,             # ... to this long after it
    "fit_error": 0.2,           # a sighting this close to the parabola belongs to it, torso lengths
    "min_sightings": 6,
    "min_span_s": 0.2,
    "max_gap_s": 0.6,           # a longer blind spell splits the path
    "min_travel": 1.5,          # a ball lying still is not in flight
    "gravity": (8.0, 45.0),     # torso lengths/s^2; a free ball in real time is about 20
    "start_reach": 0.8,         # the parabola must come this close to a hand around the release
    "tries": 1500,
    "per_frame": 6,
}


def flight(balls, estimate, hands, torso, fps):
    """The free flight that starts at the shooter's hand, or None.

    balls: {frame: [(score, x, y)]}. Returns {"release": frame where the path leaves the hand,
    "angle": degrees above level at that moment, "rise": height of the top above it in torso
    lengths (None when the top was not seen), "touching": the path was at the hand then, "path": [(frame, x, y)]}.
    """
    if not torso > 0:
        return None
    lo, hi = estimate - FLIGHT["before_s"] * fps, estimate + FLIGHT["after_s"] * fps
    pts = np.array([(f, x, y) for f in sorted(balls) if lo <= f <= hi
                    for _, x, y in sorted(balls[f], reverse=True)[:FLIGHT["per_frame"]]], float)
    need = FLIGHT["min_sightings"]
    if len(pts) < need:
        return None
    t = (pts[:, 0] - estimate) / fps
    rng = np.random.default_rng(0)
    best, best_score = None, (0, 0.0)
    for _ in range(FLIGHT["tries"]):
        pick = rng.choice(len(pts), 3, replace=False)
        if len(set(pts[pick, 0])) < 3:
            continue
        ya = np.polyfit(t[pick], pts[pick, 2], 2)
        if not FLIGHT["gravity"][0] <= 2 * ya[0] / torso <= FLIGHT["gravity"][1]:
            continue
        xa = np.polyfit(t[pick], pts[pick, 1], 1)
        err = np.hypot(np.polyval(xa, t) - pts[:, 1], np.polyval(ya, t) - pts[:, 2]) / torso
        nearest = {}                                    # at most one sighting per frame
        for i in np.flatnonzero(err <= FLIGHT["fit_error"]):
            f = pts[i, 0]
            if f not in nearest or err[i] < err[nearest[f]]:
                nearest[f] = i
        frames, runs_ = sorted(nearest), []
        for f in frames:                                # longest run without a long blind spell
            if runs_ and f - runs_[-1][-1] <= FLIGHT["max_gap_s"] * fps + 1:
                runs_[-1].append(f)
            else:
                runs_.append([f])
        run = max(runs_, key=len, default=[])
        if len(run) < need or (run[-1] - run[0]) / fps < FLIGHT["min_span_s"]:
            continue
        inliers = [nearest[f] for f in run]
        score = (len(inliers), -float(err[inliers].mean()))
        if score > best_score:
            best, best_score = inliers, score
    if best is None:
        return None
    ya, xa = np.polyfit(t[best], pts[best, 2], 2), np.polyfit(t[best], pts[best, 1], 1)
    if not FLIGHT["gravity"][0] <= 2 * ya[0] / torso <= FLIGHT["gravity"][1]:
        return None
    if np.hypot(np.ptp(pts[best, 1]), np.ptp(pts[best, 2])) < FLIGHT["min_travel"] * torso:
        return None
    # where the path leaves the hand: the latest moment before the first sighting away that still touches it
    start = []
    for f, found in hands.items():
        at = (f - estimate) / fps
        if lo <= f <= pts[best[-1], 0] and found:
            d = min(np.hypot(np.polyval(xa, at) - a, np.polyval(ya, at) - b) for a, b in found) / torso
            if d <= FLIGHT["start_reach"]:
                start.append((d, f))
    if not start:
        return None
    touching = [f for d, f in start if d <= RELEASE["hold"]]
    release = max(touching) if touching else min(start)[1]     # the last touch, as for a release
    at = (release - estimate) / fps
    vy = 2 * ya[0] * at + ya[1]
    if not vy < 0:                                      # not going up when it leaves the hand
        return None
    top = -ya[1] / (2 * ya[0])
    rise = (np.polyval(ya, at) - np.polyval(ya, top)) / torso if top <= t[best[-1]] else None
    return {"release": int(release), "touching": bool(touching), "angle": float(np.degrees(np.arctan2(-vy, abs(xa[0])))),
            "rise": None if rise is None else float(rise),
            "path": [(int(f), float(x), float(y)) for f, x, y in pts[best]]}
