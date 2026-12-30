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


# A shot's flight just after the release, for the launch angle and the arc.
LAUNCH = {"window_s": 1.0, "fit_s": 0.45, "min_sightings": 5, "start_reach": 2.0, "max_error": 0.15}


def flight(balls, release, hand, torso, fps):
    """[(frame, x, y)] of the ball leaving `hand` (x, y) after the release frame, or []."""
    after = {f: balls[f] for f in balls if release < f <= release + LAUNCH["window_s"] * fps and balls[f]}
    near = [p for p in (paths(after, torso) if after else [])
            if np.hypot(p[0][1] - hand[0], p[0][2] - hand[1]) <= LAUNCH["start_reach"] * torso]
    return max(near, key=len, default=[])


def launch(path, torso, fps):
    """(angle above level in degrees, rise above the first sighting in torso lengths or None).

    (None, None) when the sightings do not form a clear free flight. The rise is given only when
    the ball was seen to reach the top of its arc.
    """
    if len(path) < LAUNCH["min_sightings"] or not torso > 0:
        return None, None
    f, x, y = (np.array(v, float) for v in zip(*path))
    t = (f - f[0]) / fps
    first = t <= LAUNCH["fit_s"]
    if first.sum() < LAUNCH["min_sightings"]:
        return None, None
    a, b, c = np.polyfit(t[first], y[first], 2)          # image y grows downwards: a > 0 is gravity
    vx, x0 = np.polyfit(t[first], x[first], 1)
    error = np.sqrt(np.mean((np.polyval([a, b, c], t[first]) - y[first]) ** 2
                            + (np.polyval([vx, x0], t[first]) - x[first]) ** 2)) / torso
    if not a > 0 or error > LAUNCH["max_error"] or not -b > 0:
        return None, None
    angle = float(np.degrees(np.arctan2(-b, abs(vx))))
    top = -b / (2 * a)
    rise = float((c - np.polyval([a, b, c], top)) / torso) if top <= t[-1] else None
    return angle, rise
