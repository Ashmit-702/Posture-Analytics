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


