"""What the ball did around an estimated football strike. No video or model access.

This is evidence for or against a kick, never proof of contact: the detector misses small or
blurred balls, and a ball can be hidden behind a leg. Lengths are in torso lengths.
"""
import numpy as np

BALL = {
    "before_s": 0.3,        # how far before the strike the ball is looked for
    "after_s": 0.2,         # how long it is watched afterwards
    "settle_frames": 3,     # skipped after the strike: the strike frame is only an estimate
    "near_foot": 0.7,       # ball centre this close to the kicking foot's path
    "same_spot": 0.4,       # still where it would have been without a touch
    "stayed_share": 0.5,    # seen at the same spot in this share of the frames afterwards
    "min_sightings": 3,     # one weak detection that then vanishes is not a ball that was kicked
}
TEXT = {
    "left_foot": "A ball was at the kicking foot and then left that spot. This supports a kick; contact is not confirmed.",
    "stayed": "A ball near the kicking foot did not change its movement: no sign of contact (a practice swing or a miss).",
    "not_at_foot": "A ball was seen, but not at the kicking foot.",
    "not_seen": "No ball was found around the kicking foot, so nothing shows that a ball was kicked.",
    "unclear": "Something like a ball was at the kicking foot, but too briefly or unclearly to say what it did.",
}


def window(strike, fps):
    """(first, last) frame the ball is looked for around one strike."""
    return (strike - int(round(BALL["before_s"] * fps)),
            strike + BALL["settle_frames"] + int(round(BALL["after_s"] * fps)))


def judge(balls, feet, strike, torso, fps):
    """balls: {frame: [(score, x, y)]}, feet: {frame: [(x, y)]} of the kicking foot.

    Both in camera-compensated pixels. Returns {"status", "text", "ball_moves_frame"}.
    """
    def result(status, moves=None):
        return {"status": status, "text": TEXT[status], "ball_moves_frame": moves}

    first, last = window(strike, fps)
    seen = {f: balls[f] for f in range(first, last + 1) if balls.get(f)}
    if not seen or not torso > 0:
        return result("not_seen")
    path = [np.array(p, float) for f in range(strike - 2, strike + 6) for p in feet.get(f, [])]
    if not path:
        return result("unclear")
    dist = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1])) / torso
    near = [(score, f, (x, y)) for f, found in seen.items() if f <= strike + BALL["settle_frames"]
            for score, x, y in found if min(dist((x, y), p) for p in path) <= BALL["near_foot"]]
    if not near:
        return result("not_at_foot")
    # where the ball lay: the earliest confident sighting on the foot's path
    best = max(s for s, _, _ in near)
    _, f0, spot = min((c for c in near if c[0] >= 0.5 * best), key=lambda c: c[1])
    # A ball that was already rolling has to leave that path, not just move. Follow this ball
    # through the frames before the strike, both ways from the sighting, to see how it travelled.
    def follow(frames):
        found, here = [], spot
        for f in frames:
            close = [(x, y) for _, x, y in balls.get(f, []) if dist((x, y), here) <= BALL["same_spot"]]
            if close:
                here = min(close, key=lambda p: dist(p, here))
                found.append((f, here))
        return found

    approach = sorted([(f0, spot), *follow(range(f0 - 1, first - 1, -1)), *follow(range(f0 + 1, strike - 1))])
    (fa, a), (fb, b) = approach[0], approach[-1]
    roll = np.subtract(b, a) / (fb - fa) if fb - fa >= 3 else np.zeros(2)
    expected = lambda f: np.add(b, roll * (f - fb))
    sightings = sum(any(dist((x, y), expected(f)) <= BALL["same_spot"] for _, x, y in balls.get(f, []))
                    for f in range(first, strike + BALL["settle_frames"] + 1))
    if sightings < BALL["min_sightings"]:
        return result("unclear")
    after = range(strike + BALL["settle_frames"] + 1, last + 1)
    watched = [f for f in after if f in balls]      # frames the video actually had
    if len(watched) < 3:
        return result("unclear")
    still = sum(any(dist((x, y), expected(f)) <= BALL["same_spot"] for _, x, y in balls[f]) for f in watched)
    if still >= BALL["stayed_share"] * len(watched):
        return result("stayed")
    if still:
        return result("unclear")
    moves = next((f for f in range(f0 + 1, last + 1) if balls.get(f)
                  and all(dist((x, y), expected(f)) > BALL["same_spot"] for _, x, y in balls[f])), None)
    return result("left_foot", moves)


# A strike seen from the ball alone: it was near a player's legs and suddenly flew off.
TAKEOFF = {
    "window_s": 0.25,       # the ball's movement is compared this long before and after
    "near": 0.5,            # ball this close to the lower part of the player, torso lengths
    "min_speed": 8.0,       # torso lengths per second afterwards; a dribble touch is slower
    "min_change": 8.0,      # change of velocity at that moment
    "min_after": 4,         # sightings from that moment on
    "gone": 1.0,            # the ball ends up at least this far from the player
    "link": 2.0,            # furthest a ball travels in one frame when joining sightings
    "max_gap": 3,           # frames the ball may be unseen inside one path
}


def paths(balls, torso):
    """Join sightings {frame: [(score, x, y)]} into ball paths [[(frame, x, y)]]."""
    open_, done = [], []
    for f in sorted(balls):
        done += [p for p in open_ if f - p[-1][0] > TAKEOFF["max_gap"]]
        open_ = [p for p in open_ if f - p[-1][0] <= TAKEOFF["max_gap"]]
        free = list(range(len(open_)))
        for _, x, y in sorted(balls[f], reverse=True):
            gaps = [(np.hypot(x - open_[n][-1][1], y - open_[n][-1][2]) / torso / (f - open_[n][-1][0]), n) for n in free]
            gap, n = min(gaps, default=(np.inf, None))
            if gap <= TAKEOFF["link"]:
                free.remove(n)
                open_[n].append((f, x, y))
            else:
                open_.append([(f, x, y)])
    return done + open_


def takeoffs(balls, lower, torso, fps):
    """[(frame, speed)] at which a ball left a player's legs. lower: {frame: (x0, y0, x1, y1)} of the
    player's legs and feet, in the same camera-compensated pixels as the balls."""
    if not torso > 0:
        return []
    span = max(3, int(round(TAKEOFF["window_s"] * fps)))

    def apart(f, x, y):
        box = lower.get(f) or lower[min(lower, key=lambda g: abs(g - f))]
        return float(np.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))) / torso

    def relative(p):
        """The ball as seen from the player, which cancels errors of the camera estimate."""
        box = lower.get(p[0]) or lower[min(lower, key=lambda g: abs(g - p[0]))]
        return p[0], p[1] - (box[0] + box[2]) / 2, p[2] - box[3]

    found = []
    for path in paths(balls, torso) if lower else []:
        for k, (f, x, y) in enumerate(path):
            before = [p for p in path[:k] if f - p[0] <= span]
            after = [p for p in path[k:] if p[0] - f <= span]
            if not before or f - before[0][0] < 2 or len(after) < TAKEOFF["min_after"] or apart(f, x, y) > TAKEOFF["near"]:
                continue
            velocity = lambda a, b: np.array([b[1] - a[1], b[2] - a[2]]) / torso * fps / (b[0] - a[0])
            coming, going = velocity(before[0], path[k]), velocity(path[k], after[-1])
            first = velocity(path[k], after[1])
            speed, change = float(np.linalg.norm(going)), float(np.linalg.norm(going - coming))
            seen = velocity(relative(path[k]), relative(after[-1]))
            turned = seen - velocity(relative(before[0]), relative(path[k]))
            if min(np.linalg.norm(seen), np.linalg.norm(turned)) < TAKEOFF["min_change"]:
                continue
            if (speed < TAKEOFF["min_speed"] or change < TAKEOFF["min_change"] or apart(*after[-1]) < TAKEOFF["gone"]
                    or np.linalg.norm(first) < TAKEOFF["min_speed"] / 2 or first @ going <= 0):
                continue
            found.append((float(np.linalg.norm(first - coming)), f, speed))
    kept = []
    for _, f, speed in sorted(found, reverse=True):     # the sharpest change marks the touch
        if all(abs(f - g) > fps * 0.8 for g, _ in kept):
            kept.append((f, speed))
    return sorted(kept)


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


def apply(kick, evidence):
    """Attach the evidence. Only a ball that left the foot keeps a kick 'detected'."""
    kick["ball"] = evidence
    if evidence["status"] != "left_foot" and kick["status"] == "detected":
        kick["status"] = "uncertain"
    return kick
