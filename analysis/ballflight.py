"""What the ball did after an estimated release: its speed and whom it reached.

Uses the optional ball model. A ball that is not seen often enough gives no value.
"""
import numpy as np

from analysis.ball import paths
from analysis.metrics import L_WRI, R_WRI
from analysis.motion import ARMS, measure, quiet

FLIGHT = {
    "window_s": 0.3,        # the ball is followed this long after the release
    "start_reach": 1.2,     # the flight begins this close to the throwing hand, torso lengths
    "min_sightings": 3,
    "min_speed": 4.0,       # torso lengths per second: slower is not a thrown ball
    "catch_reach": 0.6,
    "hand_before_s": 0.3,   # the ball is looked for at the throwing hand this long before the release
    "catch_s": 1.5,
}


def requests(m, ev):
    """{clip frame: (x, y, side)} in camera-removed pixels: a widening search around the release."""
    i = ev["key_frame"] - m.start
    wri = ARMS["L" if ev["arm"] == "left" else "R"][2]
    size = float(quiet(np.nanmedian, m.s))
    if not np.isfinite(m.k[i, wri]).all():
        return {}
    x, y = float(m.k[i, wri, 0]), float(m.k[i, wri, 1])
    d = 1 if ev["direction"] == "right" else -1
    out = {}
    for n in range(-int(round(FLIGHT["hand_before_s"] * m.fps)), int(round(FLIGHT["window_s"] * m.fps)) + 1):
        if n < 0:       # before the release the ball is where the hand is
            hand = m.k[i + n, wri] if 0 <= i + n else m.k[i, wri]
            if np.isfinite(hand).all():
                out[ev["key_frame"] + n] = (float(hand[0]), float(hand[1]), max(480.0, 4 * size))
            continue
        out[ev["key_frame"] + n] = (x + d * 1.5 * size * max(0, n), y, max(480.0, (4 + 2 * max(0, n)) * size))
    return out


def speed(m, ev, balls):
    """Add ball_speed, in torso lengths per second, to the event's measurements."""
    i = ev["key_frame"] - m.start
    wri = ARMS["L" if ev["arm"] == "left" else "R"][2]
    size = float(quiet(np.nanmedian, m.s))
    hand = m.k[i, wri]
    flights = []
    seen = {f: balls[f] for f in balls if f >= ev["key_frame"] - 1 and balls[f]}
    # a thrown ball can move several torso lengths between frames
    scale = 3 * size
    for p in paths(seen, scale) if seen else []:
        if len(p) < FLIGHT["min_sightings"] or np.hypot(p[0][1] - hand[0], p[0][2] - hand[1]) > FLIGHT["start_reach"] * size:
            continue
        steps = [np.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(p, p[1:])]
        value = float(np.median(steps)) * m.fps / size
        if value >= FLIGHT["min_speed"]:
            flights.append((len(p), value))
    value = max(flights)[1] if flights else None
    why = "the ball was not followed after the release"
    ev["measurements"]["ball_speed"] = measure("Ball speed across the picture", value, why, "torso lengths/s")
    return value


def held(m, ev, balls):
    """Whether a ball was seen at the throwing hand just before or at the release."""
    wri = ARMS["L" if ev["arm"] == "left" else "R"][2]
    size = float(quiet(np.nanmedian, m.s))
    for f in range(ev["key_frame"] - int(round(FLIGHT["hand_before_s"] * m.fps)), ev["key_frame"] + 2):
        i = f - m.start
        if 0 <= i < m.n and np.isfinite(m.k[i, wri]).all():
            if any(np.hypot(x - m.k[i, wri, 0], y - m.k[i, wri, 1]) <= FLIGHT["catch_reach"] * size for _, x, y in balls.get(f, [])):
                return True
    return False


def reached(m, ev, balls, others):
    """(number of the other person whose hands the ball got to, clip frame), or (None, None).

    others: [(number, Motion)].
    """
    limit = ev["key_frame"] + int(round(FLIGHT["catch_s"] * m.fps))
    for f in sorted(balls):
        if not ev["key_frame"] + 2 <= f <= limit:
            continue
        for number, o in others:
            i = f - o.start
            if not 0 <= i < o.n:
                continue
            size = float(quiet(np.nanmedian, o.s))
            hands = o.k[i, [L_WRI, R_WRI]]
            for _, x, y in balls[f]:
                near = np.hypot(hands[:, 0] - x, hands[:, 1] - y)
                if np.isfinite(near).any() and np.nanmin(near) <= FLIGHT["catch_reach"] * size:
                    return number, f
    return None, None
