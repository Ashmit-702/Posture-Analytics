"""Defensive stance, footwork and reaction: shared by basketball and handball.

Sideways footwork is movement across the picture, so it needs a front or angled view of the
defender. A reaction time needs a visible stimulus: an opponent's release found in the same clip.
"""
import numpy as np

from analysis.measurements import camera_view
from analysis.metrics import L_ANK, L_HIP, L_KNE, L_SHO, L_WRI, R_ANK, R_HIP, R_KNE, R_SHO, R_WRI
from analysis.motion import event, gait, largest, measure, median, quiet
from analysis.signals import bridge, runs

STANCE = {
    "knee_bend": 25.0,      # experimental, not a validated limit
    "feet_level": 0.4,      # both feet on the floor: ankle heights within this, torso lengths
    "feet_apart": 0.45,     # ankle distance across the picture, torso lengths
    "min_s": 0.5,
    "slide_speed": 0.6,     # torso lengths per second across the picture
    "slide_s": 0.2,
    "feet_together": 0.2,
    "hands_apart": 0.55,    # torso lengths; closer together the hands may be holding the ball
    "other_knee": 15.0,     # seen from the front or at an angle, the straighter knee is bent at least this far
    "gait_swaps": 1.2,      # feet trading places this often per second ...
    "gait_speed": 1.5,      # ... while moving this fast (torso lengths/s) is walking or running
}
REACTION = {"hip": 0.8, "hand": 2.5, "baseline_s": 0.3, "max_s": 1.5, "min_s": 0.1, "hold": 3}
LEG_JOINTS = (L_HIP, L_KNE, L_ANK, R_HIP, R_KNE, R_ANK)


def view_of(m):
    return camera_view(m.b, 0, m.n - 1)[0]


def signals(m):
    """Per frame: knee bend, feet apart, hands raised, spread of the hands, horizontal speed."""
    knee = np.fmax(m.knee_bend("L"), m.knee_bend("R"))
    gap = np.abs(m.k[:, L_ANK, 0] - m.k[:, R_ANK, 0]) / m.s
    middle = (m.chest[:, 1] + m.hip[:, 1]) / 2
    with np.errstate(invalid="ignore"):
        hands = (m.k[:, L_WRI, 1] < middle) | (m.k[:, R_WRI, 1] < middle)
        level = np.abs(m.k[:, L_ANK, 1] - m.k[:, R_ANK, 1]) / m.s <= STANCE["feet_level"]     # not pedalling or striding
        knees = (m.k[:, L_KNE, 1] + m.k[:, R_KNE, 1]) / 2
        grounded = (m.k[:, L_WRI, 1] > knees) & (m.k[:, R_WRI, 1] > knees)     # hands down, as in a sprint start
        low = (knee >= STANCE["knee_bend"]) & (gap >= STANCE["feet_apart"]) & level & ~grounded
    spread = np.linalg.norm(m.k[:, L_WRI] - m.k[:, R_WRI], axis=1) / m.s
    return {"knee": knee, "gap": gap, "hands": hands, "low": low, "spread": spread, "vx": m.speed_x(0.2)}


def slides(m, sig, view):
    """[(first, last, direction, feet_together)] of sideways movements; None when not visible."""
    if view not in ("front", "oblique"):
        return None
    out = []
    for direction in (1, -1):
        with np.errstate(invalid="ignore"):
            moving = direction * sig["vx"] >= STANCE["slide_speed"]
        for a, b in runs(moving):
            if (b - a + 1) / m.fps >= STANCE["slide_s"]:
                if gait(m, a, b)[0] >= STANCE["gait_swaps"] and (median(np.abs(sig["vx"][a:b + 1])) or 0) >= STANCE["gait_speed"]:
                    continue                                        # walking or running across the picture
                if not (median(sig["knee"][a:b + 1]) or 0) >= STANCE["knee_bend"]:
                    continue                                        # upright movement is not a defensive slide
                close = quiet(np.nanmin, sig["gap"][a:b + 1])
                out.append((a, b, direction, bool(close < STANCE["feet_together"])))
    return sorted(out)


def slide_measurements(m, sig, found, first=0, last=None):
    """Speed and distance of the sideways movements inside frames first..last."""
    last = m.n - 1 if last is None else last
    speeds, distance = [], 0.0
    for a, b, *_ in found or []:
        a, b = max(a, first), min(b, last)
        if b > a:
            v = np.abs(sig["vx"][a:b + 1])
            v = v[np.isfinite(v)]
            speeds += list(v)
            distance += float(v.sum()) / m.fps
    reason = "sideways footwork needs a front or angled view" if found is None else "no sideways movement was seen"
    top = float(np.percentile(speeds, 90)) if speeds else None
    return {"slide_speed": measure("Sideways speed (90th percentile)", top, reason, "torso lengths/s"),
            "slide_distance": measure("Distance moved sideways", distance if speeds else None, reason, "torso lengths")}


def footwork_measurements(found):
    reason = "sideways footwork needs a front or angled view"
    if found is None:
        return {k: measure(n, None, reason, "count") for k, n in
                (("slides", "Sideways movements"), ("direction_changes", "Changes of direction"),
                 ("feet_together", "Sideways movements with the feet coming together"))}
    return {"slides": measure("Sideways movements", len(found), unit="count"),
            "direction_changes": measure("Changes of direction", sum(a[2] != b[2] for a, b in zip(found, found[1:])), unit="count"),
            "feet_together": measure("Sideways movements with the feet coming together",
                                     sum(f[3] for f in found), unit="count")}


def stance_events(m, busy=()):
    """(events, clip-level measurements) of one stretch of a defender.

    busy: [(first, last)] frames in which the player is doing something else, such as dribbling.
    Seen from the front or at an angle, hands held together mean holding a ball, not defending.
    From the side that cannot be seen, so a stance is then only "uncertain".
    """
    sig, view = signals(m), view_of(m)
    wanted = sig["low"].copy()
    for a, b in busy:
        wanted[max(0, a):b + 1] = False
    if view in ("front", "oblique"):
        with np.errstate(invalid="ignore"):
            wanted &= m.smooth(sig["spread"], 0.3) >= STANCE["hands_apart"]
            both = np.fmin(m.knee_bend("L"), m.knee_bend("R"))        # one bent knee is a step or a rest
            wanted &= m.smooth(both, 0.3) >= STANCE["other_knee"]
    low = bridge(np.where(wanted, 1.0, np.nan), int(round(0.2 * m.fps))) == 1.0
    events = []
    for a, b in runs(low):
        if (b - a + 1) / m.fps < STANCE["min_s"]:
            continue
        if gait(m, a, b)[0] >= STANCE["gait_swaps"] and (median(np.abs(sig["vx"][a:b + 1])) or 0) >= STANCE["gait_speed"]:
            continue
        part = slice(a, b + 1)
        key = a + int(np.nanargmax(np.where(np.isfinite(sig["knee"][part]), sig["knee"][part], -1)))
        lean = np.abs(m.lean(1.0)[part])
        ms = {"knee_bend": measure("Knee bend (median)", median(sig["knee"][part])),
              "stance_width": measure("Ankle distance across the picture", median(sig["gap"][part]), unit="torso lengths"),
              "trunk_lean": measure("Trunk lean from vertical", median(lean)),
              "hands_up": measure("Time with a hand above mid-trunk", 100 * float(sig["hands"][part].mean()), unit="%"),
              "duration": measure("Time in the stance", (b - a + 1) / m.fps, unit="s")}
        found = slides(m, sig, view)
        ms.update(footwork_measurements(None if found is None else [f for f in found if f[0] <= b and f[1] >= a]))
        ms.update(slide_measurements(m, sig, found, a, b))
        events.append(event(m, "stance", "Defensive stance", key, a, b, ms, LEG_JOINTS,
                            sure=view in ("front", "oblique") and m.steady(LEG_JOINTS, a, b), view=view))
    known = np.isfinite(sig["knee"])
    summary = {"time_in_stance": measure("Share of the visible time in a defensive stance",
                                         100 * float(low[known].mean()) if known.any() else None,
                                         "the legs were not visible", "%"),
               **footwork_measurements(slides(m, sig, view)),
               **slide_measurements(m, sig, slides(m, sig, view))}
    return events, summary


def reaction(m, release):
    """(seconds or None, reason, onset index or None) after a release at clip frame `release`."""
    i, fps = release - m.start, m.fps
    before = int(round(REACTION["baseline_s"] * fps))
    after = int(round(REACTION["max_s"] * fps))
    if i - before < 0 or i + REACTION["hold"] >= m.n:
        return None, "the player was not visible around the release", None
    hip = m.smooth(m.speed_of(m.hip), 0.1)
    hand = m.smooth(np.fmax(m.speed_of(m.k[:, L_WRI]), m.speed_of(m.k[:, R_WRI])), 0.1)
    window = slice(i - before, i + 1)
    if not np.isfinite(hip[window]).any():
        return None, "the player was not clearly visible before the release", None
    limit_hip = max(REACTION["hip"], 2 * median(hip[window]))
    limit_hand = max(REACTION["hand"], 2 * (median(hand[window]) or 0.0))
    with np.errstate(invalid="ignore"):
        moving = (hip > limit_hip) | (hand > limit_hand)
    if moving[max(0, i - 2):i + 1].any():
        return None, "already moving at the release: anticipation, not a reaction time", None
    hold = REACTION["hold"]
    for j in range(i + 1, min(m.n - hold, i + after)):
        if moving[j:j + hold].all():
            seconds = (j - i) / fps
            if seconds < REACTION["min_s"]:
                return None, "moved too soon after the release to be a reaction", j
            return seconds, "", j
    return None, "no clear movement within 1.5 s of the release", None


def posture_at(m, i):
    """Blocking posture around index i."""
    sig = signals(m)
    w = slice(max(0, i - 2), min(m.n, i + 3))
    hands = (m.chest[:, 1] - np.fmin(m.k[:, L_WRI, 1], m.k[:, R_WRI, 1])) / m.s
    return {"knee_bend": measure("Knee bend", median(sig["knee"][w])),
            "stance_width": measure("Ankle distance across the picture", median(sig["gap"][w]), unit="torso lengths"),
            "hand_height": measure("Higher hand above the shoulders (negative = below)", median(hands[w]), unit="torso lengths")}


BODY_JOINTS = (L_SHO, R_SHO, L_HIP, R_HIP, L_WRI, R_WRI)


def widest(m, lo, hi):
    return largest(signals(m)["spread"][max(0, lo):min(m.n, hi + 1)])
