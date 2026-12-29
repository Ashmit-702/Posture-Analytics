"""Movement shared by the event analyses: people, speed, jumps and one-armed throws.

Everything is measured in the picture from one camera. Lengths are in torso lengths
(mid-shoulder to mid-hip) with the camera movement removed, speeds in torso lengths per second,
times in seconds. Metres are only given when the athlete's height is supplied, and then they are
approximate: they assume the movement is across the picture.
"""
import warnings

import numpy as np
from scipy.ndimage import uniform_filter1d

from analysis.gait import MIN_FPS, MIN_TORSO_PX, _value
from analysis.measurements import facing
from analysis.metrics import (L_ANK, L_ELB, L_HIP, L_KNE, L_SHO, L_WRI, R_ANK, R_ELB, R_HIP, R_KNE, R_SHO, R_WRI)
from analysis.signals import Body, interior_angle, runs, split_at_jumps

MIN_TRACK_S = 0.5
CLEAR_TORSO_PX = 40.0       # keypoints of smaller people are less reliable
ARMS = {"L": (L_SHO, L_ELB, L_WRI), "R": (R_SHO, R_ELB, R_WRI)}
LEGS = {"L": (L_HIP, L_KNE, L_ANK), "R": (R_HIP, R_KNE, R_ANK)}
NAMES = {"L": "left", "R": "right"}
TOES = [17, 20]

JUMP = {
    "airborne": 0.15,       # both feet this far above the ground level
    "min_lift": 0.30,       # highest point of a jump; a running stride stays below
    "min_hip_rise": 0.12,
    "min_s": 0.2, "max_s": 1.3,
    "ground_window_s": 1.2,
    # free flight: the hips follow a parabola pulling downwards at about g
    # A complete flight that does not fall is rejected. A flight cut off before the landing
    # (often the case over a high jump bar) cannot be checked: it is kept, and never called real.
    "cut_off_min_s": 0.15,
    "min_gravity": 3.0,     # torso lengths/s²: below this the body is not falling
    "real_gravity": (7.0, 55.0),    # outside this the timing is not that of a real-time jump
    "max_fit_error": 0.12,  # torso lengths
}
THROW = {
    "min_speed": 5.0,       # wrist relative to the shoulders
    "min_height": -0.2,     # wrist above this at release, 0 = shoulder level
    "max_height": 9.0,      # and below this (discus is released near shoulder height)
    "min_elbow": 110.0,     # the arm has opened
    "min_travel": 0.5,      # from the backswing to the fastest point, about half the whole path
    "other_arm": 0.75,      # the other wrist is slower than this share: a one-armed movement
    "min_gap_s": 0.8,
    "backswing_s": 0.6,
    "max_speed": 30.0,      # faster is a keypoint jumping, not a hand
    "support": 0.6,         # the neighbouring frames are nearly as fast as the peak
    "arm_conf": 0.5,
}


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(*a, **k)


def median(x):
    x = np.asarray(x, float)
    return float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else None


def largest(x):
    x = np.asarray(x, float)
    return float(x[np.isfinite(x)].max()) if np.isfinite(x).any() else None


def measure(name, value, reason="not clearly visible", unit="deg"):
    return {"name": name, **_value(value, reason, unit)}


class Motion:
    """One stretch of one person, with the camera movement removed."""

    def __init__(self, body):
        self.b, self.fps, self.n, self.start = body, body.fps, body.n, body.start
        self.k = body.kp - body.camera[:, None, :]
        self.s = body.scale
        self.hip = (self.k[:, L_HIP] + self.k[:, R_HIP]) / 2
        self.chest = (self.k[:, L_SHO] + self.k[:, R_SHO]) / 2
        self._lift = None

    def seen(self, joints, i, spread=2):
        lo, hi = max(0, i - spread), min(self.n, i + spread + 1)
        return float(self.b.measured[lo:hi][:, list(joints)].all(axis=1).mean()) if hi > lo else 0.0

    def smooth(self, x, seconds):
        """Moving average that leaves gaps empty."""
        x = np.asarray(x, float)
        out = np.full_like(x, np.nan)
        for a, b in runs(np.isfinite(x)):
            out[a:b + 1] = uniform_filter1d(x[a:b + 1], max(1, int(round(seconds * self.fps))), mode="nearest")
        return out

    def rate(self, x):
        """Change per second."""
        return np.gradient(x) * self.fps if len(x) > 1 else np.zeros(len(x))

    def speed_x(self, smooth_s=0.3):
        """Horizontal hip speed, signed, torso lengths per second."""
        return self.smooth(self.rate(self.hip[:, 0]) / self.s, smooth_s)

    def speed_of(self, points):
        """Speed of (T,2) points in the picture, torso lengths per second."""
        return np.hypot(np.gradient(points[:, 0]), np.gradient(points[:, 1])) * self.fps / self.s

    def knee_bend(self, side):
        return 180 - self.b.knee(side)

    def elbow(self, side):
        sho, elb, wri = ARMS[side]
        return interior_angle(self.k[:, sho], self.k[:, elb], self.k[:, wri])

    def arm_to_trunk(self, side):
        """Angle between the trunk and the upper arm: 0 = hanging, 90 = level, 180 = straight up."""
        sho, elb, _ = ARMS[side]
        return interior_angle(self.k[:, LEGS[side][0]], self.k[:, sho], self.k[:, elb])

    def steady(self, joints, lo, hi):
        """One person, clearly seen, over frames lo..hi: confident joints, a stable size and no teleport."""
        lo, hi = max(0, lo), min(self.n, hi + 1)
        if hi - lo < 2:
            return False
        sure = (self.b.conf[lo:hi][:, list(joints)] >= 0.5).all(axis=1).mean()
        raw = self.b.raw[lo:hi]
        torso = np.linalg.norm((raw[:, L_SHO] + raw[:, R_SHO] - raw[:, L_HIP] - raw[:, R_HIP]) / 2, axis=1)
        hips = (raw[:, L_HIP] + raw[:, R_HIP]) / 2 - self.b.camera[lo:hi]
        step = np.linalg.norm(np.diff(hips, axis=0), axis=1) / self.s[lo + 1:hi]
        size = quiet(np.nanpercentile, torso, 90) / max(quiet(np.nanpercentile, torso, 10), 1e-6)
        return bool(sure >= 0.8 and size <= 1.6 and not (step > 0.8).any())

    def lean(self, direction):
        """Trunk angle from vertical, positive towards `direction` (+1 right of the picture)."""
        v = self.chest - self.hip
        return np.degrees(np.arctan2(direction * v[:, 0], -v[:, 1]))

    def facing(self, lo, hi):
        return float(facing(self.b, max(0, lo), min(self.n - 1, hi)))

    @property
    def lift(self):
        """How far the lower foot is above the ground level of the moment, torso lengths."""
        if self._lift is None:
            half = int(round(JUMP["ground_window_s"] * self.fps))

            def rise(joints):
                y = self.k[:, joints, 1]
                low = quiet(np.nanmax, y, axis=1)
                ground = np.array([quiet(np.nanpercentile, low[max(0, i - half):i + half + 1], 80) for i in range(self.n)])
                return (ground - low) / self.s

            # rising onto the toes lifts the ankles but not the toes, so the smaller one counts
            self._lift = np.fmin(rise([L_ANK, R_ANK]), rise(TOES))
        return self._lift


def gait(m, a, b):
    """(times the lower foot changes per second, how far the feet move past each other in torso lengths).

    Running and walking swap the feet again and again; a defensive slide or a dribble on the spot does not.
    """
    d = (m.k[a:b + 1, L_ANK, 1] - m.k[a:b + 1, R_ANK, 1]) / m.s[a:b + 1]
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return 0.0, 0.0
    clear = d[np.abs(d) > 0.2]
    swaps = int((np.diff(np.sign(clear)) != 0).sum())
    return swaps / ((b - a + 1) / m.fps), float(np.percentile(d, 90) - np.percentile(d, 10))


def jumps(m, **limits):
    """[{takeoff, peak, landing, lift, hip_rise, seconds}] with indices inside the stretch.

    takeoff / landing are the last and first frames on the ground; landing is None when it is not seen.
    """
    cfg = {**JUMP, **limits}
    lift, out = m.lift, []
    with np.errstate(invalid="ignore"):
        up = lift > cfg["airborne"]
    for a, b in runs(up):
        seconds = (b - a + 1) / m.fps
        landing = b + 1 if b + 1 < m.n and np.isfinite(lift[b + 1]) else None
        shortest = cfg["min_s"] if landing is not None else min(cfg["min_s"], cfg["cut_off_min_s"])
        if a == 0 or not shortest <= seconds <= cfg["max_s"] or not largest(lift[a:b + 1]) >= cfg["min_lift"]:
            continue
        hips = m.hip[a:b + 1, 1]
        if not np.isfinite(hips).any() or not np.isfinite(m.hip[a - 1, 1]):
            continue
        peak = a + int(np.nanargmin(hips))
        rise = float((m.hip[a - 1, 1] - m.hip[peak, 1]) / m.s[peak])
        if rise < cfg["min_hip_rise"]:
            continue
        flight = m.hip[a:b + 1, 1] / m.s[a:b + 1]
        t = np.arange(len(flight)) / m.fps
        ok = np.isfinite(flight)
        if ok.sum() < 4:
            continue
        fit = np.polyfit(t[ok], flight[ok], 2)
        gravity = float(2 * fit[0])             # image y grows downwards, so falling is positive
        error = float(np.sqrt(np.mean((np.polyval(fit, t[ok]) - flight[ok]) ** 2)))
        falls = gravity >= cfg["min_gravity"] and error <= cfg["max_fit_error"]
        if not falls and landing is not None:
            continue
        real = falls and cfg["real_gravity"][0] <= gravity <= cfg["real_gravity"][1]
        out.append({"takeoff": a - 1, "peak": peak, "landing": landing, "lift": float(largest(lift[a:b + 1])),
                    "hip_rise": rise, "seconds": seconds, "gravity": gravity, "real_time": bool(real)})
    return out


def _release(elbow, cock, peak, fps):
    """First frame from the speed peak in which most of the elbow opening is done, at most 0.1 s later."""
    last = min(len(elbow) - 1, peak + max(1, int(round(0.1 * fps))))
    bent, straight = elbow[cock:peak + 1], elbow[peak:last + 1]
    if not np.isfinite(bent).any() or not np.isfinite(straight).any():
        return peak
    low = np.nanmin(bent)
    level = low + 0.75 * (np.nanmax(straight) - low)
    with np.errstate(invalid="ignore"):
        hits = np.flatnonzero(straight >= level)
    return peak + int(hits[0]) if len(hits) else peak


def throws(m, **limits):
    """Fast one-armed movements that look like a throw.

    The release is ESTIMATED: the frame, at or up to 0.1 s after the fastest hand movement, in which
    the elbow has mostly opened. The ball or implement is not used here. Returns [{side, cock, release, speed, direction, travel}].
    """
    cfg = {**THROW, **limits}
    rel = {s: (m.k[:, ARMS[s][2]] - m.chest) / m.s[:, None] for s in ARMS}
    speed = {s: np.hypot(*np.gradient(rel[s], axis=0).T) * m.fps if m.n > 1 else np.zeros(m.n) for s in ARMS}
    reach = max(2, int(round(0.2 * m.fps)))
    back = int(round(cfg["backswing_s"] * m.fps))
    found = []
    for side, other in (("L", "R"), ("R", "L")):
        sho, elb, wri = ARMS[side]
        height = (m.k[:, sho, 1] - m.k[:, wri, 1]) / m.s
        elbow = m.elbow(side)
        for j in range(1, m.n - 1):
            v = speed[side][j]
            if not cfg["min_speed"] <= v <= cfg["max_speed"] or v < largest(speed[side][max(0, j - reach):j + reach + 1]):
                continue
            # a real swing is fast over several frames; a mislocated wrist is fast in one
            if not max(np.nan_to_num(speed[side][j - 1]), np.nan_to_num(speed[side][j + 1])) >= cfg["support"] * v:
                continue
            if (m.b.conf[max(0, j - 3):j + 3][:, [sho, elb, wri]] >= cfg["arm_conf"]).all(axis=1).mean() < 0.8:
                continue
            after = slice(j, j + max(2, int(round(0.15 * m.fps))) + 1)
            if not cfg["min_height"] <= height[j] <= cfg["max_height"] or not (largest(elbow[after]) or 0) >= cfg["min_elbow"]:
                continue
            others = largest(speed[other][max(0, j - 2):j + 3])
            if others is not None and others > cfg["other_arm"] * v:
                continue
            step = rel[side][j + 1] - rel[side][j - 1]
            norm = np.linalg.norm(step)
            if not norm > 0:
                continue
            u = step / norm
            along = (rel[side][max(0, j - back):j + 1] - rel[side][j]) @ u
            if not np.isfinite(along).any():
                continue
            cock = max(0, j - back) + int(np.nanargmin(along))
            travel = float(-np.nanmin(along))
            if travel < cfg["min_travel"]:
                continue
            direction = m.facing(cock - back, j) or float(np.sign(u[0]) or 1)
            found.append({"side": side, "cock": cock, "release": _release(elbow, cock, j, m.fps), "speed": float(v), "travel": travel,
                          "direction": direction})
    kept = []
    for t in sorted(found, key=lambda t: -t["speed"]):
        if all(abs(t["release"] - o["release"]) >= cfg["min_gap_s"] * m.fps for o in kept):
            kept.append(t)
    return sorted(kept, key=lambda t: t["release"])


class Person:
    """One tracked person: the stretches without a teleport, and a number the user can choose."""

    def __init__(self, track, stretches):
        self.track, self.stretches, self.number = track, stretches, None

    @property
    def poses(self):
        return self.track.poses

    @property
    def frames(self):
        return min(self.poses), max(self.poses)

    @property
    def torso_px(self):
        sizes = [median(m.s) for m in self.stretches]
        return median([s for s in sizes if s is not None]) or 0.0


def people(clip):
    """Tracked people seen long enough, numbered 1.. by size, centrality and time on screen."""
    fps, w, h = clip["fps"], clip["w"], clip["h"]
    out = []
    for t in clip["tracks"]:
        if len(t.poses) < MIN_TRACK_S * fps:
            continue
        stretches = []
        for a, b in split_at_jumps(t.poses, fps):
            if b - a < 0.4 * fps:
                continue
            body = Body(t.poses, fps, a, b, w, h, clip["camera"])
            if fps >= MIN_FPS and body.torso_seen and np.isfinite(body.scale).any() and np.nanmedian(body.scale) >= MIN_TORSO_PX:
                stretches.append(Motion(body))
        out.append(Person(t, stretches))

    def prominence(p):
        boxes = np.array([p.track.boxes[f] for f in p.poses if f in p.track.boxes])
        bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        off = np.hypot((boxes[:, 0] + bw / 2) / w - 0.5, (boxes[:, 1] + bh / 2) / h - 0.5)
        return float(np.median(bw * bh * (1 - np.minimum(off, 0.7)))) * len(boxes) ** 0.5

    out.sort(key=prominence, reverse=True)
    for i, p in enumerate(out):
        p.number = i + 1
    return out


def choose(found, person, score, what, fallback=True):
    """(status, person or None, reason). score(person) > 0 means the wanted movement was seen.

    Nobody is picked by size when several people are visible and none shows the movement.
    """
    if not found:
        return "no_person", None, "No person was seen clearly enough to follow."
    if person != "auto":
        pick = next((p for p in found if p.number == int(person)), None)
        if pick is None:
            return "not_found", None, f"Person {person} does not exist. {len(found)} people can be selected."
        return "manual", pick, f"Person {person} was selected by the user."
    scores = {p.number: score(p) for p in found}
    ranked = sorted((p for p in found if scores[p.number] > 0), key=lambda p: -scores[p.number])
    if len(ranked) > 1 and scores[ranked[1].number] >= 0.8 * scores[ranked[0].number]:
        return "ambiguous", None, (f"More than one person shows {what}: numbers {ranked[0].number} and "
                                   f"{ranked[1].number}. Choose the person to follow.")
    if ranked:
        return "identified", ranked[0], f"This person shows the clearest {what.split(' ', 1)[-1]}."
    if fallback and len(found) == 1:
        return "only_person", found[0], f"Only one person is visible; no {what.split(' ', 1)[-1]} was recognised."
    return "no_movement", None, f"Nobody shows {what}. Choose a person to follow, or upload another clip."


def event(m, kind, label, key, start, end, measurements, joints, phases=(), sure=True, **extra):
    """One reported moment. Indices are inside the stretch; the result uses clip frames."""
    fps, c = m.fps, m.start
    start, end = int(max(0, start)), int(min(m.n - 1, max(end, start)))
    clear = m.seen(joints, key) >= 0.8 and median(m.s) >= CLEAR_TORSO_PX
    span = lambda a, b: {"start_frame": c + int(a), "end_frame": c + int(b),
                         "start_seconds": round((c + int(a)) / fps, 2), "end_seconds": round((c + int(b)) / fps, 2)}
    return {"kind": kind, "label": label, "status": "detected" if sure and clear else "uncertain",
            "key_frame": c + int(key), "seconds": round((c + int(key)) / fps, 2), **span(start, end),
            "phases": [{"name": n, **span(a, b)} for n, a, b in phases if b >= a],
            "measurements": measurements, **extra}
