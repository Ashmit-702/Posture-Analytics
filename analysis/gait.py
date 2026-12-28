"""Leg movement shared by football and athletics: leg signals and running.

Reads sideways movement in the picture, so it needs a side or angled view. Lengths are in torso
lengths (mid-shoulder to mid-hip), angles in degrees, times in seconds. Nothing is judged.
"""
import warnings

import numpy as np

from analysis.basketball_config import METRIC_CONF
from analysis.measurements import camera_view, facing
from analysis.metrics import L_ANK, L_HIP, L_KNE, L_SHO, R_ANK, R_HIP, R_KNE, R_SHO

RUN = {
    "min_step_s": 0.2, "max_step_s": 0.42,  # 143-300 steps per minute; walking is slower
    "min_peaks": 5,                         # four full steps
    "max_irregularity": 0.3,                # spread of step times / mean
    "noise": 0.12,                          # a foot this much higher than the other starts a step
    "min_lift": 0.2,                        # typical largest height difference; walking stays below
}
MIN_FPS = 24.0
MIN_TORSO_PX = 25.0
FRONT_HIPS = 0.30           # hip width / torso length below this cannot be a front-on view

LEGS = {"L": (L_SHO, L_HIP, L_KNE, L_ANK), "R": (R_SHO, R_HIP, R_KNE, R_ANK)}
NAMES = {"L": "left", "R": "right"}


def _quiet(fn, *a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(fn(*a))


class Legs:
    """Leg signals of one Body with the camera movement removed."""

    def __init__(self, body):
        self.b = body
        self.fps, self.n = body.fps, body.n
        self.k = body.kp - body.camera[:, None, :]
        self.s = body.scale
        self.speed, self.flex = {}, {}
        for side, (_, _, _, ank) in LEGS.items():
            step = np.gradient(self.k[:, ank], axis=0) if self.n > 1 else np.zeros((self.n, 2))
            self.speed[side] = np.linalg.norm(step, axis=1) * self.fps / self.s
            self.flex[side] = 180 - body.knee(side)

    def seen(self, joints, i, spread=1):
        """True when the joints were clearly seen around frame i."""
        lo, hi = max(0, i - spread), min(self.n, i + spread + 1)
        ok = (self.b.conf[lo:hi][:, joints] >= METRIC_CONF) & self.b.inside[lo:hi][:, joints]
        return bool(ok.all(axis=1).mean() >= 0.6)


def _value(value, reason="", unit="deg"):
    ok = value is not None and np.isfinite(value)
    digits = 0 if unit == "deg" else 2
    return {"value": (int(round(value)) if digits == 0 else round(float(value), digits)) if ok else None,
            "unit": unit, "reason": "" if ok else reason}


def _trunk(k, i, direction):
    v = (k[i, L_SHO] + k[i, R_SHO] - k[i, L_HIP] - k[i, R_HIP]) / 2
    return float(np.degrees(np.arctan2(direction * v[0], -v[1])))


def _view(body, lo, hi):
    """camera_view, but front-on only when the hips agree: in a kick or a stride the shoulders
    twist against the hips and can look square to the camera when the legs are not."""
    view, ratio = camera_view(body, lo, hi)
    if view == "front":
        k = body.kp[max(0, lo):hi + 1]
        hips = np.abs(k[:, L_HIP, 0] - k[:, R_HIP, 0]) / body.scale[max(0, lo):hi + 1]
        if np.isfinite(hips).any() and _quiet(np.nanmedian, hips) < FRONT_HIPS:
            view = "oblique"
    return view, ratio


def step_peaks(diff):
    """Frames where one foot is highest above the other, the two feet taking turns.

    This is seen from the front, the side and at an angle, unlike feet crossing sideways.
    A new peak needs the other foot to rise clearly, so jitter around level feet adds none.
    """
    peaks, side, best = [], 0, None
    for i, v in enumerate(diff):
        if not np.isfinite(v) or abs(v) < RUN["noise"]:
            continue
        if np.sign(v) != side:
            if best:
                peaks.append(best)
            side, best = np.sign(v), (i, abs(v))
        elif abs(v) > best[1]:
            best = (i, abs(v))
    return peaks + [best] if best else peaks


def find_running(body):
    """The longest stretch of running in one Body, or None."""
    if body.fps < MIN_FPS or not np.isfinite(body.scale).any() or np.nanmedian(body.scale) < MIN_TORSO_PX:
        return None
    legs = Legs(body)
    fps, k, s = legs.fps, legs.k, legs.s
    diff = (k[:, L_ANK, 1] - k[:, R_ANK, 1]) / s
    peaks = step_peaks(diff)
    runs, run = [], peaks[:1]
    for before, peak in zip(peaks, peaks[1:]):
        gap = (peak[0] - before[0]) / fps
        if RUN["min_step_s"] <= gap <= RUN["max_step_s"] and np.isfinite(diff[before[0]:peak[0]]).all():
            run.append(peak)
        else:
            runs.append(run)
            run = [peak]
    runs.append(run)
    good = []
    for r in runs:
        if len(r) < RUN["min_peaks"]:
            continue
        steps = np.diff([i for i, _ in r]) / fps
        if steps.std() / steps.mean() <= RUN["max_irregularity"] and np.median([h for _, h in r]) >= RUN["min_lift"]:
            good.append(r)
    if not good:
        return None
    top = [i for i, _ in max(good, key=len)]
    steps = np.diff(top) / fps
    # where the legs pass each other, between two peaks: one stride is two of these
    r = [(x + y) // 2 for x, y in zip(top, top[1:])]
    a, b = top[0], top[-1]
    view, ratio = _view(body, a, b)
    travel = (k[b, L_HIP, 0] + k[b, R_HIP, 0] - k[a, L_HIP, 0] - k[a, R_HIP, 0]) / 2 / _quiet(np.nanmedian, s[a:b + 1])
    d = float(np.sign(travel)) if abs(travel) / ((b - a) / fps) > 0.5 else float(facing(body, a, b))
    bad_view = None if view in ("side", "oblique") else "needs a side or angled view"

    def leg_peak(side, fn):
        """Median over strides of the largest value of one leg, clearly seen frames only."""
        joints = list(LEGS[side][1:])
        ok = ((body.conf[:, joints] >= METRIC_CONF) & body.inside[:, joints]).all(axis=1)
        series = np.where(ok, fn(side), np.nan)
        peaks = [_quiet(np.nanmax, series[x:y + 1]) for x, y in zip(r[::2], r[2::2])
                 if np.isfinite(series[x:y + 1]).mean() > 0.6]
        return float(np.median(peaks)) if peaks else None

    def thigh(side):
        _, hip, knee, _ = LEGS[side]
        v = k[:, knee] - k[:, hip]
        return np.degrees(np.arctan2(d * v[:, 0], v[:, 1]))

    hidden = bad_view or (None if d else "it is unclear which way the player moves")
    measurements = {"cadence": {"name": "Cadence", **_value(60 / steps.mean(), unit="steps/min")}}
    drive, bend = {}, {}
    for side, name in NAMES.items():
        drive[side] = leg_peak(side, thigh) if not hidden else None
        bend[side] = leg_peak(side, lambda x: legs.flex[x]) if not bad_view else None
        measurements[f"knee_drive_{name}"] = {"name": f"Knee drive, {name} thigh forward",
                                              **_value(drive[side], hidden or "the leg was not clearly visible")}
        measurements[f"swing_knee_bend_{name}"] = {"name": f"Largest {name} knee bend in the swing",
                                                   **_value(bend[side], bad_view or "the leg was not clearly visible")}
    for mid, label, values in (("knee_drive_difference", "Knee drive, left minus right", drive),
                               ("knee_bend_difference", "Swing knee bend, left minus right", bend)):
        ok = view == "side" and None not in values.values()
        measurements[mid] = {"name": label, **_value(values["L"] - values["R"] if ok else None,
                                                     "needs a true side view and both legs visible")}
    lean = [_trunk(k, i, d) for i in range(a, b + 1) if legs.seen([L_SHO, R_SHO, L_HIP, R_HIP], i, 0)] if not hidden else []
    measurements["trunk_lean"] = {"name": "Trunk lean (positive = forwards)",
                                  **_value(float(np.median(lean)) if lean else None, hidden or "the trunk was not clearly visible")}
    return {"start_frame": body.start + a, "end_frame": body.start + b, "steps": len(top) - 1,
            "start_seconds": round((body.start + a) / fps, 2), "end_seconds": round((body.start + b) / fps, 2),
            "leg_passing_frames": [body.start + i for i in r], "view": view, "view_ratio": ratio,
            "measurements": measurements}
