"""Mechanics of a one-armed throw (handball shot or pass, javelin, discus). See motion.throws."""
import numpy as np

from analysis.metrics import L_HIP, L_SHO, R_HIP, R_SHO
from analysis.motion import ARMS, LEGS, NAMES, event, largest, measure, median
from analysis.signals import smooth

HIDDEN = "the arm was not clearly visible"


def _turn_rate(m, a, b):
    """Angle of the segment a->b in the picture, and how fast it turns (deg/s)."""
    v = m.k[:, b] - m.k[:, a]
    angle = np.degrees(np.unwrap(np.nan_to_num(np.arctan2(v[:, 1], v[:, 0]))))
    angle = np.where(np.isfinite(v).all(axis=1), angle, np.nan)
    return np.abs(m.rate(smooth(angle, m.fps)))


def mechanics(m, t):
    """Measurements at the backswing and the estimated release."""
    sho, elb, wri = ARMS[t["side"]]
    cock, rel, d = t["cock"], t["release"], t["direction"]
    win = slice(max(0, rel - 1), rel + 2)
    span = slice(cock, rel + 2)
    elbow, arm, lean = m.elbow(t["side"]), m.arm_to_trunk(t["side"]), m.lean(d)
    v = m.k[min(m.n - 1, rel + 1), wri] - m.k[max(0, rel - 1), wri]
    path = float(np.degrees(np.arctan2(-v[1], abs(v[0])))) if np.isfinite(v).all() else None
    # the lead leg is the one whose ankle is further in the direction of the throw
    ahead = {s: d * m.k[rel, ankle, 0] for s, (_, _, ankle) in LEGS.items()}
    lead = max(ahead, key=ahead.get) if np.isfinite(list(ahead.values())).all() else None
    return {
        "elbow_backswing": measure("Elbow angle at the end of the backswing", median(elbow[max(0, cock - 1):cock + 2]), HIDDEN),
        "elbow_release": measure("Elbow angle at the release", median(elbow[win]), HIDDEN),
        "arm_to_trunk_backswing": measure("Upper arm against the trunk, backswing", median(arm[max(0, cock - 1):cock + 2]), HIDDEN),
        "arm_to_trunk_release": measure("Upper arm against the trunk, release", median(arm[win]), HIDDEN),
        "upper_arm_speed": measure("Fastest upper-arm swing in the picture", largest(_turn_rate(m, sho, elb)[span]), HIDDEN, "deg/s"),
        "forearm_speed": measure("Fastest forearm swing in the picture", largest(_turn_rate(m, elb, wri)[span]), HIDDEN, "deg/s"),
        "hand_speed": measure("Hand speed against the shoulders at the release", t["speed"], unit="torso lengths/s"),
        "hand_path": measure("Direction of the hand at the release (up from level)", path, HIDDEN),
        "trunk_lean_backswing": measure("Trunk lean, backswing (positive = towards the throw)", median(lean[max(0, cock - 1):cock + 2])),
        "trunk_lean_release": measure("Trunk lean, release (positive = towards the throw)", median(lean[win])),
        "lead_knee_bend": measure("Lead-leg knee bend at the release",
                                  median(m.knee_bend(lead)[win]) if lead else None, "the legs were not clearly visible"),
    }


def throw_event(m, t, kind, label, extra=None, sure=True):
    sho, elb, wri = ARMS[t["side"]]
    cock, rel = t["cock"], t["release"]
    end = min(m.n - 1, rel + int(round(0.35 * m.fps)))
    phases = [("backswing", max(0, cock - int(round(0.2 * m.fps))), cock), ("arm swing", cock + 1, rel - 1),
              ("release (estimated)", rel, rel), ("follow-through", rel + 1, end)]
    ms = {**mechanics(m, t), **(extra or {})}
    return event(m, kind, label, rel, phases[0][1], end, ms, (sho, elb, wri, L_SHO, R_SHO, L_HIP, R_HIP),
                 phases=phases, sure=sure, arm=NAMES[t["side"]], direction="right" if t["direction"] > 0 else "left")
