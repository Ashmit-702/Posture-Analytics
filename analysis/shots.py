"""Find the shots one person takes, split each into phases and decide the shooting arm.

A shot is a two-handed lift from below the shoulders followed by an elbow opening overhead.
That order is what separates it from waving, catching, dribbling with a raised off-arm or
holding a follow-through. Everything here comes from body keypoints. The ball is not
tracked, so the release is always an ESTIMATE and never a confirmed ball release.
"""
import warnings

import numpy as np

from analysis.basketball_config import ARM, SHOT
from analysis.metrics import L_ANK, R_ANK
from analysis.signals import runs

EVENTS = ("preparation", "gather", "dip", "pocket", "upward", "set_point", "release", "follow_through_end", "landing")
SIDES = ("L", "R")
L_TOE, R_TOE = 17, 20


def _nan(fn, x, default=np.nan):
    x = np.asarray(x, float)
    return float(fn(x[np.isfinite(x)])) if np.isfinite(x).any() else default


def _argbest(x, fn):
    return int(fn(x)) if np.isfinite(x).any() else None


def _clip01(x):
    return float(np.clip(x, 0, 1)) if np.isfinite(x) else 0.0


def _first(cond, start):
    """First index >= start where cond holds, else None."""
    hits = np.flatnonzero(cond[start:])
    return start + int(hits[0]) if len(hits) else None


def _release(arm, lo, hi, cfg):
    """One arm's elbow opening inside [lo, hi]: dict, or None when it does not open.

    The release is where most of the elbow extension is done AND the wrist has reached its
    top height. On the labelled clips this is within about two frames of the ball leaving;
    the highest wrist position comes several frames later, in the follow-through.
    """
    h, e = arm["wrist_h"][lo:hi + 1], arm["elbow"][lo:hi + 1]
    raised = np.flatnonzero(h > cfg["raised"])
    if not len(raised):
        return None
    # the most bent elbow once the hands are up near the shoulders; in a quick finish the arm
    # opens on its way up, so the whole lift is searched if nothing opens overhead
    for first in (max(0, raised[0] - 3), 0):
        seg = np.where((np.arange(len(e)) >= first) & np.isfinite(h), e, np.nan)
        after = np.where(np.arange(len(e)) >= raised[0], seg, np.nan)
        end = _argbest(after, np.nanargmax)
        if end is None:
            return None
        bent = _argbest(seg[:end + 1], np.nanargmin)
        opening = seg[end] - seg[bent]
        height = _nan(np.max, h[bent:])
        if opening >= cfg["min_extension"] and seg[end] >= cfg["min_final_elbow"] and height >= cfg["min_height"]:
            break
    else:
        return None
    # last time the elbow passes the fraction on its way up, so an early glitch is ignored
    level = seg[bent] + cfg["elbow_fraction"] * opening
    t_elbow = _first(seg >= level, bent)
    t_height = _first(h >= cfg["height_fraction"] * height, bent)
    rel = max(t_elbow, t_height)
    return {"bent": lo + bent, "release": lo + rel, "opening": float(opening), "final": float(seg[end]),
            "height": height}


def _after(rel, lo, hi, *series):
    """The frames rel+lo..rel+hi, cut off where the player goes out of sight: what is seen after
    a gap is no longer part of the same finish."""
    gone = _first(~np.all([np.isfinite(x) for x in series], axis=0), rel)
    stop = rel + hi + 1 if gone is None else min(gone, rel + hi + 1)
    return slice(max(rel, min(rel + lo, stop - 3)), stop)


def _evidence(body, arms, found, rel):
    """Signed evidence for the shooting arm: positive = right. Needs both arms visible."""
    w = max(2, int(round(0.25 * body.fps)))
    if rel + 3 > body.n:
        return 0.0, "the clip or the visible motion ends at the release"
    # one arm drops while the other stays up: the raised one shot the ball
    late = _after(rel, int(0.15 * body.fps), int(0.45 * body.fps), arms["L"]["wrist_h"], arms["R"]["wrist_h"])
    late_h = {s: _nan(np.median, arms[s]["wrist_h"][late]) for s in SIDES}
    if abs(late_h["R"] - late_h["L"]) > 0.6 and max(late_h.values()) > SHOT["raised"]:
        return (ARM["one_hand_evidence"] * (1 if late_h["R"] > late_h["L"] else -1),
                "only this arm finishes overhead")
    win = slice(rel, rel + w + 1)
    final = {s: _nan(np.median, arms[s]["elbow"][win]) for s in SIDES}
    height = {s: _nan(np.median, arms[s]["wrist_h"][win]) for s in SIDES}
    seen = min(_measured(body, s, rel, rel + w) for s in SIDES)
    if not all(np.isfinite([*final.values(), *height.values()])) or seen < 0.5:
        return 0.0, "the arms are not both visible around the release"
    opening = {s: found[s]["opening"] if found.get(s) else 0.0 for s in SIDES}
    ev = ((final["R"] - final["L"]) / ARM["extension_scale"]
          + (opening["R"] - opening["L"]) / ARM["range_scale"])
    return float(np.clip(ev, -2.5, 2.5)), "this arm finishes straighter while the guide arm stays bent"


def _lift(body, lo, hi, ground_lo, ground_hi):
    """How far the lower foot is above its standing level, in torso units, camera shift removed.

    Rising onto the toes lifts the ankles but not the toes, so the smaller of the two counts.
    """
    def rise(joints):
        y = body.kp[:, joints, 1] - body.camera[:, 1:2]
        low = np.nanmax(y, axis=1)          # the lower foot in the image
        ground = np.nanmedian(low[ground_lo:ground_hi + 1]) if ground_hi >= ground_lo else np.nan
        return (ground - low[lo:hi + 1]) / body.scale[lo:hi + 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.minimum(rise([L_ANK, R_ANK]), rise([L_TOE, R_TOE]))


def _event(body, i, status, confidence, note=""):
    ev = {"frame": None, "seconds": None, "status": status, "confidence": round(float(confidence), 2), "note": note}
    if i is not None:
        frame = body.start + int(i)
        ev.update(frame=frame, seconds=round(frame / body.fps, 2))
    return ev


def _missing(body, note):
    return _event(body, None, "not_identified", 0.0, note)


def _measured(body, side, lo, hi):
    """Share of frames in [lo, hi] where the arm was really seen (not bridged)."""
    joints = [5, 7, 9] if side == "L" else [6, 8, 10]
    lo, hi = max(lo, 0), min(hi, body.n - 1)
    return float(body.measured[lo:hi + 1][:, joints].all(axis=1).mean()) if hi >= lo else 0.0


def find_shots(body, cfg=SHOT):
    """(shots, rejected). Indices inside a shot are relative to body.start until finish()."""
    fps = body.fps
    if not np.isfinite(body.scale).any():
        return [], []
    arms = {s: body.arm(s) for s in SIDES}
    apart = body.hands_apart()
    top = np.fmax(arms["L"]["wrist_h"], arms["R"]["wrist_h"])
    regions = []
    for a, b in runs(np.nan_to_num(top, nan=-9) > cfg["raised"]):
        if regions and a - regions[-1][1] <= cfg["merge_gap_s"] * fps:
            regions[-1][1] = b
        else:
            regions.append([a, b])

    shots, rejected = [], []
    prev_end = 0
    for a, b in regions:
        def reject(reason):
            rejected.append({"frame": body.start + a, "reason": reason})

        back = max(prev_end, a - int(cfg["max_rise_s"] * fps))
        prev_end = b
        both = np.fmin(arms["L"]["wrist_h"], arms["R"]["wrist_h"])[back:a + 1]
        i_low = _argbest(both, np.nanargmin)
        hands_low = i_low is not None and both[i_low] < cfg["low"]
        start_missing = not hands_low and a - back < 0.5 * fps
        if not hands_low and not start_missing:
            reject("the hands were already up")
            continue
        # upward motion starts at the last low point before the hands are raised
        pocket = back
        if hands_low:
            near = max(0, len(both) - 1 - int(0.7 * fps))
            recent = _nan(np.min, both[near:], np.inf)
            level = recent if recent < cfg["low"] else both[i_low]
            pocket = back + int(np.flatnonzero(both <= level + 0.12)[-1])
            if pocket >= a - 1:
                # one-handed finish: the other hand never rises, so follow the hand that does
                up = max(SIDES, key=lambda s: np.nan_to_num(arms[s]["wrist_h"][a], nan=-9))
                own = arms[up]["wrist_h"][back + near:a + 1]
                pocket = back + near + int(np.flatnonzero(own <= _nan(np.min, own) + 0.12)[-1])
        hi = min(b, a + int(1.4 * fps))
        found = {s: _release(arms[s], pocket, hi, cfg) for s in SIDES}
        if not any(found.values()):
            reject("no overhead arm extension")
            continue
        rels = [f["release"] for f in found.values() if f]
        rel = int(round(np.mean(rels)))
        if (rel - pocket) / fps > cfg["max_rise_s"]:
            reject("too slow for a shot")
            continue

        ev, why = _evidence(body, arms, found, rel)
        lead = "R" if ev > 0 else "L"
        if not found.get(lead) or abs(ev) < 0.1:
            lead = max((s for s in SIDES if found[s]), key=lambda s: found[s]["opening"])
        bent = found[lead]["bent"]
        # a ball lifted with two hands: the wrists are close while the shooting wrist passes the
        # shoulder. A raised off-arm, a wave or a run-up swing fails this.
        h_lead = arms[lead]["wrist_h"]
        below = np.flatnonzero(np.nan_to_num(h_lead[pocket:bent + 3], nan=9) < 0.0)
        cross = pocket + int(below[-1]) if len(below) else pocket
        span = apart[max(0, cross - 2):cross + 4]
        seen = np.isfinite(span)
        together = float((span[seen] < cfg["hands_together"]).mean()) if seen.any() else 0.0
        if together < cfg["min_together"]:
            reject("the hands were not together during the lift")
            continue

        f = found[lead]
        cover = _measured(body, lead, pocket, f["release"] + 2)
        rise_s = max(f["release"] - pocket, 1) / fps
        confidence = (0.30 * _clip01((together - 0.3) / 0.5)
                      + 0.20 * _clip01(f["opening"] / 60)
                      + 0.20 * _clip01((f["height"] - 0.3) / 0.35)
                      + 0.15 * _clip01((cfg["max_rise_s"] - rise_s) / 0.8)
                      + 0.15 * _clip01((f["final"] - 120) / 40)) * (0.5 + 0.5 * cover)
        if start_missing:
            confidence *= 0.7
        if confidence < cfg["min_confidence"]:
            reject("weak evidence for a shot")
            continue
        shots.append({"region": (a, b), "pocket": pocket, "found": found, "evidence": ev, "evidence_note": why,
                      "lead": lead, "confidence": float(confidence), "start_missing": start_missing,
                      "arm_cover": cover})
    return shots, rejected


def decide_arm(shots, override="auto"):
    """(arm or None, confidence, reason) from all shots of the same person."""
    if override in SIDES:
        return override, 1.0, "set by the user"
    if not shots:
        return None, 0.0, "no shot was found"
    weights = np.array([s["confidence"] for s in shots])
    ev = np.array([s["evidence"] for s in shots])
    total = float((weights * ev).sum() / weights.sum())
    strong = ev[np.abs(ev) >= ARM["decide"]]
    if len(strong) and strong.min() < 0 < strong.max():
        return None, 0.0, "different shots point to different arms"
    if abs(total) < ARM["decide"]:
        if len(strong) and np.abs(ev).max() >= 1.0:     # one clear shot, others neutral
            total = float(strong[np.argmax(np.abs(strong))]) * 0.7
        else:
            return None, round(abs(total) / ARM["decide"] * 0.5, 2), "both arms move too alike in this view"
    arm = "R" if total > 0 else "L"
    best = max(shots, key=lambda s: abs(s["evidence"]))
    return arm, round(float(1 - 0.5 * np.exp(-1.2 * (abs(total) - 0.2))), 2), best["evidence_note"]


def finish(body, shot, arm, number, cfg=SHOT):
    """Phases, timing and type of one shot. Events that cannot be seen are not given a frame."""
    fps = body.fps
    lead = arm if arm and shot["found"].get(arm) else shot["lead"]
    f = shot["found"][lead]
    pocket, bent, rel = shot["pocket"], f["bent"], f["release"]
    seen_leaving = shot.get("ball_release")     # set when the ball was watched leaving the hand
    if seen_leaving is not None and bent <= seen_leaving < body.n:
        rel = seen_leaving
    else:
        seen_leaving = None
    held_to = shot.get("ball_held")             # the ball was still in the hand: the release is not earlier
    held_to = held_to if seen_leaving is None and held_to is not None and rel < held_to < body.n else None
    if held_to is not None:
        rel = held_to
    a, b = shot["region"]
    arms = {s: body.arm(s) for s in SIDES}
    apart = body.hands_apart()
    cover = shot["arm_cover"]
    sure = shot["confidence"] >= cfg["sure_confidence"]
    status = "estimated" if sure else "uncertain"
    ev = {}

    # gather: the hands come together (and stay together) before the lift
    look = max(0, pocket - int(1.0 * fps))
    close = np.nan_to_num(apart, nan=9) < cfg["hands_together"]
    g = pocket
    while g > look and close[g - 1]:
        g -= 1
    if not close[pocket]:
        ev["gather"] = _missing(body, "the hands were not clearly together before the lift")
    elif g == look:
        ev["gather"] = _missing(body, "the ball was already held when this part of the clip starts")
    else:
        ev["gather"] = _event(body, g, status, 0.6 * shot["confidence"], "hands come together; the ball is not tracked")
    ev["preparation"] = (_missing(body, "the clip starts during the shot") if shot["start_missing"]
                         else _event(body, min(g, pocket), status, 0.6 * shot["confidence"], "start of the shooting action"))

    # dip: deepest knee bend between the preparation and the release
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        knees = np.nanmean([body.knee("L"), body.knee("R")], axis=0)
    lo, flat = max(0, pocket - int(0.5 * fps)), None
    seg = knees[lo:rel + 1]
    k = _argbest(seg, np.nanargmin)
    if k is None or np.isfinite(seg).mean() < 0.6:
        ev["dip"] = _missing(body, "the knees are not visible")
    elif lo + k <= 1:
        ev["dip"] = _missing(body, "the deepest knee bend may lie before this part of the clip starts")
    elif _nan(np.max, knees[lo + k:rel + 3]) - seg[k] < cfg["min_dip"]:
        ev["dip"] = _missing(body, "the legs are visible but do not clearly dip")
        if not shot["start_missing"]:
            flat = body.start + int(lo + k)     # still measurable: this is how little the knees bend
    else:
        ev["dip"] = _event(body, lo + k, status, shot["confidence"])

    if shot["start_missing"]:
        ev["pocket"] = ev["upward"] = _missing(body, "the clip starts during the shot")
    else:
        ev["pocket"] = _event(body, pocket, status, 0.8 * shot["confidence"], "lowest hand position before the lift")
        ev["upward"] = _event(body, min(pocket + 1, rel), status, 0.8 * shot["confidence"])
    if arms[lead]["wrist_h"][bent] > -0.1 and bent < rel:
        ev["set_point"] = _event(body, bent, status, 0.8 * shot["confidence"], "elbow most bent with the ball raised")
    else:
        ev["set_point"] = _missing(body, "no distinct set point")

    rel_cover = _measured(body, lead, rel - 2, rel + 2)
    agree = True
    others = [x["release"] for s, x in shot["found"].items() if x and s != lead]
    if others and arm is None:
        agree = abs(others[0] - rel) <= max(2, 0.1 * fps)
    at_end = rel >= body.n - 3
    kind, kind_conf, kind_note = _kind(body, arms, apart, rel, cfg)
    finish_at_rim = kind == "layup"
    rel_ok = sure and body.torso_seen and rel_cover >= 0.6 and agree and not at_end and not finish_at_rim
    note = "estimated from arm motion; the ball is not tracked"
    if rel_cover < 0.6:
        note = "the shooting hand is hidden or out of the frame around the release"
    elif at_end:
        note = "the clip or the visible motion ends at this moment"
    elif not body.torso_seen:
        note = "the hips are out of the frame, so body size and timing are rough"
    elif finish_at_rim:
        note = "in a one-handed or running finish the ball can leave well after the arm is straight"
    strength = shot["confidence"] * (0.4 + 0.6 * rel_cover) * (1 if agree else 0.7)
    if seen_leaving is not None:
        rel_ok, note = sure, "the ball was seen leaving the hand"
        strength = max(strength, shot["confidence"])
    elif held_to is not None:
        note = "the ball was still in the hand when the arm motion suggested the release; it may leave later"
    ev["release"] = _event(body, rel, "estimated" if rel_ok else "uncertain", strength, note)
    ev["release"]["uncertainty_frames"] = int(max(2, np.ceil(cfg["release_uncertainty_s"] * fps)))
    ev["release"]["confirmed_by_ball"] = seen_leaving is not None

    # follow-through: until the shooting wrist drops back to shoulder height
    limit = min(body.n - 1, rel + int(cfg["follow_max_s"] * fps))
    h = arms[lead]["wrist_h"]
    drop = _first(np.nan_to_num(h, nan=9) < cfg["raised"], rel)
    if drop is not None and drop <= limit:
        ev["follow_through_end"] = _event(body, drop, status, 0.8 * shot["confidence"])
        follow_end, held = drop, False
    elif limit - rel >= cfg["follow_max_s"] * fps - 1 and np.isfinite(h[rel:limit + 1]).mean() > 0.7:
        ev["follow_through_end"] = _event(body, limit, status, 0.6 * shot["confidence"], "still held after 1.5 s")
        follow_end, held = limit, True
    else:
        ev["follow_through_end"] = _missing(body, "the clip or the visible motion ends first")
        follow_end, held = limit, False

    # jump and landing
    drift = _nan(np.ptp, body.camera[lo:limit + 1, 1]) / max(_nan(np.median, body.scale), 1)
    lift = _lift(body, lo, limit, max(0, lo), max(lo, min(pocket + 2, body.n - 1)))
    jumped, height = None, None
    if np.isfinite(lift).mean() < 0.6:
        ev["landing"] = _missing(body, "the feet are not visible")
    elif drift > cfg["max_camera_drift"]:
        ev["landing"] = _missing(body, "the camera moves too much to see take-off and landing")
    else:
        around = lift[max(0, rel - lo - int(0.35 * fps)):rel - lo + int(0.5 * fps) + 1]
        height = _nan(np.max, around)
        jumped = height > cfg["airborne"]
        if height > cfg["max_jump"]:
            jumped, height = None, None
            ev["landing"] = _missing(body, "the foot positions are not reliable")
        elif not jumped:
            ev["landing"] = _missing(body, "the feet do not clearly leave the floor")
            jumped = None if height > cfg["grounded"] else False
        else:
            peak = max(0, rel - lo - int(0.35 * fps)) + int(np.nanargmax(around))
            low = np.nan_to_num(lift, nan=9) < 0.5 * cfg["airborne"]
            down = _first(low[:-1] & low[1:], peak)     # both frames, so the last frame alone proves nothing
            ev["landing"] = (_event(body, lo + down, status, 0.6 * shot["confidence"]) if down is not None and lo + down > rel + 1
                             else _missing(body, "the clip or the visible motion ends before the landing"))

    if kind == "two_leg":
        kind, kind_conf, kind_note = {
            None: ("jump_or_set_shot", 0.5, "two-leg shot; the video does not show clearly whether the feet leave the floor"),
            True: ("jump_shot", 0.7, "two-leg shot with a jump"),
            False: ("set_shot", 0.6, "two-leg shot, feet stay on or near the floor (for example a free throw)"),
        }[jumped]
    end = max([follow_end] + ([ev["landing"]["frame"] - body.start] if ev["landing"]["frame"] is not None else []))
    first = min(x for x in (g, pocket, lo + (k or 0)))
    return {
        "number": number, "status": "detected" if sure else "uncertain", "confidence": round(shot["confidence"], 2),
        "type": kind, "type_confidence": kind_conf, "type_note": kind_note,
        "arm": arm, "lead": lead,
        "start_frame": body.start + int(first), "end_frame": body.start + int(end),
        "start_seconds": round((body.start + first) / fps, 2), "end_seconds": round((body.start + end) / fps, 2),
        "events": {name: ev[name] for name in EVENTS}, "arm_coverage": round(cover, 2),
        "jump_height": round(height, 2) if jumped else None, "follow_through_held": held,
        "deepest_bend_frame": ev["dip"]["frame"] if ev["dip"]["frame"] is not None else flat,
    }


def _kind(body, arms, apart, rel, cfg):
    """'layup' (any one-leg or one-handed finish), 'two_leg' or 'unknown'."""
    w = max(1, int(round(0.1 * body.fps)))
    late = _after(rel, w, 4 * w, apart)
    after = _nan(np.median, apart[late])
    low = min(_nan(np.median, arms[s]["wrist_h"][late], 9) for s in SIDES)
    diff = _nan(np.median, np.abs(body.knee("L") - body.knee("R"))[max(0, rel - 3 * w):rel + w + 1])
    if after > cfg["one_hand"] and low < 0.2:
        return "layup", 0.8, "one-handed finish (layup, dunk or floater)"
    if diff > cfg["one_leg"]:
        return "layup", 0.7, "one-leg take-off (layup, floater or runner)"
    if not np.isfinite(diff):
        return "unknown", 0.0, "the legs are not visible"
    return "two_leg", 0.5, ""
