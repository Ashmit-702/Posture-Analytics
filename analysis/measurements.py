"""Per-shot measurements: what each one means, when it is allowed, and its value.

Every measurement is a 2D image angle or distance, not a 3D joint angle. Each one lists the
camera views in which it means something. In any other view, or when its joints were not
clearly seen, it has no value and says why.
"""
import warnings

import numpy as np

from analysis.basketball_config import FORESHORTENED, METRIC_CONF, MIN_WINDOW_COVER, SHOT, VIEW
from analysis.metrics import (L_ANK, L_ELB, L_HAND_MID, L_HIP, L_KNE, L_SHO, L_WRI, R_ANK, R_ELB, R_HAND_MID,
                              R_HIP, R_KNE, R_SHO, R_WRI, signed_angle)
from analysis.signals import interior_angle

SIDE_ON = ("side", "oblique")
ANY = ("front", "oblique", "side")

METRICS = {
    "knee_flexion": {
        "name": "Knee bend at the dip", "unit": "deg", "views": SIDE_ON,
        "definition": "How far the knee is bent at the deepest point before the release. 0 = straight leg.",
        "method": "180 minus the hip-knee-ankle angle, on the leg the camera sees best.",
        "joints": "hip, knee, ankle",
        "limits": "Looks smaller than it is unless filmed from the side. Typical video error 4-7 deg."},
    "hip_flexion": {
        "name": "Hip bend at the dip", "unit": "deg", "views": SIDE_ON,
        "definition": "How far the hip is folded at the dip. 0 = standing straight.",
        "method": "180 minus the shoulder-hip-knee angle, on the leg the camera sees best.",
        "joints": "shoulder, hip, knee", "limits": "Loose shorts hide the hip joint."},
    "elbow_set": {
        "name": "Elbow angle at the set point", "unit": "deg", "views": SIDE_ON,
        "definition": "Angle inside the shooting elbow when it is most bent. 180 = straight.",
        "method": "Shoulder-elbow-wrist angle.", "joints": "shooting shoulder, elbow, wrist",
        "limits": "Wrong when the arm points towards the camera."},
    "elbow_extension": {
        "name": "Elbow angle just after release", "unit": "deg", "views": ANY,
        "definition": "How straight the shooting arm gets as the ball leaves. 180 = straight.",
        "method": "Median shoulder-elbow-wrist angle in the 0.15 s after the estimated release.",
        "joints": "shooting shoulder, elbow, wrist",
        "limits": "Not reported when the arm is foreshortened. Release is an estimate."},
    "shoulder_elevation": {
        "name": "Upper-arm height at release", "unit": "deg", "views": SIDE_ON,
        "definition": "Angle between the trunk and the shooting upper arm. 90 = level, 180 = straight up.",
        "method": "Hip-shoulder-elbow angle around the release.",
        "joints": "shooting hip, shoulder, elbow", "limits": "Needs a side view."},
    "elbow_flare": {
        "name": "Elbow out to the side", "unit": "shoulder widths", "views": ("front",),
        "definition": "How far the shooting elbow is outside its shoulder while the ball is lifted. "
                      "Positive = outwards, negative = across the body.",
        "method": "Horizontal elbow-to-shoulder distance divided by shoulder width, set point to release.",
        "joints": "both shoulders, shooting elbow",
        "limits": "Only valid from the front or back; turning the body changes it."},
    "forearm_tilt": {
        "name": "Forearm tilt at the set point", "unit": "deg", "views": ("front",),
        "definition": "Forearm angle from vertical. 0 = vertical, positive = hand further out than the elbow.",
        "method": "Direction from elbow to wrist against the image vertical.",
        "joints": "shooting elbow, wrist, both shoulders", "limits": "A tilted camera adds directly to it."},
    "trunk_lean": {
        "name": "Body lean at release", "unit": "deg", "views": ("front", "side"),
        "definition": "Trunk angle from vertical. From the side: positive = forwards, negative = backwards. "
                      "From the front: positive = towards the shooting arm.",
        "method": "Line from mid-hip to mid-shoulder against the image vertical, 0.1 s around release.",
        "joints": "both shoulders, both hips",
        "limits": "A tilted camera adds directly to it. Only the lean across the picture is visible."},
    "wrist_flexion": {
        "name": "Wrist snap after release", "unit": "deg", "views": ("side",),
        "definition": "Largest downward bend of the hand in the 0.35 s after release. Positive = palm bends "
                      "down (follow-through), negative = hand bent back.",
        "method": "Signed angle between forearm and hand, using the direction the player faces.",
        "joints": "shooting elbow, wrist, middle knuckle",
        "limits": "Hand points are the least accurate. Shown for information, not judged."},
    "follow_through": {
        "name": "Follow-through hold", "unit": "s", "views": ANY,
        "definition": "How long the shooting hand stays above head height after the release.",
        "method": "Time until the wrist drops below the nose.", "joints": "shooting wrist, nose",
        "limits": "A cut or the end of the clip can hide it."},
    "knee_asymmetry": {
        "name": "Left/right knee difference at the dip", "unit": "deg", "views": ("front",),
        "definition": "Left knee bend minus right knee bend.", "method": "Difference of the two knee bends.",
        "joints": "both hips, knees, ankles",
        "limits": "From the front, knee bend is under-read; only a large difference means something. Not judged."},
    "launch_angle": {
        "name": "Release angle of the ball", "unit": "deg", "views": ("side",),
        "definition": "Direction of the ball as it leaves the hand, above level, in the picture. Not the entry angle.",
        "method": "Gravity parabola fitted to the ball sightings, read where it leaves the hand.",
        "joints": "none (needs the ball model)",
        "limits": "Needs the optional ball model, a still camera and a side view: at an angle it reads too high. "
                  "Not judged: the best release angle depends on the shooter's height and distance."},
    "entry_angle": {
        "name": "Entry angle into the rim", "unit": "deg", "views": ("side",),
        "definition": "Direction of the ball as it comes down to the rim. Coaching references cite about 45-48 deg.",
        "method": "Not measured: the rim is not detected.",
        "joints": "none", "limits": "Always unavailable."},
    "arc_height": {
        "name": "Shot arc height above the release", "unit": "torso lengths", "views": SIDE_ON,
        "definition": "How far the ball climbs from the release to the top of its arc.",
        "method": "Top of the fitted parabola, only when the ball was seen to reach it.",
        "joints": "none (needs the ball model)",
        "limits": "Body-relative, not metres. Not judged."},
    "jump_height": {
        "name": "Jump height", "unit": "torso lengths", "views": ANY,
        "definition": "How far the lower foot rises from its standing level.",
        "method": "Lowest ankle against its level before the lift, camera movement removed.",
        "joints": "ankles", "limits": "Body-relative, not centimetres. Needs a nearly still camera."},
    "landing_knee_flexion": {
        "name": "Knee bend on landing", "unit": "deg", "views": SIDE_ON,
        "definition": "Deepest knee bend in the 0.3 s after landing. 0 = straight leg.",
        "method": "As knee bend at the dip.", "joints": "hip, knee, ankle",
        "limits": "Needs a visible landing. Shown for information, not judged."},
}


def camera_view(body, lo, hi):
    """('front'|'oblique'|'side'|None, ratio). Shoulder width against torso length before the lift."""
    k = body.kp[max(0, lo):hi + 1]
    ratio = np.abs(k[:, L_SHO, 0] - k[:, R_SHO, 0]) / body.scale[max(0, lo):hi + 1]
    ratio = ratio[np.isfinite(ratio)]
    if len(ratio) < 3 or not body.torso_seen:
        return None, None
    r = float(np.median(ratio))
    return ("front" if r >= VIEW["front"] else "side" if r <= VIEW["side"] else "oblique"), round(r, 2)


def facing(body, lo, hi):
    """+1 when the player faces the right side of the picture, -1 left, 0 unclear."""
    k, s = body.kp[max(0, lo):hi + 1], body.scale[max(0, lo):hi + 1]
    votes = [(k[:, 0, 0] - (k[:, L_SHO, 0] + k[:, R_SHO, 0]) / 2) / s,       # nose ahead of the shoulders
             (k[:, 17, 0] - k[:, 19, 0]) / s, (k[:, 20, 0] - k[:, 22, 0]) / s]  # big toe ahead of the heel
    med = [np.median(v[np.isfinite(v)]) for v in votes if np.isfinite(v).sum() >= 3]
    signs = [np.sign(m) for m in med if abs(m) > 0.08]
    return int(signs[0]) if signs and len(set(signs)) == 1 else 0


def _result(mid, value=None, reason="", coverage=0.0, frame=None):
    ok = value is not None and np.isfinite(value)
    digits = 0 if METRICS[mid]["unit"] == "deg" else 2
    return {"id": mid, "name": METRICS[mid]["name"], "unit": METRICS[mid]["unit"],
            "value": (int(round(value)) if digits == 0 else round(float(value), digits)) if ok else None,
            "status": "measured" if ok else "not_measured", "reason": "" if ok else reason,
            "coverage": round(float(coverage), 2), "frame": frame if ok else None}


class ShotMeasurer:
    """Measures one finished shot (see shots.finish). Frames in the shot are clip frames."""

    def __init__(self, body, shot, arm):
        self.b, self.shot, self.arm = body, shot, arm
        f = lambda e: None if shot["events"][e]["frame"] is None else shot["events"][e]["frame"] - body.start
        self.dip, self.set, self.rel, self.land = f("dip"), f("set_point"), f("release"), f("landing")
        bend = shot["deepest_bend_frame"]       # the dip, or the deepest point when there is no dip
        self.bend = None if bend is None else bend - body.start
        self.end = min(body.n - 1, shot["end_frame"] - body.start)
        self.lo = max(0, shot["start_frame"] - body.start)
        up_to = self.set if self.set is not None else self.rel
        self.view, self.view_ratio = camera_view(body, up_to - int(0.6 * body.fps), up_to)
        self.facing = facing(body, self.lo, self.end) if self.view != "front" else 0
        self.release_ok = shot["events"]["release"]["status"] == "estimated"

    def _need(self, mid):
        """Reason why this metric cannot be measured in this shot at all, or None."""
        if self.view is None:
            return "the camera view could not be determined"
        if self.view not in METRICS[mid]["views"]:
            return f"needs a {' or '.join(METRICS[mid]['views'])} view, this shot is filmed from the {self.view}" \
                if self.view != "oblique" else f"needs a {' or '.join(METRICS[mid]['views'])} view, this one is in between"
        return None

    def _window(self, mid, series, joints, lo, hi, fn=np.median):
        """fn over [lo, hi] when enough of the window was clearly seen, else a reason."""
        lo, hi = max(0, lo), min(self.b.n - 1, hi)
        if hi < lo:
            return _result(mid, reason="the moment is outside the clip")
        good = ((self.b.conf[lo:hi + 1][:, joints] >= METRIC_CONF) & self.b.inside[lo:hi + 1][:, joints]).all(axis=1)
        good &= np.isfinite(series[lo:hi + 1])
        cover = good.mean()
        if cover < MIN_WINDOW_COVER:
            return _result(mid, reason="the joints were hidden, blurred or out of the frame", coverage=cover)
        vals = series[lo:hi + 1][good]
        value = float(fn(vals))
        at = lo + np.flatnonzero(good)[int(np.argmin(np.abs(vals - value)))]
        return _result(mid, value, coverage=cover, frame=int(at + self.b.start))

    def _leg(self, lo, hi):
        """The leg the camera sees best."""
        c = self.b.conf[max(0, lo):hi + 1]
        left, right = c[:, [L_HIP, L_KNE, L_ANK]].min(axis=1).mean(), c[:, [R_HIP, R_KNE, R_ANK]].min(axis=1).mean()
        return "L" if left > right else "R"

    def _foreshortened(self, a, b, at):
        """True when segment a-b points towards the camera around frame `at`."""
        n = np.linalg.norm(self.b.kp[self.lo:self.end + 1, a] - self.b.kp[self.lo:self.end + 1, b], axis=1)
        n = n / self.b.scale[self.lo:self.end + 1]
        i = at - self.lo
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            now, usual = np.nanmedian(n[max(0, i - 1):i + 3]), np.nanpercentile(n, 90)
        return not now >= FORESHORTENED * usual

    def measure(self):
        b, k, fps = self.b, self.b.kp, self.b.fps
        out = {}
        t = lambda s: int(round(s * fps))
        arm = self.arm
        sho, elb, wri, hip, hand, other = ((L_SHO, L_ELB, L_WRI, L_HIP, L_HAND_MID, R_SHO) if arm == "L"
                                           else (R_SHO, R_ELB, R_WRI, R_HIP, R_HAND_MID, L_SHO))
        mid_sho, mid_hip = (k[:, L_SHO] + k[:, R_SHO]) / 2, (k[:, L_HIP] + k[:, R_HIP]) / 2

        def put(mid, needs, fn):
            """Run fn unless the view or one of the named preconditions rules it out."""
            reason = self._need(mid)
            for ok, text in needs:
                reason = reason or (None if ok else text)
            out[mid] = _result(mid, reason=reason) if reason else fn()

        has_arm = (arm is not None, "the shooting arm could not be determined")
        has_dip = (self.dip is not None, "no knee dip was identified")
        has_set = (self.set is not None, "no set point was identified")
        has_rel = (self.release_ok, "the release moment is uncertain")
        faces = (self.facing != 0, "it is unclear which way the player faces")

        legs = {"L": (L_SHO, L_HIP, L_KNE, L_ANK), "R": (R_SHO, R_HIP, R_KNE, R_ANK)}
        knee = {s: 180 - interior_angle(k[:, j[1]], k[:, j[2]], k[:, j[3]]) for s, j in legs.items()}

        def leg_angle(mid, which, at, span, fn):
            leg = self._leg(at - span, at + span)
            j = legs[leg]
            if which == "knee":
                return self._window(mid, knee[leg], list(j[1:]), at - span if mid == "knee_flexion" else at, at + span, fn)
            return self._window(mid, 180 - interior_angle(k[:, j[0]], k[:, j[1]], k[:, j[2]]), list(j[:3]),
                                at - span, at + span, fn)

        has_bend = (self.bend is not None, "the knee bend before the lift was not seen")
        put("knee_flexion", [has_bend], lambda: leg_angle("knee_flexion", "knee", self.bend, 1, np.median))
        put("hip_flexion", [has_bend], lambda: leg_angle("hip_flexion", "hip", self.bend, 1, np.median))
        put("knee_asymmetry", [has_dip], lambda: self._window(
            "knee_asymmetry", knee["L"] - knee["R"], [L_HIP, L_KNE, L_ANK, R_HIP, R_KNE, R_ANK], self.dip - 1, self.dip + 1))
        put("landing_knee_flexion", [(self.land is not None, "no landing was identified")],
            lambda: leg_angle("landing_knee_flexion", "knee", self.land, max(3, t(0.3)), np.max))

        elbow = interior_angle(k[:, sho], k[:, elb], k[:, wri])
        arm_joints = [sho, elb, wri]

        def extension():
            if self._foreshortened(sho, elb, self.rel) or self._foreshortened(elb, wri, self.rel):
                return _result("elbow_extension", reason="the arm points towards the camera")
            return self._window("elbow_extension", elbow, arm_joints, self.rel, self.rel + t(0.15))

        put("elbow_extension", [has_arm, has_rel], extension)
        put("elbow_set", [has_arm, has_set],
            lambda: self._window("elbow_set", elbow, arm_joints, self.set - 1, self.set + 1))
        put("shoulder_elevation", [has_arm, has_rel], lambda: self._window(
            "shoulder_elevation", interior_angle(k[:, hip], k[:, sho], k[:, elb]), [hip, sho, elb], self.rel - 1, self.rel + 2))

        # outwards = away from the other shoulder, whichever way the player faces
        lo_w = max(0, (self.set or self.rel) - t(0.6))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            width = np.nanmedian(np.abs(k[lo_w:self.rel + 1, L_SHO, 0] - k[lo_w:self.rel + 1, R_SHO, 0]))
            out_dir = np.sign(np.nanmedian(k[lo_w:self.rel + 1, sho, 0] - k[lo_w:self.rel + 1, other, 0]))
        put("elbow_flare", [has_arm, has_set, has_rel], lambda: self._window(
            "elbow_flare", (k[:, elb, 0] - k[:, sho, 0]) * out_dir / width, [L_SHO, R_SHO, elb], self.set, self.rel))
        fore = k[:, wri] - k[:, elb]
        put("forearm_tilt", [has_arm, has_set], lambda: self._window(
            "forearm_tilt", np.degrees(np.arctan2(fore[:, 0] * out_dir, -fore[:, 1])), [elb, wri, L_SHO, R_SHO],
            self.set - 1, self.set + 1))

        up = mid_sho - mid_hip
        direction = self.facing if self.view == "side" else out_dir
        put("trunk_lean", [has_rel, faces if self.view == "side" else has_arm], lambda: self._window(
            "trunk_lean", np.degrees(np.arctan2(up[:, 0] * direction, -up[:, 1])), [L_SHO, R_SHO, L_HIP, R_HIP],
            self.rel - t(0.1), self.rel + t(0.1)))

        put("wrist_flexion", [has_arm, has_rel, faces], lambda: self._window(
            "wrist_flexion", self.facing * signed_angle(fore, k[:, hand] - k[:, wri]), [elb, wri, hand],
            self.rel + 1, self.rel + t(0.35), lambda v: np.percentile(v, 90)))

        put("follow_through", [has_arm, has_rel], lambda: self._hold(wri))
        if "ball_launch" in self.shot:      # only when a ball model watched the shot
            angle, rise = self.shot["ball_launch"]
            unseen = "the ball's flight could not be followed from the hand"
            open_flight = (self.shot.get("type") != "layup",
                           "in a layup or dunk the ball meets the board or rim too soon to fit a free flight")
            put("launch_angle", [open_flight, (angle is not None, unseen)],
                lambda: _result("launch_angle", angle, coverage=1.0))
            put("arc_height", [open_flight, (rise is not None, unseen if angle is None else "the top of the arc was not seen")],
                lambda: _result("arc_height", rise, coverage=1.0))
            out["entry_angle"] = _result("entry_angle", reason="the rim is not detected")
        jump = self.shot["jump_height"]
        put("jump_height", [(jump is not None, self.shot["events"]["landing"]["note"] or "no jump was measured")],
            lambda: _result("jump_height", jump, coverage=1.0, frame=self.rel + b.start))
        return out

    def _hold(self, wri):
        b = self.b
        above = b.kp[:, 0, 1] - b.kp[:, wri, 1]
        limit = min(b.n - 1, self.rel + int(SHOT["follow_max_s"] * b.fps))
        seg = above[self.rel:limit + 1]
        if np.isfinite(seg).mean() < MIN_WINDOW_COVER:
            return _result("follow_through", reason="the hand or the head is not visible after the release")
        down = np.flatnonzero(np.nan_to_num(seg, nan=1) < 0)
        seconds = (down[0] if len(down) else len(seg) - 1) / b.fps
        if not len(down) and seconds < SHOT["follow_max_s"] - 0.1:
            full = seconds
            if full < 0.5:      # the clip ends too early to call the hold short
                return _result("follow_through", reason="the clip ends or cuts right after the release")
        return _result("follow_through", seconds, coverage=np.isfinite(seg).mean(),
                       frame=int(self.rel + b.start + (down[0] if len(down) else len(seg) - 1) // 2))
