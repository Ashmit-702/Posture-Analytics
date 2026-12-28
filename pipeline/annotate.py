"""Drawing for the annotated video and the correction frames.

Colours (BGR): locked person skeleton by body part, others dimmed grey,
red = the actual posture that needs work, green dashed = the target limit.
"""
import math

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
C_ARM = (40, 150, 255)     # orange
C_TORSO = (90, 220, 90)    # green
C_LEG = (255, 170, 60)     # blue
C_HEAD = (200, 200, 200)
C_OTHER = (150, 150, 150)
C_LOCK = (0, 230, 255)     # yellow
C_ACTUAL = (60, 60, 255)   # red
C_TARGET = (80, 255, 80)   # green
C_TEXT = (255, 255, 255)
C_PANEL = (20, 20, 20)

SEGMENTS = [
    (5, 7, C_ARM), (7, 9, C_ARM), (6, 8, C_ARM), (8, 10, C_ARM),
    (5, 6, C_TORSO), (5, 11, C_TORSO), (6, 12, C_TORSO), (11, 12, C_TORSO),
    (11, 13, C_LEG), (13, 15, C_LEG), (12, 14, C_LEG), (14, 16, C_LEG),
    (0, 5, C_HEAD), (0, 6, C_HEAD),
]
THR = 0.3


def _scale(h):
    return max(0.4, h / 1000.0)


def skeleton(img, kp, sc, color=None, thick=None, joints=True):
    h = img.shape[0]
    t = thick or max(2, int(h / 220))
    for a, b, c in SEGMENTS:
        if sc[a] >= THR and sc[b] >= THR:
            cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]),
                     color or c, t, cv2.LINE_AA)
    if joints:
        for j in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
            if sc[j] >= THR:
                p = tuple(int(v) for v in kp[j])
                cv2.circle(img, p, t + 2, (30, 30, 30), -1, cv2.LINE_AA)
                cv2.circle(img, p, t, C_TEXT, -1, cv2.LINE_AA)


def label(img, text, org, bg=C_PANEL, fg=C_TEXT):
    s = _scale(img.shape[0])
    H, W = img.shape[:2]
    (tw, th), base = cv2.getTextSize(text, FONT, s, 1)
    # keep the whole label inside the frame
    x = min(max(4, int(org[0])), W - tw - 8)
    y = min(max(th + 8, int(org[1])), H - base - 6)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + base + 2), bg, -1)
    cv2.putText(img, text, (x, y), FONT, s, fg, 1, cv2.LINE_AA)


def dashed(img, p, q, color, thick=2, dash=10):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = int(np.linalg.norm(q - p) // dash) or 1
    for i in range(0, n, 2):
        a = p + (q - p) * (i / n)
        b = p + (q - p) * (min(i + 1, n) / n)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, thick, cv2.LINE_AA)


def angle_arc(img, v, a, c, color, radius=None, thick=2):
    """Draw the smaller arc at vertex v between rays v->a and v->c."""
    v = np.asarray(v, float)
    r = radius or max(18, int(np.linalg.norm(np.asarray(a) - v) * 0.22))
    t1 = math.degrees(math.atan2(a[1] - v[1], a[0] - v[0]))
    t2 = math.degrees(math.atan2(c[1] - v[1], c[0] - v[0]))
    sweep = (t2 - t1 + 180) % 360 - 180
    start = t1 if sweep >= 0 else t1 + sweep
    cv2.ellipse(img, tuple(int(x) for x in v), (r, r), 0, start, start + abs(sweep),
                color, thick, cv2.LINE_AA)


def banner(img, top, bottom=None, color=C_PANEL):
    """Full-width strips for the gallery frames: a title on top, the correction at the bottom."""
    H, W = img.shape[:2]
    s = _scale(H) * 0.95
    max_w = W - 20

    def wrap(text):
        lines, cur = [], ""
        for word in text.split():
            trial = f"{cur} {word}".strip()
            if cv2.getTextSize(trial, FONT, s, 1)[0][0] <= max_w:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    for text, where in ((top, "top"), (bottom, "bottom")):
        if not text:
            continue
        lines = wrap(text)
        lh = int(cv2.getTextSize("Ag", FONT, s, 1)[0][1] * 1.6) + 4
        bh = lh * len(lines) + 10
        y = 0 if where == "top" else H - bh
        overlay = img.copy()
        cv2.rectangle(overlay, (0, y), (W, y + bh), color, -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        for i, line in enumerate(lines):
            cv2.putText(img, line, (10, y + lh * (i + 1) - 2), FONT, s, C_TEXT, 1, cv2.LINE_AA)


def dim_others(img, kps, scs):
    for k, s in zip(kps, scs):
        skeleton(img, k, s, color=C_OTHER, thick=1, joints=False)


def draw_locked(img, kp, sc, box=None, title=None):
    s = _scale(img.shape[0])
    skeleton(img, kp, sc)
    if box is not None:
        x0, y0, x1, y1 = (int(v) for v in box)
        cv2.rectangle(img, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), C_LOCK, 2, cv2.LINE_AA)
        label(img, title or "LOCKED", (x0 - 6, y1 + 30), bg=C_LOCK, fg=(0, 0, 0))


def hud(img, lines, top_left=(12, 12)):
    s = _scale(img.shape[0])
    x, y = top_left
    widths, lh = [], int(28 * s * 1.6)
    for t in lines:
        (tw, _), _ = cv2.getTextSize(t, FONT, s, 1)
        widths.append(tw)
    pw = max(widths) + 20 if widths else 0
    ph = lh * len(lines) + 12
    roi = img[y:y + ph + 1, x:x + pw + 1]
    roi[:] = cv2.addWeighted(np.full_like(roi, C_PANEL), 0.6, roi, 0.4, 0)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x + 10, y + 8 + lh * (i + 1) - 8), FONT, s, C_TEXT, 1, cv2.LINE_AA)


def render_frame(img, kp, sc, others, idx, fps, m, side):
    """Annotated frame for the review video. kp=None when the target is lost."""
    if others:
        dim_others(img, others[0], others[1])
    if kp is None:
        hud(img, [f"Frame {idx}  ({idx / fps:.1f} s)", "TARGET LOST - waiting to re-lock"])
        cv2.rectangle(img, (0, img.shape[0] - 40), (img.shape[1], img.shape[0]), (0, 0, 180), -1)
        return img
    valid = sc >= THR
    if not valid.any():
        hud(img, [f"Frame {idx}  ({idx / fps:.1f} s)", "LOW CONFIDENCE - pose not detected"])
        return img
    box = [kp[valid, 0].min(), kp[valid, 1].min(), kp[valid, 0].max(), kp[valid, 1].max()]
    draw_locked(img, kp, sc, box, "LOCKED TARGET")
    if side:
        sho, elb, wri, hip, kne, ank = (5, 7, 9, 11, 13, 15) if side == "L" else (6, 8, 10, 12, 14, 16)
        if sc[sho] >= THR and sc[elb] >= THR and sc[wri] >= THR:
            angle_arc(img, kp[elb], kp[sho], kp[wri], C_ACTUAL, thick=3)
            label(img, f"elbow {m['elbow_angle']:.0f}", kp[elb] + [12, -12])
        if sc[hip] >= THR and sc[kne] >= THR and sc[ank] >= THR:
            angle_arc(img, kp[kne], kp[hip], kp[ank], C_ACTUAL, thick=3)
            label(img, f"knee {m['knee_flex']:.0f}", kp[kne] + [12, -12])
    lines = [f"Frame {idx}  ({idx / fps:.1f} s)"]
    if m:
        if side:
            lines.append(f"Shooting arm: {'right' if side == 'R' else 'left'}")
            lines.append(f"Elbow {m['elbow_angle']:.0f} deg   Wrist {m['wrist_flex']:.0f} deg")
            lines.append(f"Knee bend {m['knee_flex']:.0f} deg")
        if not side and "knee_L" in m:
            lines.append(f"Knee angle L {m['knee_L']:.0f}   R {m['knee_R']:.0f} deg")
        lines.append(f"Body lean {m['trunk_lean']:.0f} deg")
    hud(img, lines)
    return img


PHASE_COLOURS = {
    "preparation": (160, 160, 160), "loading": (60, 180, 255), "upward motion": (80, 220, 220),
    "set to release": (80, 200, 80), "follow-through": (230, 160, 60), "landing": (200, 110, 200),
}


def timeline(img, shots, idx, n):
    """Thin bar at the bottom: every shot with its phases, release marks and a cursor."""
    H, W = img.shape[:2]
    h = max(6, H // 90)
    y = H - h
    cv2.rectangle(img, (0, y), (W, H), (35, 35, 35), -1)
    x = lambda f: int(f * W / max(n - 1, 1))
    for s in shots:
        for name, a, b in s["phases"]:
            c = PHASE_COLOURS[name] if s["status"] == "detected" else (110, 110, 110)
            cv2.rectangle(img, (x(a), y), (max(x(b), x(a) + 1), H), c, -1)
        rel = s["events"]["release"]
        if rel["frame"] is not None:
            cv2.line(img, (x(rel["frame"]), y - h // 2), (x(rel["frame"]), H), C_ACTUAL, 2)
    cv2.line(img, (x(idx), y - h // 2), (x(idx), H), C_TEXT, 2)


def render_shooter(img, view):
    """One annotated frame of the basketball video.

    view: kp, sc (None when the shooter is not seen), others [(kp, sc)], lines (HUD text),
    marks [(joint, text)], event (text or None), warn (text or None), shots, idx, n, title.
    """
    for k, s in view["others"]:
        skeleton(img, k, s, color=C_OTHER, thick=1, joints=False)
    if view["kp"] is not None:
        kp, sc = view["kp"], view["sc"]
        ok = sc[:17] >= THR
        box = [*kp[:17][ok].min(axis=0), *kp[:17][ok].max(axis=0)] if ok.any() else None
        draw_locked(img, kp, sc, box, view["title"])
        for joint, text in view["marks"]:
            label(img, text, kp[joint] + [12, -12])
    hud(img, view["lines"])
    H = img.shape[0]
    if view["event"]:
        s = _scale(H)       # right below the HUD, which has three lines at most
        label(img, view["event"], (16, 24 + 3 * int(28 * s * 1.6) + int(48 * s)), bg=C_LOCK, fg=(0, 0, 0))
    if view["warn"]:
        label(img, view["warn"], (12, H - max(6, H // 90) - 16), bg=(0, 0, 150))
    timeline(img, view["shots"], view["idx"], view["n"])
    return img


def draw_evidence(img, kp, sc, side, rule_id, text, issue):
    """Gallery frame: the measured posture, red for an issue, green when no issue was found."""
    sho, elb, wri, hip, kne, ank = (5, 7, 9, 11, 13, 15) if side == "L" else (6, 8, 10, 12, 14, 16)
    c = C_ACTUAL if issue else C_TARGET
    bg = C_ACTUAL if issue else (20, 90, 20)
    skeleton(img, kp, sc, thick=max(2, img.shape[0] // 260))
    if rule_id == "arm_extension":
        angle_arc(img, kp[elb], kp[sho], kp[wri], c, thick=3)
        label(img, text, kp[elb] + [14, -14], bg=bg)
    elif rule_id == "knee_bend":
        if sc[[11, 13, 15]].min() > sc[[12, 14, 16]].min():     # the leg the camera sees best
            hip, kne, ank = 11, 13, 15
        else:
            hip, kne, ank = 12, 14, 16
        angle_arc(img, kp[kne], kp[hip], kp[ank], c, thick=3)
        label(img, text, kp[kne] + [16, 0], bg=bg)
    elif rule_id == "elbow_flare":
        span = np.linalg.norm(kp[5] - kp[6])
        dashed(img, kp[sho] - [0, span], kp[sho] + [0, span], C_TARGET, 2)
        cv2.arrowedLine(img, (int(kp[sho][0]), int(kp[elb][1])), tuple(int(x) for x in kp[elb]), c, 3, cv2.LINE_AA, tipLength=0.2)
        label(img, text, kp[elb] + [-10, 40], bg=bg)
    elif rule_id == "trunk_lean":
        hm, sm = (kp[11] + kp[12]) / 2, (kp[5] + kp[6]) / 2
        dashed(img, hm, hm - [0, np.linalg.norm(sm - hm)], C_TARGET, 2)
        cv2.line(img, tuple(int(x) for x in hm), tuple(int(x) for x in sm), c, 4, cv2.LINE_AA)
        label(img, text, hm + [16, -6], bg=bg)
    elif rule_id == "follow_through":
        dashed(img, (kp[wri][0] - 40, kp[0][1]), (kp[wri][0] + 40, kp[0][1]), C_TARGET, 2)
        cv2.circle(img, tuple(int(x) for x in kp[wri]), max(8, img.shape[0] // 70), c, 3, cv2.LINE_AA)
        label(img, text, kp[wri] + [14, -14], bg=bg)
    return img


def people_sheet(crops):
    """Numbered crops of the people who can be selected. crops: [(number, image)]."""
    cells = []
    for number, img in crops:
        cell = np.full((300, 170, 3), 30, np.uint8)
        s = min(170 / img.shape[1], 268 / img.shape[0])
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        cell[32:32 + img.shape[0], (170 - img.shape[1]) // 2:(170 - img.shape[1]) // 2 + img.shape[1]] = img
        cv2.putText(cell, f"Person {number}", (8, 22), FONT, 0.6, C_LOCK, 1, cv2.LINE_AA)
        cells.append(cell)
    return np.hstack(cells)
