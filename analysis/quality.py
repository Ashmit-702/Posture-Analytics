"""Is this footage good enough, and for which measurements? Also says how to film better."""
import cv2
import numpy as np

from analysis.basketball_config import METRIC_CONF, QUALITY

GROUPS = {
    "shooting arm": {"L": (5, 7, 9), "R": (6, 8, 10)},
    "legs": {"L": (11, 13, 15), "R": (12, 14, 16)},
    "trunk": {"L": (5, 6, 11, 12), "R": (5, 6, 11, 12)},
}


def crop_quality(frame, box):
    """(sharpness, brightness) of a person's box, measured at a fixed 128 px height."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3]))
    if x1 - x0 < 8 or y1 - y0 < 16:
        return None
    crop = frame[y0:y1, x0:x1]
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    grey = cv2.resize(grey, (max(8, int(128 * (x1 - x0) / (y1 - y0))), 128), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_32F).var()), float(grey.mean())


def _finding(level, topic, text, advice):
    return {"level": level, "topic": topic, "text": text, "advice": advice}


def assess(fps, shooter_boxes, crops, shots, bodies, arm, cuts, status):
    """Footage report. shots = finished shots, bodies = the Body of each shot, in order.

    level "blocking": no verdict is possible. "limit": some checks are lost. "note": minor.
    """
    q, out = QUALITY, []
    if fps < q["min_fps"]:
        out.append(_finding("limit", "frame rate", f"{fps:.0f} frames per second is too low to time a shot.",
                            "Record at 60 fps or more."))
    elif fps < q["good_fps"]:
        out.append(_finding("note", "frame rate", f"At {fps:.0f} fps the release is only accurate to about "
                            f"{1000 * max(0.08, 2 / fps):.0f} ms.", "Record at 60 fps or more."))
    if cuts:
        out.append(_finding("limit", "editing", f"The clip has {len(cuts)} scene cut(s). The shooter is matched across "
                            "cuts by clothing colour only.", "Upload one unedited recording."))
    if len(shooter_boxes):
        height = float(np.median([b[3] - b[1] for b in shooter_boxes]))
        if height < q["min_person_px"]:
            out.append(_finding("limit", "distance", f"The shooter is only {height:.0f} pixels tall.",
                                "Move closer or zoom in until the player fills most of the picture height."))
        elif height < q["good_person_px"]:
            out.append(_finding("note", "distance", f"The shooter is {height:.0f} pixels tall; larger is more accurate.",
                                "Move closer, keeping head, hands and feet in the picture."))
    crops = [c for c in crops if c]
    if crops:
        sharp, bright = np.median(np.array(crops), axis=0)
        if sharp < q["blur_low"]:
            out.append(_finding("limit", "sharpness", "The shooter looks blurred.",
                                "Hold the camera still (tripod), add light, or use a faster shutter."))
        if bright < q["dark"] or bright > q["bright"]:
            out.append(_finding("limit", "lighting", f"The shooter is too {'dark' if bright < q['dark'] else 'bright'}.",
                                "Film with the light behind the camera."))

    visible = {}
    for name, sides in GROUPS.items():
        shares = []
        for shot, body in zip(shots, bodies):
            lo, hi = shot["start_frame"] - body.start, shot["end_frame"] - body.start
            conf, inside = body.conf[lo:hi + 1], body.inside[lo:hi + 1]
            # legs: the better one is enough, the far leg is often hidden from the side
            use = [sides[arm]] if name != "legs" and arm else list(sides.values())
            shares.append(max(((conf[:, list(j)] >= METRIC_CONF) & inside[:, list(j)]).all(axis=1).mean() for j in use))
        if shares:
            visible[name] = round(float(np.mean(shares)), 2)
            if visible[name] < q["min_visible"]:
                out.append(_finding("limit", name, f"The {name} can be seen in only {100 * visible[name]:.0f}% of the shot.",
                                    "Keep the whole body in the picture, from the feet to the hands held overhead."))

    views = [s["view"] for s in shots if s.get("view")]
    if views and "side" not in views:
        out.append(_finding("note", "camera angle", "Knee bend, forward lean and wrist snap need a side view.",
                            "Film a second clip from the side, level with the player's chest."))
    if views and "front" not in views:
        out.append(_finding("note", "camera angle", "Elbow alignment and sideways lean need a front view.",
                            "Film a second clip from the front, or from behind the basket."))
    sure = [s for s in shots if s["status"] == "detected"]
    if status in ("identified", "manual", "only_person") and not sure:
        out.append(_finding("blocking", "shots", "No complete shot was found." if not shots else
                            "Only unclear shooting motions were found.",
                            "Start recording before the player bends the knees and stop after the landing."))
    elif len(sure) in (1, 2):
        out.append(_finding("note", "number of shots", f"Only {len(sure)} clear shot(s). One shot can be untypical.",
                            "Record at least 5 shots from the same place."))

    levels = {f["level"] for f in out}
    rating = "unsuitable" if "blocking" in levels or status not in ("identified", "manual", "only_person") else (
        "limited" if "limit" in levels else "good")
    return {"rating": rating, "findings": out, "visible": visible}
