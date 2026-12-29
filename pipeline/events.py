"""Video side of the event analyses (analysis/events.py): tracking, ball crops, video and report.

Pass 1  detect and track everybody (shared with basketball: pipeline/basketball.track_clip)
        then the event analysis of the chosen mode
Pass 2  re-read the video, write the annotated video and one image per event
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from analysis.events import analyse as analyse_events
from analysis.metrics import CSV_JOINTS, frame_metrics, joints_ok, shot_metrics
from pipeline.annotate import C_LOCK, C_OTHER, banner, draw_locked, hud, label, people_sheet, skeleton
from pipeline.ball import BallDetector, model_path
from pipeline.basketball import track_clip
from pipeline.pose_rtmw import inference_device
from pipeline.video import VideoOut, read_frames

ANGLES = ("knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "elbow_L", "elbow_R")
CSV_KEYS = ["frame", "seconds", "sport", "locked", "valid", *ANGLES[:5], "event", "phase", *ANGLES[5:]]
SELECTED = ("identified", "manual", "only_person")
MAX_IMAGES = 8
SCHEMA = {"basketball": "basketball-skill-1", "handball": "handball-1", "athletics": "athletics-event-1"}
REF_KEYS = ("number", "kind", "label", "status")


class BallSource:
    """Ball sightings on request. Each request is a crop, so only the wanted places are searched."""

    def __init__(self, src, clip, detector, limit=3000):
        self.src, self.camera, self.n, self.detector, self.left = src, clip["camera"], clip["n"], detector, limit

    def __call__(self, requests):
        """requests: {frame: (x, y, side)} with the camera movement removed; so is the answer."""
        wanted = {f: v for f, v in requests.items() if 0 <= f < self.n}
        out = {}
        if not wanted or self.left <= 0:
            return out
        last = max(wanted)
        for f, frame in enumerate(read_frames(self.src)):
            if f > last or self.left <= 0:
                break
            if f not in wanted:
                continue
            x, y, side = wanted[f]
            cx, cy = x + self.camera[f][0], y + self.camera[f][1]
            x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            crop = frame[y0:int(max(0, cy + side / 2)), x0:int(max(0, cx + side / 2))]
            if min(crop.shape[:2], default=0) < 16:
                continue
            self.left -= 1
            out[f] = [(s, bx + x0 - self.camera[f][0], by + y0 - self.camera[f][1]) for s, bx, by in self.detector(crop)]
        return out


def analyse_event_clip(src, out_dir, model, sport, mode, person="auto", height=None, log=print):
    src, out_dir = Path(src), Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clip = track_clip(src, model, log)
    ball, weights = None, model_path()
    if weights:
        ball = BallSource(src, clip, BallDetector(weights, inference_device(model)))
    res = analyse_events(clip, sport, mode, person, height, ball)
    n, fps, pick = clip["n"], clip["fps"], res["pick"]
    poses = pick.poses if pick else {}
    log(f"tracked {n} frames, target present in {len(poses)}, lost in {n - len(poses)}")
    log(f"athlete: {res['status']}. {res['reason']}")
    for e in res["events"]:
        log(f"{e['number']}. {e['label']}, {e['status']}, {e['seconds']} s")

    table = _frame_table(poses, res, clip)
    images, codec = _render(src, out_dir, clip, res, poses, table)
    _write_csv(out_dir, sport, n, fps, poses, table)
    review = _review(src, sport, mode, clip, res, poses, table, images, bool(ball), height)
    review["inference_device"] = inference_device(model)
    review["seconds"] = {"total": round(time.time() - t0, 1)}
    (out_dir / "review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    log(f"{n} frames in {time.time() - t0:.1f} s on {review['inference_device']}")
    return {"frames": n, "locked": len(poses), "review": review, "codec": codec}


def _frame_table(poses, res, clip):
    table = {}
    for f, (kp, sc) in poses.items():
        m = frame_metrics(kp.astype(float))
        m.update({f"elbow_{s}": shot_metrics(kp.astype(float), s)["elbow_angle"] for s in "LR"})
        ok = {key: joints_ok(kp, sc, CSV_JOINTS[key], clip["w"], clip["h"]) for key in ANGLES}
        inside = [e for e in res["events"] if e["start_frame"] <= f <= e["end_frame"]]
        e = min(inside, key=lambda e: abs(e["key_frame"] - f), default=None)
        phase = next((p["name"] for p in e["phases"] if p["start_frame"] <= f <= p["end_frame"]), "") if e else ""
        # the far leg is often hidden from the side: one complete leg is enough
        valid = ok["trunk_lean"] and ((ok["knee_L"] and ok["hip_L"]) or (ok["knee_R"] and ok["hip_R"]))
        table[f] = {"valid": valid, "event": e, "phase": phase, "values": {key: m[key] for key in ANGLES if ok[key]}}
    return table


def _write_csv(out_dir, sport, n, fps, poses, table):
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_KEYS)
        wr.writeheader()
        for i in range(n):
            row = {"frame": i, "seconds": round(i / fps, 3), "sport": sport, "locked": int(i in poses), "valid": 0}
            if i in table:
                r = table[i]
                row.update(valid=int(r["valid"]), event=f"{r['event']['kind']} {r['event']['number']}" if r["event"] else "",
                           phase=r["phase"], **{k: round(v, 2) for k, v in r["values"].items()})
            wr.writerow(row)


def _render(src, out_dir, clip, res, poses, table):
    """Annotated video, the people sheet and one image per event. Returns ({number: file}, codec)."""
    fps, n, pick = clip["fps"], clip["n"], res["pick"]
    others = {}
    for t in clip["tracks"]:
        if pick is None or t.id != pick.track.id:
            for f, v in t.poses.items():
                others.setdefault(f, []).append(v)
    portraits = {}
    for p in res["people"][:8]:
        best = max(p.poses, key=lambda f: float(p.poses[f][1][:17].mean()))
        portraits.setdefault(best, []).append(p)
    keys = {e["key_frame"]: e for e in res["events"][:MAX_IMAGES]}
    crops, images = [], {}
    out = VideoOut(out_dir / "annotated.mp4", clip["w"], clip["h"], fps)
    for i, frame in enumerate(read_frames(src)):
        if i >= n:
            break
        for p in portraits.get(i, []):
            x0, y0, x1, y1 = (int(max(0, v)) for v in p.track.boxes[i])
            crops.append((p.number, frame[y0:y1, x0:x1].copy()))
        kp, sc = poses.get(i, (None, None))
        row = table.get(i)
        if i in keys and kp is not None:
            e = keys[i]
            img = frame.copy()
            skeleton(img, kp, sc, thick=max(2, img.shape[0] // 260))
            banner(img, f"{e['number']}. {e['label']}, {i / fps:.1f} s ({e['status']})")
            images[e["number"]] = f"event_{e['number']}.jpg"
            cv2.imwrite(str(out_dir / "frames" / images[e["number"]]), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        for k, s in others.get(i, []):
            skeleton(frame, k, s, color=C_OTHER, thick=1, joints=False)
        lines = [f"{res['label']}   {i / fps:.1f} s   frame {i}"]
        if kp is not None:
            ok = sc[:17] >= 0.3
            box = [*kp[:17][ok].min(axis=0), *kp[:17][ok].max(axis=0)] if ok.any() else None
            draw_locked(frame, kp, sc, box, "ATHLETE")
            if row and row["event"]:
                lines.append(f"{row['event']['number']}. {row['event']['label']}")
                lines.append(f"Phase: {row['phase'] or '-'}")
        hud(frame, lines)
        H = frame.shape[0]
        if res["status"] not in SELECTED:
            label(frame, "NO ATHLETE SELECTED - nothing is measured", (12, H - 24), bg=(0, 0, 150))
        elif kp is None:
            label(frame, "ATHLETE NOT VISIBLE", (12, H - 24), bg=(0, 0, 150))
        elif any(0 <= i - e["key_frame"] < 0.4 * fps and "arm" in e for e in res["events"]):
            label(frame, "RELEASE (estimated)", (12, H - 24), bg=C_LOCK, fg=(0, 0, 0))
        out.write(frame)
    out.close()
    if crops:
        cv2.imwrite(str(out_dir / "frames" / "people.jpg"), people_sheet(sorted(crops, key=lambda c: c[0])))
    return images, out.codec


def _review(src, sport, mode, clip, res, poses, table, images, ball_checked, height):
    fps, pick = clip["fps"], res["pick"]
    return {
        "schema": SCHEMA[sport], "sport": sport, "mode": mode, "label": res["label"], "clip": src.name,
        "status": res["status"], "result": res["result"],
        "player": {"person": pick.number if pick else None, "reason": res["reason"], "seen_in_frames": len(poses),
                   "coverage": round(len(poses) / clip["n"], 2)},
        "people": [{"number": p.number, "first_seconds": round(p.frames[0] / fps, 1),
                    "last_seconds": round(p.frames[1] / fps, 1)} for p in res["people"][:8]],
        "people_image": "frames/people.jpg" if res["people"] else None,
        "fps": round(fps, 2), "total_frames": clip["n"], "scene_cuts": clip["cuts"],
        "usable_frames": sum(r["valid"] for r in table.values()),
        "athlete_height_cm": height,
        "events": [{**e, "image": f"frames/{images[e['number']]}" if e["number"] in images else None} for e in res["events"]],
        "summary": res["summary"], "video_quality": res["findings"], "conclusion": res["conclusion"],
        "ball_checked": ball_checked, "supported": res["supported"], "unsupported": res["unsupported"],
        "disclaimer": "Experimental 2D video measurements, not medical or scientific standards, not validated on "
                      "labelled footage. Releases and take-offs are estimates. Angles are angles in the picture.",
    }
