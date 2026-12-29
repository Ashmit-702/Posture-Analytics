"""Football analysis of one clip.

Pass 1  detect and track everybody (shared with basketball: pipeline/basketball.track_clip)
        then: who kicks or runs, phases and measurements (analysis/football.py)
Pass 2  re-read the video, write the annotated video and one image per kick

No basketball shot detection or form rule is used here.
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from analysis.football import SELECTED, SUPPORTED, UNSUPPORTED, analyse_people
from analysis.metrics import CSV_JOINTS, frame_metrics, joints_ok
from pipeline.annotate import C_LOCK, C_OTHER, C_TARGET, C_TEXT, banner, draw_locked, hud, label, people_sheet, skeleton
from pipeline.ball import BallDetector, check_kicks, find_takeoffs, model_path
from pipeline.basketball import track_clip
from pipeline.pose_rtmw import inference_device
from pipeline.video import VideoOut, read_frames

ANGLES = ("knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean")
CSV_KEYS = ["frame", "seconds", "sport", "locked", "valid", *ANGLES, "event", "phase"]
TITLES = {"identified": "PLAYER", "manual": "SELECTED PERSON", "only_person": "ONLY PERSON"}


def analyse_football(src, out_dir, model, person="auto", log=print):
    src, out_dir = Path(src), Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clip = track_clip(src, model, log)
    ball_check, weights = None, model_path()
    if weights:
        detector = BallDetector(weights, inference_device(model))
        def ball_check(players):
            check_kicks(src, clip, players, detector, log)
            find_takeoffs(src, clip, players, detector, log)
    res = analyse_people(clip, person, ball_check)
    n, fps, pick = clip["n"], clip["fps"], res["pick"]
    poses = pick.track.poses if pick else {}
    log(f"tracked {n} frames, target present in {len(poses)}, lost in {n - len(poses)}")
    log(f"player: {res['status']}. {res['reason']}")
    for k in res["kicks"]:
        log(f"kick {k['number']}: {k['kicking_leg']} leg, {k['status']}, strike ~{k['strike_seconds']} s (estimated)")

    table = _frame_table(poses, res, clip)
    images, codec = _render(src, out_dir, clip, res, poses, table)
    _write_csv(out_dir, n, fps, poses, table)
    review = _review(src, clip, res, poses, table, images)
    review["inference_device"] = inference_device(model)
    review["seconds"] = {"total": round(time.time() - t0, 1)}
    (out_dir / "review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    log(f"{n} frames in {time.time() - t0:.1f} s on {review['inference_device']}")
    return {"frames": n, "locked": len(poses), "review": review, "codec": codec}


def _frame_table(poses, res, clip):
    table = {}
    for f, (kp, sc) in poses.items():
        m = frame_metrics(kp.astype(float))
        ok = {key: joints_ok(kp, sc, CSV_JOINTS[key], clip["w"], clip["h"]) for key in ANGLES}
        event = phase = ""
        kick = next((k for k in res["kicks"] if k["start_frame"] <= f <= k["end_frame"]), None)
        run = res["running"]
        if kick:
            event = f"kick {kick['number']}"
            phase = next((p["name"] for p in kick["phases"] if p["start_frame"] <= f <= p["end_frame"]), "")
        elif run and run["start_frame"] <= f <= run["end_frame"]:
            event = "running"
        # the far leg is often hidden from the side: one complete leg is enough
        valid = ok["trunk_lean"] and ((ok["knee_L"] and ok["hip_L"]) or (ok["knee_R"] and ok["hip_R"]))
        table[f] = {"valid": valid, "event": event, "phase": phase, "kick": kick,
                    "values": {key: m[key] for key in ANGLES if ok[key]}}
    return table


def _write_csv(out_dir, n, fps, poses, table):
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_KEYS)
        wr.writeheader()
        for i in range(n):
            row = {"frame": i, "seconds": round(i / fps, 3), "sport": "football", "locked": int(i in poses), "valid": 0}
            if i in table:
                r = table[i]
                row.update(valid=int(r["valid"]), event=r["event"], phase=r["phase"],
                           **{k: round(v, 2) for k, v in r["values"].items()})
            wr.writerow(row)


def _render(src, out_dir, clip, res, poses, table):
    """Annotated video, the people sheet and one image per kick. Returns ({kick number: file}, codec)."""
    fps, n = clip["fps"], clip["n"]
    pick = res["pick"]
    others = {}
    for t in clip["tracks"]:
        if pick is None or t.id != pick.track.id:
            for f, v in t.poses.items():
                others.setdefault(f, []).append(v)
    portraits = {}
    for p in res["players"][:8]:
        best = max(p.track.poses, key=lambda f: float(p.track.poses[f][1][:17].mean()))
        portraits.setdefault(best, []).append(p)
    strikes = {k["strike_frame"]: k for k in res["kicks"]}
    crops, images = [], {}
    out = VideoOut(out_dir / "annotated.mp4", clip["w"], clip["h"], fps)
    for i, frame in enumerate(read_frames(src)):
        if i >= n:
            break
        for p in portraits.get(i, []):
            x0, y0, x1, y1 = (int(max(0, v)) for v in p.track.boxes[i])
            crops.append((p.number, frame[y0:y1, x0:x1].copy()))
        kp, sc = poses.get(i, (None, None))
        if i in strikes and kp is not None:
            images[strikes[i]["number"]] = _kick_image(out_dir, frame.copy(), i, fps, kp, sc, strikes[i])
        for k, s in others.get(i, []):
            skeleton(frame, k, s, color=C_OTHER, thick=1, joints=False)
        out.write(_annotate(frame, i, fps, res, kp, sc, table.get(i)))
    out.close()
    if crops:
        cv2.imwrite(str(out_dir / "frames" / "people.jpg"), people_sheet(sorted(crops, key=lambda c: c[0])))
    return images, out.codec


def _annotate(img, i, fps, res, kp, sc, row):
    lines = [f"Football   {i / fps:.1f} s   frame {i}"]
    if kp is not None:
        ok = sc[:17] >= 0.3
        box = [*kp[:17][ok].min(axis=0), *kp[:17][ok].max(axis=0)] if ok.any() else None
        draw_locked(img, kp, sc, box, TITLES.get(res["status"], "PLAYER"))
        kick = row["kick"] if row else None
        if kick:
            lines.append(f"Kick {kick['number']}: {kick['kicking_leg']} leg" + ("" if kick["status"] == "detected" else " (uncertain)"))
            lines.append(f"Phase: {row['phase'] or '-'}")
            joint = 13 if kick["kicking_leg"] == "left" else 14
            key = "knee_L" if joint == 13 else "knee_R"
            if kick["kicking_leg"] != "unclear" and key in row["values"]:
                label(img, f"knee bend {180 - row['values'][key]:.0f}", kp[joint] + [12, -12])
        elif row and row["event"]:
            lines.append("Running")
    hud(img, lines)
    H = img.shape[0]
    if res["status"] not in SELECTED:
        label(img, "NO PLAYER SELECTED - nothing is measured", (12, H - 24), bg=(0, 0, 150))
    elif kp is None:
        label(img, "PLAYER NOT VISIBLE", (12, H - 24), bg=(0, 0, 150))
    elif any(0 <= i - k["strike_frame"] < 0.4 * fps for k in res["kicks"]):
        note = "contact not confirmed" if res["ball_checked"] else "ball not tracked"
        label(img, f"STRIKE (estimated, {note})", (12, H - 24), bg=C_LOCK, fg=(0, 0, 0))
    return img


def _kick_image(out_dir, img, i, fps, kp, sc, kick):
    skeleton(img, kp, sc, thick=max(2, img.shape[0] // 260))
    hip, knee, ankle = (11, 13, 15) if kick["kicking_leg"] == "left" else (12, 14, 16)
    if kick["kicking_leg"] != "unclear" and np.min(sc[[hip, knee, ankle]]) >= 0.3:
        for a, b in ((hip, knee), (knee, ankle)):
            cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), C_TARGET, 4, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in kp[ankle]), max(8, img.shape[0] // 70), C_TEXT, 2, cv2.LINE_AA)
    banner(img, f"Kick {kick['number']}, {i / fps:.1f} s: estimated strike, {kick['kicking_leg']} leg")
    name = f"kick_{i}.jpg"
    cv2.imwrite(str(out_dir / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return name


def _review(src, clip, res, poses, table, images):
    """review.json of a football clip. It has its own schema; no basketball field appears in it."""
    fps, pick = clip["fps"], res["pick"]
    return {
        "schema": "football-1", "sport": "football", "clip": src.name,
        "status": res["status"], "result": res["result"],
        "player": {"person": pick.number if pick else None, "reason": res["reason"], "seen_in_frames": len(poses),
                   "coverage": round(len(poses) / clip["n"], 2)},
        "people": [{"number": p.number, "first_seconds": round(p.frames[0] / fps, 1),
                    "last_seconds": round(p.frames[1] / fps, 1), "kick_like_motions": len(p.kicks),
                    "running_steps": p.running["steps"] if p.running else 0} for p in res["players"][:8]],
        "people_image": "frames/people.jpg" if res["players"] else None,
        "fps": round(fps, 2), "total_frames": clip["n"], "scene_cuts": clip["cuts"],
        "usable_frames": sum(r["valid"] for r in table.values()),
        "kicks": [{**k, "image": f"frames/{images[k['number']]}" if k["number"] in images else None} for k in res["kicks"]],
        "running": res["running"],
        "video_quality": res["findings"], "conclusion": res["conclusion"],
        "ball_checked": res["ball_checked"],
        "supported": SUPPORTED + (["whether a ball left the kicking foot (supporting evidence, not confirmed contact)"]
                                  if res["ball_checked"] else []),
        "unsupported": (["confirmed ball contact, ball speed or shot direction"] + UNSUPPORTED[1:]
                        if res["ball_checked"] else UNSUPPORTED),
        "disclaimer": "Experimental 2D video measurements, not medical or scientific standards. A kick strike is an "
                      + ("estimate from leg movement; the ball is only looked for around it. "
                         if res["ball_checked"] else "estimate from leg movement; the ball is not detected. ")
                      + "Angles are angles in the picture.",
    }
