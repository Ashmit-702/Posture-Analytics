"""Full analysis of one clip: lock one person, measure every frame, annotate, review.

Pass 1: run RTMW on every frame, follow the locked person (pipeline/person_lock.py),
        compute metrics for usable frames, and apply the form rules to each frame.
Pass 2: re-read the video, write the annotated mp4 and the gallery images:
        wrong-posture frames (with the correction) and correct-posture frames.
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from analysis.metrics import frame_metrics, is_valid, shot_metrics, shooting_arm
from pipeline.annotate import banner, draw_correction, render_frame
from pipeline.form_review import RULE_BY_ID, conclude, evaluate
from pipeline.person_lock import PersonLock
from pipeline.pose_rtmw import build_model

GALLERY = 12        # max wrong-posture frames and max correct-posture frames shown
PROGRESS_EVERY = 30


def _spread(ids, k):
    """Up to k items spread evenly across a sorted list."""
    if len(ids) <= k:
        return list(ids)
    pick = np.linspace(0, len(ids) - 1, k).round().astype(int)
    return [ids[i] for i in sorted(set(pick))]


def analyse(src, out_dir, device="cuda", person="auto", review=False, log=print):
    src, out_dir = Path(src), Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    # ---- pass 1: detect, lock, track, measure every frame ----
    model = build_model(device=device)
    lock = PersonLock(w, h, person)
    info = []  # per frame: {"kp", "sc", "others"}; kp None when the target is lost
    cap = cv2.VideoCapture(str(src))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        kps, scs = model(fr)
        idx = len(info)
        i = lock.update(idx, kps, scs)
        if i is None:
            info.append({"kp": None, "sc": None, "others": (list(kps), list(scs))})
        else:
            others = ([k for j, k in enumerate(kps) if j != i], [s for j, s in enumerate(scs) if j != i])
            info.append({"kp": kps[i], "sc": scs[i], "others": others})
        if (idx + 1) % PROGRESS_EVERY == 0 or idx + 1 == total:
            log(f"processed frame {idx + 1}/{total or '?'}")
    cap.release()
    n = len(info)
    locked = [i for i, r in enumerate(info) if r["kp"] is not None]
    log(f"tracked {n} frames, target present in {len(locked)}, lost in {n - len(locked)}")
    if lock.lock_frame is not None:
        log(f"locked onto person (rule: {person}) first seen at frame {lock.lock_frame}")
    if not locked:
        log(f"no person lock (requested: {person}) - nothing to measure")
        _write_csv(out_dir, info, {}, None)
        return {"frames": n, "locked": 0, "review": None}

    # ---- metrics and rules ----
    seq = [info[i]["kp"] for i in locked]
    side = shooting_arm(seq)
    valid = {i: is_valid(info[i]["kp"], info[i]["sc"], side, w, h) for i in locked}
    usable = [i for i in locked if valid[i]]
    metrics = {i: {**frame_metrics(info[i]["kp"]), **shot_metrics(info[i]["kp"], side)} for i in locked}
    log(f"shooting arm: {side}; {len(usable)}/{len(locked)} locked frames pass confidence/in-frame check")
    release = min(usable, key=lambda i: metrics[i]["wrist_y"]) if usable else None
    low_knee = min(usable, key=lambda i: metrics[i]["knee_flex"]) if usable else None
    if len(usable) < 10:
        log("  too few valid frames (legs/wrist cropped or low confidence) - no shot metrics")
        issues, hits = [], {}
    else:
        issues, hits = evaluate(metrics, usable, release, low_knee)
        log(f"  release frame ~{release}")
        for key in ("elbow_angle", "forearm_elev", "knee_flex", "elbow_flare", "wrist_flex", "wrist_y"):
            log(f"  at release {key}: {metrics[release][key]:.1f}")
        log(f"  min knee_flex (dip): {metrics[low_knee]['knee_flex']:.0f}")

    # ---- gallery selection ----
    wrong_ids = _spread(sorted(hits), GALLERY)
    correct_ids = _spread([i for i in usable if i not in hits], GALLERY)
    gallery = {i: "wrong" for i in wrong_ids}
    gallery.update({i: "correct" for i in correct_ids})

    # ---- pass 2: annotated video + gallery images ----
    vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap = cv2.VideoCapture(str(src))
    titles = {i["id"]: i["title"] for i in issues}
    files = {}
    for idx in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        r = info[idx]
        m = metrics.get(idx) if r["kp"] is not None else None
        vw.write(render_frame(fr.copy(), r["kp"], r["sc"], r["others"], idx, fps, m, side))
        kind = gallery.get(idx)
        if kind == "wrong":
            img = fr.copy()
            for rid in hits[idx]:
                draw_correction(img, r["kp"], r["sc"], side, rid, m)
            top = f"Frame {idx} ({idx / fps:.1f} s): WRONG - " + "; ".join(titles[rid] for rid in hits[idx])
            bottom = "Correction: " + " ".join(RULE_BY_ID[rid]["short"] for rid in hits[idx])
            banner(img, top, bottom, color=(20, 20, 150))
        elif kind == "correct":
            img = fr.copy()
            if r["kp"] is not None:
                draw_correct_ok(img, r["kp"], r["sc"], side, m)
            top = f"Frame {idx} ({idx / fps:.1f} s): CORRECT - no fault flagged for the checks that apply here"
            banner(img, top, "Good posture here. Keep this.", color=(20, 90, 20))
        else:
            continue
        name = f"{kind}_{idx}.jpg"
        cv2.imwrite(str(out_dir / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        files[idx] = name
    cap.release()
    vw.release()

    _write_csv(out_dir, info, metrics, side)
    summary = None
    if review:
        summary = _review_summary(src, out_dir, fps, n, usable, release, metrics, issues, hits,
                                  wrong_ids, correct_ids, files, side)
        (out_dir / "review.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"{n} frames in {time.time() - t0:.1f} s")
    return {"frames": n, "locked": len(locked), "review": summary}


def draw_correct_ok(img, kp, sc, side, m):
    """Correct-posture gallery frame: skeleton plus the measured values in green."""
    from pipeline.annotate import C_TARGET, angle_arc, label, skeleton
    skeleton(img, kp, sc, color=C_TARGET)
    sho, elb, wri = (5, 7, 9) if side == "L" else (6, 8, 10)
    if sc[sho] >= 0.3 and sc[elb] >= 0.3 and sc[wri] >= 0.3:
        angle_arc(img, kp[elb], kp[sho], kp[wri], C_TARGET, thick=3)
        label(img, f"elbow {m['elbow_angle']:.0f} deg", kp[elb] + [12, -12], bg=(20, 90, 20))


def _write_csv(out_dir, info, metrics, side):
    keys = ["frame", "locked", "valid", "knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "wrist_L", "wrist_R"]
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for i, r in enumerate(info):
            row = {"frame": i, "locked": int(r["kp"] is not None), "valid": int(i in metrics)}
            if i in metrics:
                row.update({k: round(metrics[i][k], 2) for k in keys[3:]})
            wr.writerow(row)


def _review_summary(src, out_dir, fps, n, usable, release, metrics, issues, hits,
                    wrong_ids, correct_ids, files, side):
    flagged = set(hits)
    rel = None
    if release is not None:
        rel = {"frame": release, "seconds": round(release / fps, 1),
               "elbow_angle": round(metrics[release]["elbow_angle"]),
               "wrist_flex": round(metrics[release]["wrist_flex"]),
               "trunk_lean": round(metrics[release]["trunk_lean"])}

    wrong = []
    for i in wrong_ids:
        if i in files:
            probs = []
            for rid in hits[i]:
                rule = RULE_BY_ID[rid]
                probs.append({"id": rid, "title": rule["title"], "measured": rule["measure"](metrics[i][rule["metric"]]),
                              "target": rule["target"], "correction": rule["short"], "fix": rule["fix"]})
            wrong.append({"frame": i, "seconds": round(i / fps, 1), "image": f"frames/{files[i]}", "problems": probs})
    correct = [{"frame": i, "seconds": round(i / fps, 1), "image": f"frames/{files[i]}"}
               for i in correct_ids if i in files]

    issues_out = []
    for issue in issues:
        shown = [{"frame": w["frame"], "seconds": w["seconds"], "image": w["image"]}
                 for w in wrong if any(p["id"] == issue["id"] for p in w["problems"])][:3]
        d = {k: v for k, v in issue.items() if k != "frame_ids"}
        d["frames"] = shown
        issues_out.append(d)

    return {
        "clip": Path(src).name,
        "shooting_arm": "right" if side == "R" else "left",
        "total_frames": n,
        "usable_frames": len(usable),
        "flagged_frames": len(flagged),
        "release": rel,
        "issues": issues_out,
        "wrong_frames": wrong,
        "correct_frames": correct,
        "conclusion": conclude(len(usable) if len(usable) >= 10 else 0, len(flagged), issues),
        "disclaimer": "Simple coaching guidelines, not medical or scientific standards. Check with a coach.",
    }
