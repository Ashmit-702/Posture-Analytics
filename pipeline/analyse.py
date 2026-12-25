"""Entry point for one clip.

review=True   basketball: shooter, shots, phases, measurements, form rules (pipeline/basketball.py)
review=False  other sports: follow one person and record joint angles, no form rules
"""
import csv
import time
from pathlib import Path

import cv2

from analysis.metrics import CSV_JOINTS, frame_metrics, is_valid, joints_ok, shot_metrics, shooting_arm
from pipeline.annotate import render_frame
from pipeline.basketball import analyse_basketball
from pipeline.person_lock import PersonLock
from pipeline.pose_rtmw import build_model, detect_people

PROGRESS_EVERY = 30


def analyse(src, out_dir, device="cuda", person="auto", review=False, log=print, arm="auto", profile="auto", model=None):
    """Pass an already loaded `model` to skip loading it again."""
    if model is None:
        model = build_model(device=device)
    if review:
        return analyse_basketball(src, out_dir, model, person=person, arm=arm, profile=profile, log=log)
    return _track_only(Path(src), Path(out_dir), model, person, log)


def _track_only(src, out_dir, model, person, log):
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # ---- pass 1: detect, lock, track ----
    lock = PersonLock(w, h, person)
    info = []  # per frame: {"kp", "sc", "others"}; kp None when the target is lost
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        kps, scs = detect_people(model, fr)
        idx = len(info)
        i = lock.update(idx, kps, scs)
        others = ([k for j, k in enumerate(kps) if j != i], [s for j, s in enumerate(scs) if j != i])
        info.append({"kp": None if i is None else kps[i], "sc": None if i is None else scs[i], "others": others})
        if (idx + 1) % PROGRESS_EVERY == 0 or idx + 1 == total:
            log(f"processed frame {idx + 1}/{total or '?'}")
    cap.release()
    n = len(info)
    locked = [i for i, r in enumerate(info) if r["kp"] is not None]
    log(f"tracked {n} frames, target present in {len(locked)}, lost in {n - len(locked)}")
    if locked:
        log(f"locked onto person (rule: {person}) first seen at frame {lock.lock_frame}")
    else:
        log(f"no person lock (requested: {person}) - nothing to measure")

    side = shooting_arm([info[i]["kp"] for i in locked]) if locked else None
    valid = {i: is_valid(info[i]["kp"], info[i]["sc"], side, w, h) for i in locked}
    metrics = {i: {**frame_metrics(info[i]["kp"]), **shot_metrics(info[i]["kp"], side)} for i in locked}
    log(f"{sum(valid.values())}/{len(locked)} locked frames pass confidence/in-frame check")

    # ---- pass 2: annotated video ----
    vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap = cv2.VideoCapture(str(src))
    for idx, r in enumerate(info):
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(render_frame(fr, r["kp"], r["sc"], r["others"], idx, fps, metrics.get(idx), side))
    cap.release()
    vw.release()

    _write_csv(out_dir, info, metrics, valid, w, h)
    log(f"{n} frames in {time.time() - t0:.1f} s")
    return {"frames": n, "locked": len(locked), "review": None, "codec": "mp4v"}


def _write_csv(out_dir, info, metrics, valid, w, h):
    keys = ["frame", "locked", "valid", "knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "wrist_L", "wrist_R"]
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for i, r in enumerate(info):
            row = {"frame": i, "locked": int(r["kp"] is not None), "valid": int(valid.get(i, False))}
            if i in metrics:  # a value is left blank when its own joints are unreliable
                row.update({k: round(metrics[i][k], 2) for k in keys[3:]
                            if joints_ok(r["kp"], r["sc"], CSV_JOINTS[k], w, h)})
            wr.writerow(row)
