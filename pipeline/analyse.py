"""Entry point for one clip. The sport chooses the analysis, nothing else does.

basketball   shooter, shots, phases, measurements, form rules   (pipeline/basketball.py)
handball     shot, goalkeeper, fast break, defence, passing     (pipeline/events.py)
athletics    follow one person, joint angles; running if seen   (here, pipeline/athletics.py)

A mode other than "auto" (basketball dribbling and defence, athletics jumps and throws) also
runs through pipeline/events.py.

Older callers that pass only review=True/False still work: basketball / athletics.
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from analysis.events import MODES
from analysis.metrics import CSV_JOINTS, frame_metrics, joints_ok
from pipeline import athletics
from pipeline.annotate import render_frame
from pipeline.basketball import analyse_basketball
from pipeline.events import analyse_event_clip
from pipeline.person_lock import PersonLock
from pipeline.pose_rtmw import build_model, inference_device, is_person, poses_for_boxes
from pipeline.tracker import SceneMonitor, Tracker, drop_duplicates, torso_colour
from pipeline.video import constant_rate, video_fps

PROGRESS_EVERY = 30
SPORTS = ("basketball", "athletics", "handball")
ANGLES = ("knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean")
VALID_JOINTS = (5, 6, 11, 12, 13, 14, 15, 16)   # trunk and both legs


def analyse(src, out_dir, device="cuda", person="auto", review=False, log=print, arm="auto", profile="auto", model=None,
            sport=None, mode="auto", height=None):
    """Pass an already loaded `model` to skip loading it again. arm and profile are basketball shooting only.
    height: the athlete's height in cm, for approximate metric values."""
    sport = sport or ("basketball" if review else "athletics")
    if sport not in SPORTS:
        raise ValueError(f"unknown sport: {sport}")
    if mode != "auto" and (sport, mode) not in MODES:
        raise ValueError(f"unknown mode for {sport}: {mode}")
    if model is None:
        model = build_model(device=device)
    (Path(out_dir) / "review.json").unlink(missing_ok=True)    # never serve an earlier run's report
    resampled = constant_rate(src, out_dir)
    if resampled is None:
        return _analyse(src, out_dir, model, sport, person, log, arm, profile, mode, height)
    log("the video has a variable frame rate: analysing a constant-rate copy; frame numbers refer to that copy")
    try:
        result = _analyse(resampled, out_dir, model, sport, person, log, arm, profile, mode, height)
    finally:
        resampled.unlink(missing_ok=True)
    report = Path(out_dir) / "review.json"
    if report.exists():
        review = json.loads(report.read_text(encoding="utf-8"))
        review["clip"] = Path(src).name
        report.write_text(json.dumps(review, indent=2), encoding="utf-8")
        result["review"] = review
    return result


def _analyse(src, out_dir, model, sport, person, log, arm, profile, mode, height):
    if (sport, mode) in MODES:
        return analyse_event_clip(src, out_dir, model, sport, mode, person=person, height=height, log=log)
    if sport == "basketball":
        return analyse_basketball(src, out_dir, model, person=person, arm=arm, profile=profile, log=log)
    return _track_only(Path(src), Path(out_dir), model, person, sport, log, height)


def _track_only(src, out_dir, model, person, sport, log, height=None):
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cap = cv2.VideoCapture(str(src))
    fps = video_fps(src)
    w, h = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # ---- pass 1: detect, lock, track ----
    lock = PersonLock(w, h, person)
    info = []  # per frame: {"kp", "sc", "others"}; kp None when the target is lost
    # everybody is tracked too, so that a runner can be followed instead of the most prominent person
    tracker, monitor = Tracker(fps), SceneMonitor()
    cuts, camera, everyone, pos = [], [], [], np.zeros(2)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx = len(info)
        if monitor.is_cut(fr):
            tracker.cut()
            cuts.append(idx)
        boxes = np.asarray(model.det_model(fr), float).reshape(-1, 4)
        pos = pos + monitor.shift(boxes, w)
        camera.append(pos)
        kps, scs = poses_for_boxes(model, fr, boxes, batch=False)    # one inference per person
        real = is_person(scs)
        kps, scs, boxes = kps[real], scs[real], boxes[real]
        unique = drop_duplicates(boxes) if len(boxes) else []
        tracks = tracker.update(idx, [boxes[j] for j in unique], [torso_colour(fr, boxes[j]) for j in unique])
        for j, track in zip(unique, tracks):
            track.poses[idx] = (np.float32(kps[j]), np.float32(scs[j]))
        everyone.append((kps, scs))
        i = lock.update(idx, kps, scs)
        others = ([k for j, k in enumerate(kps) if j != i], [s for j, s in enumerate(scs) if j != i])
        info.append({"kp": None if i is None else kps[i], "sc": None if i is None else scs[i], "others": others})
        if (idx + 1) % PROGRESS_EVERY == 0 or idx + 1 == total:
            log(f"processed frame {idx + 1}/{total or '?'}")
    cap.release()
    n = len(info)
    clip = {"fps": fps, "w": w, "h": h, "n": n, "cuts": cuts, "camera": np.array(camera)}
    runners = athletics.find_runners(tracker.tracks, clip) if person == "auto" and n else []
    if runners:     # follow the runner; the other detections are drawn as before
        poses = runners[0][0].poses
        for i, (kps, scs) in enumerate(everyone):
            kp, sc = poses.get(i, (None, None))
            mine = [j for j, k in enumerate(kps) if kp is not None and np.array_equal(np.float32(k), kp)]
            info[i] = {"kp": None if kp is None else kps[mine[0]], "sc": None if kp is None else scs[mine[0]],
                       "others": ([k for j, k in enumerate(kps) if j not in mine],
                                  [s for j, s in enumerate(scs) if j not in mine])}
    locked = [i for i, r in enumerate(info) if r["kp"] is not None]
    log(f"tracked {n} frames, target present in {len(locked)}, lost in {n - len(locked)}")
    if runners:
        log(f"following a runner ({runners[0][1]['steps']} steps), {len(runners)} runner(s) seen")
    elif locked:
        log(f"locked onto person (rule: {person}) first seen at frame {lock.lock_frame}")
    else:
        log(f"no person lock (requested: {person}) - nothing to measure")

    valid = {i: joints_ok(info[i]["kp"], info[i]["sc"], VALID_JOINTS, w, h) for i in locked}
    metrics = {i: frame_metrics(info[i]["kp"]) for i in locked}
    log(f"{sum(valid.values())}/{len(locked)} locked frames pass confidence/in-frame check")

    # ---- pass 2: annotated video ----
    vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap = cv2.VideoCapture(str(src))
    for idx, r in enumerate(info):
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(render_frame(fr, r["kp"], r["sc"], r["others"], idx, fps, metrics.get(idx), None))
    cap.release()
    vw.release()

    _write_csv(out_dir, sport, info, metrics, valid, w, h)
    review = None
    poses = {i: (np.float32(info[i]["kp"]), np.float32(info[i]["sc"])) for i in locked}
    running = runners[0][1] if runners else athletics.running_of(poses, clip) if n else None
    if running:
        review = athletics.report(src.name, clip, poses, running, runners, bool(runners), height)
        review["inference_device"] = inference_device(model)
        (out_dir / "review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    else:
        log("no running recognised: angles only, no athletics report")
    log(f"{n} frames in {time.time() - t0:.1f} s")
    return {"frames": n, "locked": len(locked), "review": review, "codec": "mp4v"}


def _write_csv(out_dir, sport, info, metrics, valid, w, h):
    keys = ["frame", "locked", "valid", *ANGLES, "sport"]
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for i, r in enumerate(info):
            row = {"frame": i, "locked": int(r["kp"] is not None), "valid": int(valid.get(i, False)), "sport": sport}
            if i in metrics:  # a value is left blank when its own joints are unreliable
                row.update({k: round(metrics[i][k], 2) for k in ANGLES
                            if joints_ok(r["kp"], r["sc"], CSV_JOINTS[k], w, h)})
            wr.writerow(row)
