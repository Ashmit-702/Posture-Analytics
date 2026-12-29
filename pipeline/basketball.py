"""Basketball analysis of one clip.

Pass 1  detect and track everybody, pose the relevant people, note cuts and camera movement
        then: who shoots, which shots, which phases, which arm, measurements, rules
Pass 2  re-read the video, write the annotated video and the evidence images

Whatever cannot be established is reported as such: see "status" in review.json.
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from analysis.basketball_config import RULE_LIMITS
from analysis.measurements import METRICS, ShotMeasurer
from analysis.metrics import CSV_JOINTS, frame_metrics, is_valid, joints_ok, shot_metrics
from analysis.quality import assess, crop_quality
from analysis.shots import EVENTS, decide_arm, finish
from pipeline.ball import BallDetector, find_releases, model_path
from pipeline.annotate import banner, draw_evidence, people_sheet, render_shooter
from pipeline.form_review import API_ID, PROFILES, RETIRED, RULE_BY_ID, conclude, profile_of, review_shot, summarise_rules
from pipeline.pose_rtmw import inference_device, is_person, poses_for_boxes
from pipeline.shooter import build_people, choose
from pipeline.tracker import SceneMonitor, Tracker, drop_duplicates, pose_candidates, torso_colour
from pipeline.video import VideoOut, read_frames, video_fps

MAX_POSED = 8           # people per frame that get a pose
MIN_REL_HEIGHT = 0.35   # people smaller than this share of the tallest one are spectators
GALLERY = 12
PROGRESS_EVERY = 30
SELECTED = ("identified", "manual", "only_person")
EVENT_TEXT = {"dip": "KNEE DIP", "set_point": "SET POINT", "release": "RELEASE (estimated)", "landing": "LANDING"}
CSV_KEYS = ["frame", "locked", "valid", "knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "wrist_L", "wrist_R",
            "seconds", "elbow_L", "elbow_R", "shot", "phase", "sport"]


def track_clip(src, model, log):
    """Pass 1. Returns everything later steps need; frames themselves are not kept."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError("the video could not be opened")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    fps = video_fps(src)
    tracker, monitor = Tracker(fps), SceneMonitor()
    cuts, camera, crops, pos = [], [], {}, np.zeros(2)
    w = h = n = 0
    for frame in read_frames(src):
        h, w = frame.shape[:2]
        if monitor.is_cut(frame):
            tracker.cut()
            cuts.append(n)
        boxes = np.asarray(model.det_model(frame), float).reshape(-1, 4)
        pos = pos + monitor.shift(boxes, w)
        camera.append(pos)
        boxes = boxes[drop_duplicates(boxes)]
        tracks = tracker.update(n, list(boxes), [torso_colour(frame, b) for b in boxes])
        chosen = pose_candidates(tracks, MAX_POSED, MIN_REL_HEIGHT)
        kps, scs = poses_for_boxes(model, frame, boxes[chosen])
        for j, k, s, real in zip(chosen, kps, scs, is_person(scs)):
            if real:
                tracks[j].poses[n] = (np.float32(k), np.float32(s))
                if n % 3 == 0:
                    crops[(tracks[j].id, n)] = crop_quality(frame, boxes[j])
        n += 1
        if n % PROGRESS_EVERY == 0 or n == total:
            log(f"processed frame {n}/{total or '?'}")
    if not n:
        raise RuntimeError("the video contains no readable frames")
    return {"fps": fps, "w": w, "h": h, "n": n, "tracks": tracker.tracks, "cuts": cuts,
            "camera": np.array(camera), "crops": crops}


def phases_of(shot):
    """[(name, first, last)] from the events that were identified."""
    e = {k: v["frame"] for k, v in shot["events"].items()}
    marks = [("preparation", shot["start_frame"])]
    if e["dip"] is not None and e["dip"] > shot["start_frame"]:
        marks.append(("loading", max(shot["start_frame"], min(e["dip"], e["pocket"] or e["dip"]))))
    if e["upward"] is not None:
        marks.append(("upward motion", e["upward"]))
    if e["set_point"] is not None:
        marks.append(("set to release", e["set_point"]))
    marks.append(("follow-through", e["release"] + 1))
    if e["landing"] is not None and e["follow_through_end"] is not None and e["landing"] >= e["follow_through_end"]:
        marks.append(("landing", e["landing"]))
    marks = sorted(marks, key=lambda m: m[1])
    ends = [m[1] - 1 for m in marks[1:]] + [shot["end_frame"]]
    return [(name, a, b) for (name, a), b in zip(marks, ends) if b >= a]


def analyse_people(clip, person, arm, profile, ball_check=None):
    """Shooter, shots, measurements and rule results. No video access, so easy to test.

    ball_check(found) may watch the ball and note on each raw shot when it left the hand.
    """
    people = build_people(clip["tracks"], clip["fps"], clip["w"], clip["h"], clip["camera"])
    pick = choose(people, person)
    group = pick["group"]
    found = sorted(((b, s) for p in group for b, s in p.found), key=lambda x: x[0].start + x[1]["pocket"])
    if ball_check:
        ball_check(found)
    side, arm_conf, arm_reason = decide_arm([s for _, s in found], arm)
    if arm == "auto" and side is None and found and "different" not in arm_reason:
        # the clearest shot can settle the arm for the others of the same person
        side, arm_conf, arm_reason = decide_arm([max((s for _, s in found), key=lambda s: abs(s["evidence"]) * s["confidence"])])
    shots, bodies = [], []
    for i, (body, raw) in enumerate(found):
        shot = finish(body, raw, side, i + 1)
        shot["phases"] = phases_of(shot)
        if "ball_launch" in raw:
            shot["ball_launch"] = raw["ball_launch"]
        m = ShotMeasurer(body, shot, side)
        shot["view"], shot["view_ratio"] = m.view, m.view_ratio
        shot["measurements"] = m.measure()
        shot["profile"] = profile_of(shot, profile)
        shot["checks"] = review_shot(shot, shot["measurements"], shot["profile"])
        shots.append(shot)
        bodies.append(body)
    issues = summarise_rules([(s["number"], s["checks"]) for s in shots])
    boxes = [t.boxes[f] for t in (p.track for p in group) for f in t.poses]
    crops = [clip["crops"].get((p.track.id, f)) for p in group for f in p.track.poses]
    quality = assess(clip["fps"], boxes, crops, shots, bodies, side, clip["cuts"], pick["status"])
    if pick["status"] not in SELECTED:
        verdict = pick["reason"]
    elif not any(s["status"] == "detected" for s in shots):
        verdict = "Only unclear shooting motions were found." if shots else "No shot was found."
    else:
        verdict = ""
    return {"people": people, "pick": pick, "arm": side, "arm_confidence": arm_conf, "arm_reason": arm_reason,
            "shots": shots, "issues": issues, "quality": quality, "conclusion": conclude(shots, issues, verdict)}


def analyse_basketball(src, out_dir, model, person="auto", arm="auto", profile="auto", log=print):
    src, out_dir = Path(src), Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clip = track_clip(src, model, log)
    t1 = time.time()
    ball_check, weights = None, model_path()
    if weights:
        detector = BallDetector(weights, inference_device(model))
        ball_check = lambda found: find_releases(src, clip, found, detector, log)
    res = analyse_people(clip, person, arm, profile, ball_check)
    pick, shots, fps, n = res["pick"], res["shots"], clip["fps"], clip["n"]

    poses = {f: v for p in pick["group"] for f, v in p.track.poses.items()}
    log(f"tracked {n} frames, target present in {len(poses)}, lost in {n - len(poses)}")
    log(f"shooter: {pick['status']} (confidence {pick['confidence']:.2f}). {pick['reason']}")
    names = {"R": "right", "L": "left"}
    log(f"shooting arm: {names.get(res['arm'], 'not determined')} ({res['arm_reason']})")
    for s in shots:
        rel = s["events"]["release"]
        log(f"shot {s['number']}: {s['type'].replace('_', ' ')}, {s['status']}, release ~{rel['seconds']} s ({rel['status']})")

    frames = _frame_table(poses, shots, res["arm"], clip)
    files, codec = _render(src, out_dir, clip, res, poses, frames)
    _write_csv(out_dir, n, fps, poses, frames)
    review = _review(src, clip, res, poses, frames, files)
    review["inference_device"] = inference_device(model)
    review["seconds"] = {"tracking": round(t1 - t0, 1), "total": round(time.time() - t0, 1)}
    (out_dir / "review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    log(f"{n} frames in {time.time() - t0:.1f} s on {review['inference_device']}")
    return {"frames": n, "locked": len(poses), "review": review, "codec": codec}


def _frame_table(poses, shots, arm, clip):
    """Per frame: shot, phase, validity and raw frame metrics of the followed person."""
    table = {}
    for f, (kp, sc) in poses.items():
        shot = next((s for s in shots if s["start_frame"] <= f <= s["end_frame"]), None)
        phase = next((name for name, a, b in shot["phases"] if a <= f <= b), "") if shot else ""
        side = arm or (shot["lead"] if shot else "R")
        kp = kp.astype(float)
        m = frame_metrics(kp)
        m["elbow_L"], m["elbow_R"] = shot_metrics(kp, "L")["elbow_angle"], shot_metrics(kp, "R")["elbow_angle"]
        ok = {k: joints_ok(kp, sc, j, clip["w"], clip["h"])
              for k, j in {**CSV_JOINTS, "elbow_L": (5, 7, 9), "elbow_R": (6, 8, 10)}.items()}
        table[f] = {"shot": shot, "phase": phase, "valid": is_valid(kp, sc, side, clip["w"], clip["h"]),
                    "values": {k: m[k] for k in ok if ok[k]}}
    return table


def _write_csv(out_dir, n, fps, poses, frames):
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_KEYS)
        wr.writeheader()
        for i in range(n):
            row = {"frame": i, "seconds": round(i / fps, 3), "locked": int(i in poses), "valid": 0, "sport": "basketball"}
            if i in frames:
                r = frames[i]
                row.update(valid=int(r["valid"]), shot=r["shot"]["number"] if r["shot"] else "", phase=r["phase"],
                           **{k: round(v, 2) for k, v in r["values"].items()})
            wr.writerow(row)


def _gallery(shots):
    """{frame: {"kind", "shot", "checks"}}: the frame each finished check was measured on."""
    picks = {}
    for kind, state in (("wrong", "issue"), ("correct", "no_issue")):
        chosen = [(s, c) for s in shots for c in s["checks"] if c["state"] == state]
        room = GALLERY
        for s, c in chosen:
            f = c["frame"]
            if f in picks and picks[f]["kind"] == kind:
                picks[f]["checks"].append(c)
            elif f not in picks and room:
                picks[f] = {"kind": kind, "shot": s, "checks": [c]}
                room -= 1
    return picks


def _render(src, out_dir, clip, res, poses, frames):
    fps, n, shots, arm = clip["fps"], clip["n"], res["shots"], res["arm"]
    others = {}
    mine = {p.track.id for p in res["pick"]["group"]}
    for t in clip["tracks"]:
        if t.id not in mine:
            for f, v in t.poses.items():
                others.setdefault(f, []).append(v)
    gallery = _gallery(shots)
    hold = max(1, int(0.4 * fps))
    events = {}
    for s in shots:
        for name, text in EVENT_TEXT.items():
            e = s["events"][name]
            if e["frame"] is not None:
                for f in range(e["frame"], e["frame"] + hold):
                    events[f] = text if e["status"] == "estimated" else f"{text.split(' (')[0]}? (uncertain)"
    # one clear picture per selectable person
    portraits = {}
    for p in res["people"][:8]:
        f = max(p.track.poses, key=lambda f: float(p.track.poses[f][1][:17].mean()))
        portraits.setdefault(f, []).append(p)
    crops, files = [], {}
    picked = res["pick"]["status"] in SELECTED
    selected = {"identified": f"SHOOTER ({100 * res['pick']['confidence']:.0f}%)", "manual": "SELECTED PERSON",
                "only_person": "ONLY PERSON"}.get(res["pick"]["status"], "")
    out = VideoOut(out_dir / "annotated.mp4", clip["w"], clip["h"], fps)
    for i, frame in enumerate(read_frames(src)):
        if i >= n:
            break
        for p in portraits.get(i, []):
            x0, y0, x1, y1 = (int(max(0, v)) for v in p.track.boxes[i])
            crops.append((p.number, frame[y0:y1, x0:x1].copy()))
        kp, sc = poses.get(i, (None, None))
        row = frames.get(i)
        shot = row["shot"] if row else None
        lines, marks, warn = [f"{i / fps:.1f} s   frame {i}"], [], None
        if not picked:
            warn = "NO SHOOTER SELECTED - nothing is measured"
        elif kp is None:
            warn = "SHOOTER NOT VISIBLE"
        elif shot:
            lines.append(f"Shot {shot['number']} of {len(shots)}: {shot['type'].replace('_', ' ')}"
                         + ("" if shot["status"] == "detected" else " (uncertain)"))
            lines.append(f"Phase: {row['phase'] or '-'}")
            v = row["values"]
            if arm and f"elbow_{arm}" in v and row["phase"] in ("set to release", "follow-through"):
                marks.append((7 if arm == "L" else 8, f"elbow {v[f'elbow_{arm}']:.0f}"))
            if shot["view"] in ("side", "oblique") and row["phase"] in ("preparation", "loading", "upward motion"):
                leg = "L" if sc[[11, 13, 15]].min() > sc[[12, 14, 16]].min() else "R"
                if f"knee_{leg}" in v:
                    marks.append((13 if leg == "L" else 14, f"knee {v[f'knee_{leg}']:.0f}"))
            if not row["valid"]:
                warn = "Some joints are not clearly visible"
        view = {"kp": kp, "sc": sc, "others": others.get(i, []), "lines": lines, "marks": marks, "event": events.get(i),
                "warn": warn, "shots": shots, "idx": i, "n": n, "title": selected}
        pick = gallery.get(i)
        if pick and kp is not None:
            files[i] = _evidence_image(out_dir, frame.copy(), i, fps, kp, sc, arm, pick)
        out.write(render_shooter(frame, view))
    out.close()
    if crops:
        cv2.imwrite(str(out_dir / "frames" / "people.jpg"), people_sheet(sorted(crops, key=lambda c: c[0])))
    return files, out.codec


def _evidence_image(out_dir, img, i, fps, kp, sc, arm, pick):
    issue = pick["kind"] == "wrong"
    for c in pick["checks"]:
        draw_evidence(img, kp, sc, arm, c["id"], c["text"], issue)
    names = ", ".join(c["check"] for c in pick["checks"])
    top = f"Shot {pick['shot']['number']}, {i / fps:.1f} s: " + ("possible issue: " if issue else "no issue in: ") + names
    bottom = " ".join(RULE_BY_ID[c["id"]]["short"] for c in pick["checks"]) if issue else None
    banner(img, top, bottom, color=(20, 20, 150) if issue else (20, 90, 20))
    name = f"{pick['kind']}_{i}.jpg"
    cv2.imwrite(str(out_dir / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return name


def _review(src, clip, res, poses, frames, files):
    """review.json. The keys of the first version are kept; everything else is new."""
    fps, shots, pick = clip["fps"], res["shots"], res["pick"]
    gallery = _gallery(shots)
    wrong, correct = [], []
    for f in sorted(files):
        g = gallery[f]
        item = {"frame": f, "seconds": round(f / fps, 1), "image": f"frames/{files[f]}", "shot": g["shot"]["number"]}
        if g["kind"] == "wrong":
            item["problems"] = [{"id": API_ID[c["id"]], "rule": c["id"], "title": RULE_BY_ID[c["id"]]["title"], "measured": c["text"],
                                 "target": next(i["target"] for i in res["issues"] if i["id"] == c["id"]),
                                 "correction": RULE_BY_ID[c["id"]]["short"], "fix": RULE_BY_ID[c["id"]]["fix"]}
                                for c in g["checks"]]
            wrong.append(item)
        else:
            item["checked"] = [c["check"] for c in g["checks"]]
            item["not_assessed"] = [c["check"] for c in g["shot"]["checks"] if c["state"] == "not_assessed"]
            correct.append(item)
    issues = []
    for issue in res["issues"]:
        shown = [{"frame": x["frame"], "seconds": x["seconds"], "image": x["image"]} for x in wrong
                 if any(p["rule"] == issue["id"] for p in x["problems"])][:3]
        issues.append({**issue, "id": API_ID[issue["id"]], "rule": issue["id"], "frames": shown})
    issues.append(dict(RETIRED))
    release = None
    first = next((s for s in shots if s["status"] == "detected"), None)
    if first:
        # angles in the units of the first version: single frame, unsigned, straight wrist = 180
        e, side = first["events"]["release"], res["arm"]
        row, m = frames.get(e["frame"]), {}
        if row and side and e["status"] == "estimated":
            m = {k: round(row["values"][k2]) for k, k2 in (("elbow_angle", f"elbow_{side}"), ("wrist_flex", f"wrist_{side}"),
                                                           ("trunk_lean", "trunk_lean")) if k2 in row["values"]}
        release = {"frame": e["frame"], "seconds": e["seconds"], "status": e["status"], "shot": first["number"],
                   **{k: m.get(k) for k in ("elbow_angle", "wrist_flex", "trunk_lean")}}
    judged = sum(c["state"] in ("issue", "no_issue") for s in shots for c in s["checks"])
    possible = sum(c["state"] != "not_applicable" for s in shots for c in s["checks"])
    return {
        "schema": 2, "sport": "basketball", "clip": Path(src).name, "status": pick["status"],
        "shooter": {"status": pick["status"], "confidence": pick["confidence"], "reason": pick["reason"],
                    "person": pick["group"][0].number if pick["group"] else None,
                    "seen_in_frames": len(poses), "coverage": round(len(poses) / clip["n"], 2)},
        "people": [{"number": p.number, "first_seconds": round(p.frames[0] / fps, 1),
                    "last_seconds": round(p.frames[1] / fps, 1), "shot_like_motions": len(p.found)}
                   for p in res["people"][:8]],
        "people_image": "frames/people.jpg" if res["people"] else None,
        "shooting_arm": {"R": "right", "L": "left"}.get(res["arm"]),
        "arm": {"confidence": res["arm_confidence"], "reason": res["arm_reason"]},
        "fps": round(fps, 2), "total_frames": clip["n"], "scene_cuts": clip["cuts"],
        "usable_frames": sum(r["valid"] for r in frames.values()),
        "flagged_frames": len({c["frame"] for s in shots for c in s["checks"] if c["state"] == "issue"}),
        "shots_detected": sum(s["status"] == "detected" for s in shots),
        "shots_uncertain": sum(s["status"] != "detected" for s in shots),
        "shots": [{**{k: v for k, v in s.items() if k not in ("lead", "profile", "phases")},
                   "profile": PROFILES[s["profile"]]["label"] if s["profile"] else None,
                   "phases": [{"name": name, "start_frame": a, "end_frame": b, "start_seconds": round(a / fps, 2),
                               "end_seconds": round(b / fps, 2)} for name, a, b in s["phases"]],
                   "measurements": list(s["measurements"].values())} for s in shots],
        "release": release, "issues": issues, "wrong_frames": wrong, "correct_frames": correct,
        "coverage": {"checks_judged": judged, "checks_possible": possible},
        "video_quality": res["quality"], "conclusion": res["conclusion"],
        "metric_definitions": METRICS, "events": list(EVENTS), "limits": RULE_LIMITS,
        "disclaimer": "Experimental coaching hints from 2D video, not medical or scientific standards. "
                      + ("A release marked confirmed_by_ball was seen on the ball; the others are estimates from arm motion. " if any(
                          s["events"]["release"]["confirmed_by_ball"] for s in shots) else
                       "The ball is not tracked, so every release time is an estimate. ") + "Check with a coach.",
    }
