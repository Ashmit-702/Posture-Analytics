"""Compare the basketball analysis with hand-made labels.

  python tools/validate_basketball.py
        analyse the recorded clips in tests/data and print results against the labels (no GPU, no video)
  python tools/validate_basketball.py --add clip.mp4 --name my_clip
        run the pose models on a video and store its keypoints; then add its labels to
        tests/data/basketball_labels.json

A label is the last frame in which the ball touches the shooter's hand. Labels checked by a
coach can add "coach": {"knee_bend": "issue" | "no_issue", ...} to a shot. The tool counts how
often the rules agree. Without such labels the form limits stay unvalidated.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.signals import USED_JOINTS  # noqa: E402
from pipeline.basketball import analyse_people  # noqa: E402
from pipeline.tracker import Track  # noqa: E402

DATA = ROOT / "tests" / "data"
LABELS = DATA / "basketball_labels.json"
MATCH_FRAMES = 12       # an estimate further from the label than this is not the same shot
JOINTS = list(USED_JOINTS)


def save_clip(clip, path):
    """Store tracked keypoints of the used joints (1/8 pixel, 1/200 confidence)."""
    tracks = [t for t in clip["tracks"] if len(t.poses) >= 0.5 * clip["fps"]]
    data = {"info": np.array([clip["fps"], clip["w"], clip["h"], clip["n"], len(tracks)]),
            "cuts": np.array(clip["cuts"], int), "camera": np.float32(clip["camera"])}
    for i, t in enumerate(tracks):
        frames = sorted(t.poses)
        data[f"f{i}"] = np.int32(frames)
        data[f"k{i}"] = np.int16(np.round(np.clip([t.poses[f][0][JOINTS] for f in frames], -4000, 4000) * 8))
        data[f"s{i}"] = np.uint8(np.round(np.clip([t.poses[f][1][JOINTS] for f in frames], 0, 1) * 200))
        data[f"b{i}"] = np.float32([t.boxes[f] for f in frames])
        data[f"m{i}"] = np.array([t.id, t.scene, *(t.colour if t.colour is not None else [np.nan] * 3)], float)
    np.savez_compressed(path, **data)


def load_clip(path):
    with np.load(path) as d:
        fps, w, h, n, count = d["info"]
        tracks = []
        for i in range(int(count)):
            frames, boxes, meta = d[f"f{i}"], d[f"b{i}"].astype(float), d[f"m{i}"]
            colour = None if np.isnan(meta[2]) else meta[2:]
            t = Track(int(meta[0]), int(meta[1]), int(frames[0]), boxes[0], colour)
            t.boxes = {int(f): b for f, b in zip(frames, boxes)}
            for f, k, s in zip(frames, d[f"k{i}"], d[f"s{i}"]):
                kp, sc = np.zeros((133, 2)), np.zeros(133)
                kp[JOINTS], sc[JOINTS] = k / 8, s / 200
                t.poses[int(f)] = (kp, sc)
            tracks.append(t)
        return {"fps": float(fps), "w": int(w), "h": int(h), "n": int(n), "tracks": tracks,
                "cuts": [int(c) for c in d["cuts"]], "camera": d["camera"].astype(float), "crops": {}}


def match(shots, labels):
    """[(label, shot or None)], shots that match no label."""
    left, pairs = list(shots), []
    for lab in labels:
        near = [s for s in left if abs(s["events"]["release"]["frame"] - lab["release"]) <= MATCH_FRAMES]
        best = min(near, key=lambda s: abs(s["events"]["release"]["frame"] - lab["release"]), default=None)
        if best:
            left.remove(best)
        pairs.append((lab, best))
    return pairs, left


def report():
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["clips"]
    found = total = extra = arm_ok = arm_total = 0
    errors, agree, judged, phases = [], 0, 0, {}
    for name, lab in labels.items():
        path = DATA / f"{name}.npz"
        if not path.exists():
            print(f"{name}: no recorded keypoints, skipped")
            continue
        res = analyse_people(load_clip(path), "auto", "auto", "auto")
        sure = [s for s in res["shots"] if s["status"] == "detected"]
        pairs, wrong = match(sure, lab["shots"])
        extra += len(wrong)
        print(f"{name}: shooter {res['pick']['status']}, arm {res['arm'] or 'undecided'}, {res['conclusion']['rating']}")
        for truth, shot in pairs:
            total += 1
            if shot is None:
                print(f"    release {truth['release']}: MISSED")
                continue
            found += 1
            rel = shot["events"]["release"]
            err = rel["frame"] - truth["release"]
            if rel["status"] == "estimated":
                errors.append(abs(err) / res_fps(path))
            if truth.get("arm"):
                arm_total += 1
                arm_ok += res["arm"] == truth["arm"]
            for event, truth_at in truth.get("phases", {}).items():
                got = shot["events"][event]["frame"]
                if truth_at is None or got is None:
                    phases.setdefault(event, []).append(("ok" if truth_at is got else "FALSE" if truth_at is None else "missing", None))
                else:
                    phases.setdefault(event, []).append(("ok" if abs(got - truth_at[0]) <= truth_at[1] else "off", got - truth_at[0]))
            for check in shot["checks"]:
                coach = truth.get("coach", {}).get(check["id"])
                if coach and check["state"] in ("issue", "no_issue"):
                    judged += 1
                    agree += check["state"] == coach
            print(f"    release {truth['release']}: found {rel['frame']} ({err:+d}, {rel['status']}), {shot['type']}")
        for s in wrong:
            print(f"    FALSE SHOT at {s['events']['release']['frame']}")
    print(f"\nshots found {found}/{total}, false shots {extra}, arm right in {arm_ok}/{arm_total} found shots")
    if errors:
        print(f"release error where reported as estimated: median {1000 * np.median(errors):.0f} ms, "
              f"largest {1000 * max(errors):.0f} ms, {len(errors)} shots")
    for event, rows in phases.items():
        print(f"{event}: {sum(r == 'ok' for r, _ in rows)}/{len(rows)} within the label's tolerance, "
              f"frame errors {[e for _, e in rows if e is not None]}, not ok: {[r for r, _ in rows if r != 'ok']}")
    print(f"agreement with coach labels: {agree}/{judged}" if judged else
          "form limits: NOT validated, no coach labels are available")


def res_fps(path):
    with np.load(path) as d:
        return float(d["info"][0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add")
    ap.add_argument("--name")
    a = ap.parse_args()
    if a.add:
        from pipeline.basketball import track_clip
        from pipeline.pose_rtmw import build_model
        name = a.name or Path(a.add).stem
        save_clip(track_clip(a.add, build_model(), print), DATA / f"{name}.npz")
        print(f"stored tests/data/{name}.npz; now add \"{name}\" to {LABELS.name}")
    else:
        report()
