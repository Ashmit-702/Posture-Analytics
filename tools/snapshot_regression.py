"""Record what the basketball and running analyses report for the stored clips.

  python tools/snapshot_regression.py      rewrite tests/data/regression_snapshot.json

tests/test_regression.py compares the current code with this file. Rewrite it only when a change
of these results is intended. It records behaviour, not correctness: nothing here is a label.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    sys.path.insert(0, str(p))

from analysis.gait import find_running  # noqa: E402
from analysis.signals import Body, split_at_jumps  # noqa: E402
from pipeline.basketball import analyse_people  # noqa: E402
from validate_basketball import DATA, load_clip  # noqa: E402

SNAPSHOT = DATA / "regression_snapshot.json"


def basketball(clip):
    r = analyse_people(clip, "auto", "auto", "auto")
    return {"status": r["pick"]["status"], "arm": r["arm"], "rating": r["conclusion"]["rating"],
            "shots": [{"status": s["status"], "type": s["type"],
                       "events": {k: v["frame"] for k, v in s["events"].items()},
                       "measurements": {k: v["value"] for k, v in s["measurements"].items()},
                       "checks": {c["id"]: c["state"] for c in s["checks"]}} for s in r["shots"]]}


def running(clip):
    """Running of every track, as athletics sees it."""
    out = []
    for t in clip["tracks"]:
        for a, b in split_at_jumps(t.poses, clip["fps"]):
            if b - a < 0.4 * clip["fps"]:
                continue
            found = find_running(Body(t.poses, clip["fps"], a, b, clip["w"], clip["h"], clip["camera"]))
            if found:
                out.append({"track": t.id, "start": found["start_frame"], "end": found["end_frame"],
                            "steps": found["steps"], "view": found["view"],
                            "measurements": {k: v["value"] for k, v in found["measurements"].items()}})
    return out


def snapshot():
    out = {}
    for path in sorted(DATA.glob("*.npz")):
        clip = load_clip(path)
        out[path.stem] = {"basketball": basketball(clip), "running": running(clip)}
    return out


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(snapshot(), indent=1), encoding="utf-8")
    print(f"written {SNAPSHOT}")
