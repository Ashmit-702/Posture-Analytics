"""Shared job runner for the Streamlit app and the API server.

run_pipeline() hands the job to one long-lived worker process (pipeline/worker.py) that keeps
the models loaded, streams its log and returns the summary. A crashed worker fails its job
and is replaced for the next one.
"""
import atexit
import csv
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from transcode import to_h264  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
MARK = "@@posture "     # same as in pipeline/worker.py
ARMS = {"auto": "auto", "left": "L", "right": "R"}
PROFILES = ("auto", "jump_shot", "free_throw", "layup")
_worker, _worker_lock = None, threading.Lock()

SPORTS = {
    "basketball": {
        "label": "Basketball",
        "focus": "Shooting form (finds the shooter and each shot), dribbling and ball control, defensive stance or fast break",
        "metrics": ["knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "wrist_L", "wrist_R"],
        "review": True,
        "modes": {"auto": "Shooting", "dribbling": "Dribbling and ball control", "defence": "Defensive stance and footwork",
                  "fast_break": "Fast break movement"},
    },
    "athletics": {
        "label": "Athletics",
        "focus": "Sprint (running), long jump, high jump, javelin or discus; posture cues are experimental. Film from the side.",
        "metrics": ["knee_L", "knee_R", "trunk_lean"],
        "review": False,
        "modes": {"auto": "Running / sprint", "long_jump": "Long jump", "high_jump": "High jump",
                  "javelin": "Javelin", "discus": "Discus"},
    },
    "handball": {
        "label": "Handball",
        "focus": "Jump shot, goalkeeper, fast break, defence or passing; posture cues are experimental.",
        "metrics": ["knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean"],
        "review": False,
        "modes": {"auto": "Jump shot", "goalkeeper": "Goalkeeper", "fast_break": "Fast break",
                  "defence": "Defence", "passing": "Passing"},
    },
}
HEIGHT_CM = (100.0, 250.0)


def summarise(job_dir, sport):
    csv_path = job_dir / "metrics.csv"
    if not csv_path.exists():
        return {"frames_total": 0, "frames_locked": 0, "frames_lost": 0, "metrics": {}}
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    locked = [r for r in rows if r.get("locked") == "1"]
    valid = [r for r in locked if r.get("valid") == "1"]
    stats = {}
    for key in SPORTS[sport]["metrics"]:
        vals = [float(r[key]) for r in valid if r.get(key)]
        if vals:
            stats[key] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}
    return {"frames_total": len(rows), "frames_locked": len(locked),
            "frames_lost": len(rows) - len(locked), "metrics": stats}


def _get_worker():
    global _worker
    if _worker is None or _worker.poll() is not None:
        _worker = subprocess.Popen([sys.executable, "-u", str(ROOT / "pipeline" / "worker.py")], cwd=ROOT,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
    return _worker


def stop_worker():
    """End the worker and free its GPU memory. The next job starts a new one."""
    global _worker
    if _worker is not None and _worker.poll() is None:
        _worker.stdin.close()       # the worker leaves its loop when stdin ends
        try:
            _worker.wait(10)
        except subprocess.TimeoutExpired:
            _worker.kill()
    _worker = None


atexit.register(stop_worker)


def _run_in_worker(job, log):
    """Returns the worker's "done" message. Raises RuntimeError with the reason on failure."""
    with _worker_lock:
        proc = _get_worker()
        try:
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
        except OSError:
            stop_worker()
            raise RuntimeError("the analysis process stopped; try again") from None
        tail = []
        for raw in proc.stdout:
            line = ANSI.sub("", raw.replace("\x00", "")).strip()
            if not line.startswith(MARK):
                tail = (tail + [line])[-5:] if line else tail
                continue
            msg = json.loads(line[len(MARK):])
            if msg["kind"] == "log":
                log(msg["text"])
            elif msg["kind"] == "failed":
                raise RuntimeError(msg["text"])
            else:
                return msg
        stop_worker()
        raise RuntimeError("the analysis process crashed: " + " | ".join(tail))


def run_pipeline(src, job_dir, sport, person="auto", log=print, device="cuda", arm="auto", profile="auto",
                 mode="auto", height=None):
    """Returns (summary, review_or_None). Raises RuntimeError on failure."""
    src, job_dir = Path(src).resolve(), Path(job_dir).resolve()
    log(f"sport={SPORTS[sport]['label']} input={src.name} person={person}")
    done = _run_in_worker({"src": str(src), "out": str(job_dir), "device": device,
                           "person": person if person == "auto" else int(person), "review": SPORTS[sport]["review"], "sport": sport,
                           "arm": ARMS[arm], "profile": profile, "mode": mode, "height": height}, log)
    if done["codec"] != "h264":
        log("re-encoding annotated video to H.264 for browser playback")
        try:
            to_h264(job_dir / "annotated.mp4")
        except Exception as e:  # keep the job usable even if transcoding fails
            log(f"warning: H.264 re-encode failed, video may not play in browser: {e}")
    review = None
    rp = job_dir / "review.json"
    if rp.exists():
        review = json.loads(rp.read_text(encoding="utf-8"))
    return summarise(job_dir, sport), review
