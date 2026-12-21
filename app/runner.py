"""Shared job runner for the Streamlit app and the API server.

run_pipeline() runs run_sample.py in a subprocess (so the GPU model lives in its own
process), streams its log, re-encodes the video to H.264 and returns the summary.
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from transcode import to_h264  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")

SPORTS = {
    "basketball": {
        "label": "Basketball",
        "focus": "Shooting form: elbow, knee, release and wrist metrics",
        "metrics": ["knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "wrist_L", "wrist_R"],
        "review": True,
    },
    "football": {
        "label": "Football",
        "focus": "Kicking leg: knee and hip extension through the strike",
        "metrics": ["knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean"],
        "review": False,
    },
    "athletics": {
        "label": "Athletics",
        "focus": "Jump / sprint posture: trunk lean and leg joint angles",
        "metrics": ["knee_L", "knee_R", "trunk_lean"],
        "review": False,
    },
}


def summarise(job_dir, sport):
    csv_path = job_dir / "metrics.csv"
    if not csv_path.exists():
        return {"frames_total": 0, "frames_locked": 0, "frames_lost": 0, "metrics": {}}
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    locked = [r for r in rows if r.get("locked") == "1"]
    stats = {}
    for key in SPORTS[sport]["metrics"]:
        vals = [float(r[key]) for r in locked if r.get(key)]
        if vals:
            stats[key] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}
    return {"frames_total": len(rows), "frames_locked": len(locked),
            "frames_lost": len(rows) - len(locked), "metrics": stats}


def run_pipeline(src, job_dir, sport, person="auto", log=print, device="cuda"):
    """Returns (summary, review_or_None). Raises RuntimeError on failure."""
    cmd = [sys.executable, "-u", str(ROOT / "run_sample.py"), str(src), str(job_dir),
           "--device", device, "--person", str(person)]
    if SPORTS[sport]["review"]:
        cmd.append("--review")
    log(f"sport={SPORTS[sport]['label']} input={Path(src).name} person={person}")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for raw in proc.stdout:
        line = ANSI.sub("", raw.replace("\x00", "")).rstrip()  # ORT on Windows emits UTF-16 output
        if not line.strip() or "onnxruntime" in line or line.strip() == "ALLDONE":
            continue
        log(line.strip())
    if proc.wait() != 0:
        raise RuntimeError(f"pipeline exited with code {proc.returncode}")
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
