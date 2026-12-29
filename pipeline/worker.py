"""Long-lived analysis process, so the models are loaded once and not for every job.

Started by app/runner.py. Reads one JSON job per line on stdin. Every line it writes that
starts with MARK is a JSON message; anything else is library output and is ignored.
"""
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MARK = "@@posture "


def send(kind, **data):
    print(MARK + json.dumps({"kind": kind, **data}), flush=True)


def main():
    from pipeline.analyse import analyse
    from pipeline.pose_rtmw import build_model
    models = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        log = lambda m: send("log", text=str(m))
        try:
            if job["device"] not in models:
                log("loading the pose models")
                models[job["device"]] = build_model(device=job["device"], log=log)
            res = analyse(job["src"], job["out"], person=job["person"], review=job["review"], arm=job["arm"],
                          profile=job["profile"], sport=job["sport"], mode=job.get("mode", "auto"), height=job.get("height"),
                          model=models[job["device"]], log=log)
            send("done", codec=res["codec"])
        except Exception as e:      # report it and stay ready for the next job
            traceback.print_exc()
            send("failed", text=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
