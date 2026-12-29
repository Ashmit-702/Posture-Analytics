"""Compute API for the web front end (Vercel) or any client.

Run on the machine with the GPU:
  python app/server.py

Environment variables:
  API_HOST          default 127.0.0.1. Use 0.0.0.0 only together with API_TOKEN.
  API_PORT          default 8765
  API_TOKEN         if set, every /api request needs "Authorization: Bearer <token>"
  ALLOWED_ORIGINS   comma-separated browser origins allowed by CORS, for example
                    https://your-app.vercel.app,http://localhost:3000

Jobs run one at a time (the GPU model is shared); later uploads wait in the queue.

Endpoints
  GET  /api/health
  GET  /api/sports
  POST /api/analyze?sport=<key>&person=<auto|N>&name=<file name>   body = raw video bytes
       optional: &mode=<a key of modes in /api/sports>  &height=<athlete height in cm>
       basketball shooting only: &arm=<auto|left|right>&profile=<auto|jump_shot|free_throw|layup>
  GET  /api/jobs/<id>                 status, sport, log lines, summary,
                                      review (basketball report) or report (other sports), files
  Result files are served once the job is done.
  GET  /api/jobs/<id>/annotated.mp4
  GET  /api/jobs/<id>/metrics.csv
  GET  /api/jobs/<id>/review.json
  GET  /api/jobs/<id>/frames/<file>.jpg
"""
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from runner import ARMS, HEIGHT_CM, PROFILES, SPORTS, run_pipeline  # noqa: E402

JOBS_DIR = APP / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
HOST = os.environ.get("API_HOST", "127.0.0.1")
PORT = int(os.environ.get("API_PORT", "8765"))
TOKEN = os.environ.get("API_TOKEN", "").strip()
ORIGINS = {o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()}
MAX_UPLOAD = 300 * 1024 * 1024
JOBS, JOBS_LOCK = {}, threading.Lock()
GPU_LOCK = threading.Lock()  # one pipeline at a time
RESULT_FILES = ("annotated.mp4", "metrics.csv", "review.json")


def _clean_name(name):
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name).lstrip(".")
    return name[-120:] or "upload.mp4"       # the end is kept, so the extension survives


def run_job(job_id, src, job_dir, sport, person, arm="auto", profile="auto", mode="auto", height=None):
    job = JOBS[job_id]
    job["log"].append(f"[{time.strftime('%H:%M:%S')}] queued, waiting for the GPU")
    with GPU_LOCK:
        job["status"] = "running"
        try:
            job["summary"], review = run_pipeline(src, job_dir, sport, person,
                                                  log=lambda m: job["log"].append(m), arm=arm, profile=profile,
                                                  mode=mode, height=height)
            if review:     # "review" keeps its basketball meaning, so old clients never get another schema
                # by mode, not by content: the shooting report has an "events" field of its own
                shooting = sport == "basketball" and mode == "auto"
                job["review" if shooting else "report"] = review
            job["status"] = "done"
            job["log"].append("done")
        except Exception as e:
            job["status"] = "failed"
            job["log"].append(f"error: {e}")


class Handler(BaseHTTPRequestHandler):
    server_version = "PostureAPI/1.0"

    def log_message(self, *args):
        pass

    def _cors(self):
        origin = self.headers.get("Origin", "")
        if origin in ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _refuse(self, code, message):
        """An error reply to an upload. The body is read first: closing on unread data can
        reset the connection, and the client then never sees the message."""
        left = min(max(0, int(self.headers.get("Content-Length") or 0)), MAX_UPLOAD)
        while left and (chunk := self.rfile.read(min(1 << 20, left))):
            left -= len(chunk)
        self._send(code, {"error": message})

    def _authorised(self):
        if not TOKEN:
            return True
        return self.headers.get("Authorization", "") == f"Bearer {TOKEN}"

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/health":
            return self._send(200, {"ok": True, "auth": bool(TOKEN)})
        if not url.path.startswith("/api/"):
            return self._send(404, {"error": "not found"})
        if not self._authorised():
            return self._send(401, {"error": "bad or missing token"})
        if url.path == "/api/sports":
            return self._send(200, {k: {"label": v["label"], "focus": v["focus"], "review": v["review"], "modes": v["modes"]}
                                    for k, v in SPORTS.items()})
        m = re.fullmatch(r"/api/jobs/([a-f0-9]{32})", url.path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self._send(404, {"error": "unknown job"})
            body = {k: job.get(k) for k in ("status", "sport", "person", "filename", "log", "summary", "review", "report")}
            out = JOBS_DIR / m.group(1)
            body["files"] = [f for f in RESULT_FILES if job["status"] == "done" and (out / f).is_file()]
            return self._send(200, body)
        m = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/(annotated\.mp4|metrics\.csv|review\.json)", url.path)
        if m:
            path = JOBS_DIR / m.group(1) / m.group(2)
            job = JOBS.get(m.group(1))      # unknown after a restart: what is on disk is served
            if (job and job["status"] != "done") or not path.is_file():
                return self._send(404, {"error": "not ready"})
            ctype = {".mp4": "video/mp4", ".csv": "text/csv", ".json": "application/json"}[path.suffix]
            return self._send(200, path.read_bytes(), ctype)
        m = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/frames/([A-Za-z0-9_]+\.jpg)", url.path)
        if m:
            path = JOBS_DIR / m.group(1) / "frames" / m.group(2)
            if not path.exists():
                return self._send(404, {"error": "not found"})
            return self._send(200, path.read_bytes(), "image/jpeg")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/analyze":
            return self._refuse(404, "not found")
        if not self._authorised():
            return self._send(401, {"error": "bad or missing token"})     # nothing is read from a stranger
        q = parse_qs(url.query)
        sport = q.get("sport", [""])[0]
        if sport not in SPORTS:
            return self._refuse(400, "unknown sport")
        person_raw = q.get("person", ["auto"])[0]
        if person_raw != "auto" and not (person_raw.isdigit() and int(person_raw) >= 1):
            return self._refuse(400, "person must be 'auto' or a number from 1")
        arm, profile = q.get("arm", ["auto"])[0], q.get("profile", ["auto"])[0]
        if arm not in ARMS:
            return self._refuse(400, f"arm must be one of: {', '.join(ARMS)}")
        if profile not in PROFILES:
            return self._refuse(400, f"profile must be one of: {', '.join(PROFILES)}")
        mode = q.get("mode", ["auto"])[0]
        if mode not in SPORTS[sport]["modes"]:
            return self._refuse(400, f"mode must be one of: {', '.join(SPORTS[sport]['modes'])}")
        try:
            height = float(q["height"][0]) if "height" in q else None
        except ValueError:
            height = -1.0
        if height is not None and not HEIGHT_CM[0] <= height <= HEIGHT_CM[1]:
            return self._refuse(400, f"height must be between {HEIGHT_CM[0]:.0f} and {HEIGHT_CM[1]:.0f} cm")
        name = _clean_name(q.get("name", ["upload.mp4"])[0])
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return self._refuse(400, "empty upload")
        if length > MAX_UPLOAD:
            return self._send(413, {"error": "file too large (limit 300 MB)"})
        job_id = uuid.uuid4().hex
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir()
        src = job_dir / "input" / name     # an upload called annotated.mp4 must not collide with the output
        src.parent.mkdir()
        with open(src, "wb") as f:
            remaining = length
            while remaining:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "queued", "sport": sport, "person": person_raw, "filename": name,
                            "log": [], "summary": None, "review": None, "report": None}
        threading.Thread(target=run_job, args=(job_id, src, job_dir, sport, person_raw, arm, profile, mode, height),
                         daemon=True).start()
        self._send(202, {"job_id": job_id})


if __name__ == "__main__":
    if HOST not in ("127.0.0.1", "localhost") and not TOKEN:
        sys.exit("Refusing to listen on a public address without API_TOKEN set.")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Compute API on http://{HOST}:{PORT}  (auth: {'token' if TOKEN else 'off, localhost only'})", flush=True)
    print(f"CORS origins: {', '.join(sorted(ORIGINS))}", flush=True)
    server.serve_forever()
