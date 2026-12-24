"""Sport Tracker: Streamlit front end for the remote compute API (app/server.py).

Run:  streamlit run app/streamlit_app.py
Pick a sport, choose which person to follow, upload a clip, run the analysis.
Nothing is analysed here: clips are sent to the API and results are downloaded back.

Settings, from Streamlit secrets or else environment variables:
  API_BASE_URL   public HTTPS address of the compute API
  API_TOKEN      same value as the server's API_TOKEN
  APP_PASSWORD   password required to use this page
"""
import hmac
import os
import time
from urllib.parse import urlparse

import requests
import streamlit as st

POLL_SECONDS = 1.5
MAX_POLL_FAILURES = 10

RANGE = {"knee_L": (60, 180), "knee_R": (60, 180), "hip_L": (60, 180), "hip_R": (60, 180),
         "trunk_lean": (0, 60), "wrist_L": (120, 180), "wrist_R": (120, 180)}
LABELS = {"knee_L": "Left knee", "knee_R": "Right knee", "hip_L": "Left hip", "hip_R": "Right hip",
          "trunk_lean": "Trunk lean", "wrist_L": "Left wrist", "wrist_R": "Right wrist"}


class ApiError(Exception):
    """A message that is safe to show: it never contains the token or request headers."""

    def __init__(self, message, status=None, detail=""):
        super().__init__(message)
        self.status = status
        self.detail = detail


def setting(name):
    try:
        value = st.secrets[name]
    except (KeyError, FileNotFoundError):  # no such secret, or no secrets file at all
        value = os.environ.get(name, "")
    return str(value).strip()


def require_password():
    if st.session_state.get("authed"):
        return
    expected = setting("APP_PASSWORD")
    if not expected:
        st.error("APP_PASSWORD is not configured, so the app is locked.")
        st.stop()
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state["authed"] = True
            st.rerun()
        time.sleep(1)  # slow down guessing
        st.error("Wrong password.")
    st.stop()


def api(method, path, **kwargs):
    base = setting("API_BASE_URL").rstrip("/")
    token = setting("API_TOKEN")
    if not base or not token:
        raise ApiError("API_BASE_URL and API_TOKEN must both be configured.")
    url = urlparse(base)
    if url.scheme != "https" and url.hostname not in ("127.0.0.1", "localhost"):
        raise ApiError("API_BASE_URL must start with https://")
    headers = {"Authorization": f"Bearer {token}", "ngrok-skip-browser-warning": "1",
               **kwargs.pop("headers", {})}
    try:
        r = requests.request(method, base + path, headers=headers, timeout=(10, 300),
                             allow_redirects=False, **kwargs)
    except (requests.RequestException, ValueError):  # the original text can quote header values
        raise ApiError("Could not reach the analysis server. Check that the server and tunnel are running.") from None
    if r.status_code == 401:
        raise ApiError("The analysis server rejected the API token.", status=401)
    if not 200 <= r.status_code < 300:
        try:
            detail = str(r.json()["error"])
        except (ValueError, KeyError, TypeError):
            detail = ""
        raise ApiError(f"Server error {r.status_code}: {detail or 'is the server and tunnel running?'}",
                       status=r.status_code, detail=detail)
    return r


def api_json(method, path, **kwargs):
    try:
        return api(method, path, **kwargs).json()
    except ValueError:
        raise ApiError("The server sent an unreadable reply. Check API_BASE_URL.") from None


def wait_for_job(job_id, log_box):
    failures = 0
    while True:
        try:
            job = api_json("GET", f"/api/jobs/{job_id}")
            failures = 0
        except ApiError as e:
            failures += 1
            if e.status == 401 or e.detail == "unknown job" or failures >= MAX_POLL_FAILURES:
                raise
        else:
            log_box.code("\n".join(job["log"][-60:]))
            if job["status"] in ("done", "failed"):
                return job
        time.sleep(POLL_SECONDS)


def download_results(job_id, sport, job):
    base = f"/api/jobs/{job_id}"
    review = job["review"]
    images = {}
    for issue in (review or {}).get("issues", []):
        for f in issue["frames"]:
            if f["image"] not in images:
                images[f["image"]] = api("GET", f"{base}/{f['image']}").content
    try:
        csv_bytes = api("GET", f"{base}/metrics.csv").content
    except ApiError as e:
        if e.detail != "not ready":
            raise
        csv_bytes = b""
    return {"sport": sport, "summary": job["summary"], "review": review, "images": images,
            "video": api("GET", f"{base}/annotated.mp4").content, "csv_bytes": csv_bytes}


def finish_pending_job():
    """Follow the submitted job to the end. Survives reruns, so a clip is never sent twice."""
    pending = st.session_state["pending"]
    error, keep = None, False
    with st.status("Analysing…", expanded=True) as status:
        log_box = st.empty()
        try:
            job = wait_for_job(pending["id"], log_box)
            if job["status"] == "failed":
                error = job["log"][-1] if job["log"] else "analysis failed"
            else:
                st.session_state["job"] = download_results(pending["id"], pending["sport"], job)
                status.update(label="Done", state="complete", expanded=False)
        except ApiError as e:
            if e.detail == "unknown job":
                error = "The server no longer has this job (it probably restarted). Run the analysis again."
            else:
                error, keep = str(e), True
        if error:
            status.update(label=f"Failed: {error}", state="error")
    if not keep:
        del st.session_state["pending"]
    if error:
        if keep:
            st.button("Retry")  # any rerun picks the job up again
        st.stop()


def show_results(job):
    s = job["summary"]
    r = job["review"]
    st.subheader(f"Results: {st.session_state['sports'][job['sport']]['label']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Frames", s["frames_total"])
    c2.metric("Target followed in", f"{s['frames_locked']} frames")
    c3.metric("Target lost", f"{s['frames_lost']} frames",
              help="Frames where the followed person could not be matched. No measurements are taken there.")
    cols = st.columns(4)
    for i, (key, stt) in enumerate(s["metrics"].items()):
        lo, hi = RANGE.get(key, (0, 180))
        with cols[i % 4]:
            st.metric(LABELS.get(key, key), f"{stt['mean']:.0f}°",
                      help=f"min {stt['min']:.0f}° · max {stt['max']:.0f}°")
            st.progress(min(1.0, max(0.0, (stt["mean"] - lo) / (hi - lo))))

    st.subheader("Annotated video")
    st.caption("Yellow box = the followed person. Other people are dimmed. Red = posture at fault, green = target.")
    st.video(job["video"], format="video/mp4")
    st.download_button("Download metrics.csv", job["csv_bytes"], file_name="metrics.csv", mime="text/csv")

    if r:
        st.subheader("Shooting form review")
        rel = r["release"]
        rel_text = (f" At release (frame {rel['frame']}, about {rel['seconds']} s): elbow {rel['elbow_angle']}°, "
                    f"wrist {rel['wrist_flex']}°, body lean {rel['trunk_lean']}°." if rel else "")
        st.write(f"{r['flagged_frames']} of {r['usable_frames']} clear frames need a correction.{rel_text}")
        for issue in r["issues"]:
            tag = "No problem found" if not issue["count"] else (
                f"{issue['severity']} · flagged in {issue['count']} frame{'s' if issue['count'] != 1 else ''}")
            with st.expander(f"{issue['title']} — {tag}", expanded=issue["count"] > 0):
                st.write(f"**What it means:** {issue['why']}")
                st.write(f"**What to do:** {issue['fix']}")
                if issue["frames"]:
                    thumbs = st.columns(min(3, len(issue["frames"])))
                    for col, f in zip(thumbs, issue["frames"]):
                        col.image(job["images"][f["image"]],
                                  caption=f"Frame {f['frame']} (about {f['seconds']} s): red = fault, green = target")
        st.caption(r["disclaimer"])


st.set_page_config(page_title="Sport Tracker", page_icon="🏃", layout="wide")
require_password()

if "sports" not in st.session_state:
    try:
        st.session_state["sports"] = api_json("GET", "/api/sports")
    except ApiError as e:
        st.error(str(e))
        st.button("Retry")
        st.stop()
SPORTS = st.session_state["sports"]

with st.sidebar:
    st.title("Sport Tracker")
    st.caption("Pose tracking · RTMW whole-body")
    sport = st.radio("Sport", list(SPORTS), format_func=lambda k: SPORTS[k]["label"])
    st.info(SPORTS[sport]["focus"])
    person = st.number_input(
        "Person to follow", min_value=0, max_value=10, value=0,
        help="0 = automatic: the largest, most central person on first sight. "
             "1, 2, … = the Nth person in that ranking, when several people are in the clip.")

st.header("Upload a clip")
upload = st.file_uploader("Video (.mp4, .webm, .ogv)", type=["mp4", "webm", "ogv"])
run = st.button("Run analysis", type="primary", disabled=upload is None)

if run and upload is not None:
    st.session_state.pop("pending", None)
    try:
        with st.spinner("Uploading…"):
            reply = api_json("POST", "/api/analyze",
                             params={"sport": sport, "person": "auto" if person == 0 else person,
                                     "name": upload.name},
                             data=upload.getvalue(),
                             headers={"Content-Type": "application/octet-stream"})
    except ApiError as e:
        st.error(f"Upload failed. {e}")
        st.stop()
    st.session_state["pending"] = {"id": reply["job_id"], "sport": sport}

if "pending" in st.session_state:
    finish_pending_job()

if "job" in st.session_state:
    show_results(st.session_state["job"])
else:
    st.write("Choose a sport, upload a clip and press **Run analysis**.")
