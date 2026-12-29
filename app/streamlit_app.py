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


def optional_file(path):
    """The file's bytes, or None when the server does not have it."""
    try:
        return api("GET", path).content
    except ApiError as e:
        if e.status == 404 and e.detail in ("not ready", "not found"):
            return None
        raise


def download_results(job_id, sport, job):
    base = f"/api/jobs/{job_id}"
    review = job.get("review")           # basketball
    report = job.get("report")           # other sports with a report
    data = review or report or {}
    wanted = [f["image"] for f in data.get("wrong_frames", []) + data.get("correct_frames", []) + data.get("events", [])
              if f.get("image")]
    if data.get("people_image"):
        wanted.append(data["people_image"])
    images = {name: optional_file(f"{base}/{name}") for name in wanted}
    return {"sport": sport, "summary": job["summary"], "review": review, "report": report, "images": images,
            "name": os.path.splitext(job.get("filename") or "clip")[0],
            "video": optional_file(f"{base}/annotated.mp4"), "csv_bytes": optional_file(f"{base}/metrics.csv"),
            "review_bytes": optional_file(f"{base}/review.json")}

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


STATE_TEXT = {"issue": "Possible issue", "occasional_issue": "Possible issue in some shots",
              "no_issue": "No issue found", "insufficient_evidence": "Too close to call",
              "not_assessed": "Not assessed", "not_applicable": "Not used for this shot type"}


def _event_text(e):
    if e["frame"] is None:
        return f"not identified: {e['note']}"
    return f"{e['seconds']} s, frame {e['frame']} ({e['status']}, confidence {100 * e['confidence']:.0f}%)"


def show_shot(shot):
    kind = shot["type"].replace("_", " ")
    status = "" if shot["status"] == "detected" else " · UNCERTAIN, not judged"
    title = f"Shot {shot['number']} · {shot['start_seconds']}–{shot['end_seconds']} s · {kind}{status}"
    with st.expander(title, expanded=shot["number"] == 1):
        st.caption(f"Detection confidence {100 * shot['confidence']:.0f}%. {shot['type_note']}. "
                   f"Camera view: {shot['view'] or 'not determined'}.")
        st.table([{"Moment": k.replace("_", " "), "Result": _event_text(e)} for k, e in shot["events"].items()])
        done = [m for m in shot["measurements"] if m["value"] is not None]
        if done:
            st.write("**Measurements** (angles in the picture, not 3D joint angles)")
            st.table([{"Measurement": m["name"], "Value": f"{m['value']} {m['unit']}",
                       "Clear frames": f"{100 * m['coverage']:.0f}%"} for m in done])
        missing = [f"- {m['name']}: {m['reason']}" for m in shot["measurements"] if m["value"] is None]
        if missing:
            st.write("**Not measured**")
            st.markdown("\n".join(missing))


def show_video(job, caption):
    st.subheader("Annotated video")
    if job["video"] is None:
        st.warning("The server has no annotated video for this job.")
        return
    st.caption(caption)
    st.video(job["video"], format="video/mp4")


def show_downloads(job):
    """A button only for each file that exists."""
    files = [("metrics.csv", job["csv_bytes"], "text/csv"), ("review.json", job["review_bytes"], "application/json"),
             ("annotated.mp4", job["video"], "video/mp4")]
    files = [f for f in files if f[1] is not None]
    if files:
        for column, (name, data, mime) in zip(st.columns(len(files)), files):
            column.download_button(f"Download {name}", data, file_name=f"{job['name']}_{name}", mime=mime)


def show_measurements(measurements):
    done = [m for m in measurements.values() if m["value"] is not None]
    if done:
        st.table([{"Measurement": m["name"], "Value": f"{m['value']} {m['unit']}"} for m in done])
    missing = [f"- {m['name']}: {m['reason']}" for m in measurements.values() if m["value"] is None]
    if missing:
        st.write("**Not measured**")
        st.markdown("\n".join(missing))


def show_events(job):
    r, images = job["report"], job["images"]
    c = r["conclusion"]
    (st.info if r["result"] == "analysed" else st.warning)(f"**{c['rating']}.** {c['text']}")
    cols = st.columns(3)
    cols[0].metric("Mode", r["label"])
    cols[1].metric("Moments found", len(r["events"]))
    cols[2].metric("Athlete", f"person {r['player']['person']}" if r["player"]["person"] else "not identified",
                   help=r["player"]["reason"])
    if r["people_image"] and images.get(r["people_image"]) and (len(r["people"]) > 1 or not r["player"]["person"]):
        with st.expander("People in the clip", expanded=not r["player"]["person"]):
            st.image(images[r["people_image"]])
            st.caption("To analyse somebody else, enter their number under 'Person to follow' and run again.")
    show_video(job, "Yellow box = the followed athlete. Releases and take-offs are estimates; posture cues are experimental.")
    show_downloads(job)
    for f in r["video_quality"]:
        st.write(f"**{f['topic'].capitalize()}:** {f['text']} {f['advice']}")
    if r["summary"]:
        st.subheader("Whole clip")
        show_measurements(r["summary"])
    for e in r["events"]:
        with st.expander(f"{e['number']}. {e['label']} · {e['seconds']} s · {e['status']}", expanded=e["number"] == 1):
            if e.get("note"):
                st.caption(f"Why {e['status']}: {e['note']}.")
            if e["image"] and images.get(e["image"]):
                st.image(images[e["image"]])
            if e["phases"]:
                st.table([{"Phase": p["name"], "From (s)": p["start_seconds"], "To (s)": p["end_seconds"]} for p in e["phases"]])
            show_measurements(e["measurements"])
    with st.expander("What this analysis can and cannot measure"):
        st.markdown("**Supported**\n" + "\n".join(f"- {x}" for x in r["supported"]))
        st.markdown("**Not supported**\n" + "\n".join(f"- {x}" for x in r["unsupported"]))
    st.caption(r["disclaimer"])


def show_athletics(job):
    r, run = job["report"], job["report"]["running"]
    st.info(f"**{r['conclusion']['rating']}.** {r['conclusion']['text']}")
    cols = st.columns(3)
    cols[0].metric("Running steps", run["steps"])
    cols[1].metric("Camera view", run["view"] or "unclear")
    cols[2].metric("Athlete seen in", f"{r['player']['seen_in_frames']} frames", help=r["player"]["reason"])
    show_video(job, "Yellow box = the followed athlete. Angles are angles in the picture.")
    show_downloads(job)
    for f in r["video_quality"]:
        st.write(f"**{f['topic'].capitalize()}:** {f['text']} {f['advice']}")
    st.subheader(f"Running, {run['start_seconds']}–{run['end_seconds']} s")
    show_measurements(run["measurements"])
    sprint = r.get("sprint")
    if sprint:
        st.subheader("Sprint")
        show_measurements(sprint["measurements"])
        for p in sprint["phases"]:
            with st.expander(f"{p['name']} · {p['start_seconds']}–{p['end_seconds']} s"):
                show_measurements(p["measurements"])
    with st.expander("What this analysis can and cannot measure"):
        st.markdown("**Supported**\n" + "\n".join(f"- {x}" for x in r["supported"]))
        st.markdown("**Not supported**\n" + "\n".join(f"- {x}" for x in r["unsupported"]))
    st.caption(r["disclaimer"])


def show_basketball(job):
    r, images = job["review"], job["images"]
    who, c, q = r["shooter"], r["conclusion"], r["video_quality"]
    if r["status"] in ("identified", "manual", "only_person"):
        st.info(f"**{c['rating']}.** {c['text']}")
    else:
        st.warning(f"**No verdict.** {c['text']}")
    cols = st.columns(4)
    cols[0].metric("Clear shots", r["shots_detected"], help=f"{r['shots_uncertain']} more were uncertain")
    cols[1].metric("Shooter", {"identified": f"{100 * who['confidence']:.0f}% sure", "manual": "chosen by you",
                               "only_person": "only person"}.get(r["status"], "not identified"), help=who["reason"])
    cols[2].metric("Shooting arm", r["shooting_arm"] or "undecided", help=r["arm"]["reason"])
    cols[3].metric("Checks judged", f"{r['coverage']['checks_judged']} of {r['coverage']['checks_possible']}")
    if r["people_image"] and (len(r["people"]) > 1 or not who["person"]):
        with st.expander("People in the clip", expanded=not who["person"]):
            st.image(images[r["people_image"]])
            st.caption("To analyse somebody else, enter their number under 'Person to follow' and run again.")

    show_video(job, "Yellow box = the shooter. The bar at the bottom shows the shots and phases; red = estimated release.")
    show_downloads(job)

    if q["findings"]:
        with st.expander(f"Video quality: {q['rating']}", expanded=q["rating"] == "unsuitable"):
            for f in q["findings"]:
                st.write(f"**{f['topic'].capitalize()}:** {f['text']} {f['advice']}")
    if r["shots"]:
        st.subheader("Shots")
        for shot in r["shots"]:
            show_shot(shot)
        st.subheader("Form checks")
        for i in r["issues"]:
            tag = STATE_TEXT[i["state"]]
            if i["assessed_shots"]:
                tag += f" · {i['count']} of {i['assessed_shots']} judged shots"
            with st.expander(f"{i['check'].capitalize()} — {tag}", expanded=i["count"] > 0):
                if i["reason"]:
                    st.write(f"Reason: {i['reason']}.")
                if i["count"]:
                    st.write(f"**{i['title']}.** {i['why']}")
                    st.write(f"**What to do:** {i['fix']}")
                st.caption(f"Experimental limit: {i['target']}. {i['basis']} "
                           + " ".join(f"[{s['title']}]({s['url']})" for s in i["sources"]))
        for title, frames in (("Moments with a possible issue", r["wrong_frames"]),
                              ("Moments where a check found no issue", r["correct_frames"])):
            if frames:
                st.subheader(title)
                thumbs = st.columns(3)
                for n, f in enumerate(frames):
                    thumbs[n % 3].image(images[f["image"]], caption=f"Shot {f['shot']}, {f['seconds']} s, frame {f['frame']}")
        if c["exercises"]:
            st.subheader("Suggested exercises")
            for e in c["exercises"]:
                st.write(f"- **{e['for']}:** {e['drill']}")
    st.caption(r["disclaimer"])


def show_results(job):
    s = job["summary"]
    r = job["review"]
    st.subheader(f"Results: {st.session_state['sports'][job['sport']]['label']}")
    if r:
        return show_basketball(job)
    if job["report"]:
        return show_events(job) if "events" in job["report"] else show_athletics(job)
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

    show_video(job, "Yellow box = the followed person. Other people are dimmed. Angles are measured, not judged.")
    show_downloads(job)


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
    modes = SPORTS[sport].get("modes", {})
    mode = st.selectbox("What to analyse", list(modes), format_func=modes.get, key=f"mode_{sport}") if modes else "auto"
    form = SPORTS[sport]["review"] and mode == "auto"       # basketball form review
    person = st.number_input(
        "Person to follow", min_value=0, max_value=30, value=0,
        help="0 = automatic: whoever makes the shooting motion. If that is not clear, nobody is analysed and "
             "the result shows numbered people to choose from." if form else
             "0 = automatic: whoever runs, else the largest, most central person on first sight."
             if sport == "athletics" and mode == "auto" else
             "0 = automatic: whoever clearly makes the movement. If that is not clear, nobody is analysed and the "
             "result shows numbered people to choose from.")
    arm = st.selectbox("Shooting arm", ["auto", "right", "left"]) if form else "auto"
    profile = st.selectbox("Kind of shot", ["auto", "jump_shot", "free_throw", "layup"],
                           format_func=lambda p: p.replace("_", " ")) if form else "auto"
    height = st.number_input("Athlete height, cm (optional, 0 = unknown)", min_value=0, max_value=250, value=0,
                             help="Recorded with the result. Metres need camera calibration.") if not SPORTS[sport]["review"] else 0

st.header("Upload a clip")
upload = st.file_uploader("Video (.mp4, .webm, .ogv)", type=["mp4", "webm", "ogv"])
run = st.button("Run analysis", type="primary", disabled=upload is None)

if run and upload is not None:
    st.session_state.pop("pending", None)
    try:
        with st.spinner("Uploading…"):
            reply = api_json("POST", "/api/analyze",
                             params={"sport": sport, "person": "auto" if person == 0 else person,
                                     "arm": arm, "profile": profile, "name": upload.name, "mode": mode,
                                     **({"height": height} if height >= 100 else {})},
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
