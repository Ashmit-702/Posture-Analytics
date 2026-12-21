"""Sport Tracker: Streamlit front end (local).

Run:  streamlit run app/streamlit_app.py
Pick a sport, choose which person to follow, upload a clip, run the analysis.
"""
import uuid
import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from runner import SPORTS, run_pipeline  # noqa: E402

JOBS_DIR = APP / "jobs"
JOBS_DIR.mkdir(exist_ok=True)

RANGE = {"knee_L": (60, 180), "knee_R": (60, 180), "hip_L": (60, 180), "hip_R": (60, 180),
         "trunk_lean": (0, 60), "wrist_L": (120, 180), "wrist_R": (120, 180)}
LABELS = {"knee_L": "Left knee", "knee_R": "Right knee", "hip_L": "Left hip", "hip_R": "Right hip",
          "trunk_lean": "Trunk lean", "wrist_L": "Left wrist", "wrist_R": "Right wrist"}


def show_results(job):
    s = job["summary"]
    r = job["review"]
    st.subheader(f"Results: {SPORTS[job['sport']]['label']}")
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
    st.video(str(job["video"]))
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
                        col.image(str(job["dir"] / f["image"]),
                                  caption=f"Frame {f['frame']} (about {f['seconds']} s): red = fault, green = target")
        st.caption(r["disclaimer"])


st.set_page_config(page_title="Sport Tracker", page_icon="🏃", layout="wide")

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
    job_id = uuid.uuid4().hex
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir()
    src = job_dir / Path(upload.name).name
    src.write_bytes(upload.getbuffer())
    lines = []
    with st.status("Analysing…", expanded=True) as status:
        log_box = st.empty()

        def log(msg):
            lines.append(msg)
            log_box.code("\n".join(lines[-60:]))

        try:
            summary, review = run_pipeline(src, job_dir, sport, "auto" if person == 0 else person, log=log)
            status.update(label="Done", state="complete", expanded=False)
        except Exception as e:  # show the failure instead of a blank page
            status.update(label=f"Failed: {e}", state="error")
            st.stop()
    st.session_state["job"] = {
        "sport": sport, "summary": summary, "review": review, "dir": job_dir,
        "video": job_dir / "annotated.mp4",
        "csv_bytes": (job_dir / "metrics.csv").read_bytes() if (job_dir / "metrics.csv").exists() else b"",
    }

if "job" in st.session_state:
    show_results(st.session_state["job"])
else:
    st.write("Choose a sport, upload a clip and press **Run analysis**.")
