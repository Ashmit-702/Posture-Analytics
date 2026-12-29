"""The Streamlit results page against a stubbed API: which view and which download buttons appear."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

HANDBALL = {
    "sport": "handball", "mode": "auto", "label": "Jump shot and shooting mechanics", "result": "analysed",
    "status": "identified", "conclusion": {"rating": "Measured only", "text": "Found 1 moment."},
    "player": {"person": 1, "reason": "clearest throw"}, "people": [{"number": 1}], "people_image": None,
    "events": [{"number": 1, "label": "Jump shot", "status": "detected", "seconds": 1.0, "image": None,
                "phases": [{"name": "release (estimated)", "start_seconds": 1.0, "end_seconds": 1.0}],
                "measurements": {"a": {"name": "Elbow", "value": 150, "unit": "deg", "reason": ""},
                                 "b": {"name": "Ball speed", "value": None, "unit": "m/s", "reason": "no ball model"}}}],
    "summary": {}, "video_quality": [], "supported": ["throws"], "unsupported": ["goal"], "disclaimer": "d",
}


def page(sport, **job):
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets["APP_PASSWORD"] = "x"
    at.session_state["authed"] = True
    at.session_state["sports"] = {k: {"label": k.title(), "focus": "f", "review": k == "basketball"}
                                  for k in ("basketball", "athletics", "handball")}
    base = {"sport": sport, "name": "clip", "images": {}, "review": None, "report": None, "video": b"v",
            "csv_bytes": b"c", "review_bytes": None,
            "summary": {"frames_total": 1, "frames_locked": 1, "frames_lost": 0, "metrics": {}}}
    at.session_state["job"] = {**base, **job}
    at.run()
    assert not at.exception
    return at


def buttons(at):
    return [b.proto.label for b in at.get("download_button")]


def test_handball_report_has_all_downloads_and_no_basketball_options():
    at = page("handball", report=HANDBALL, review_bytes=b"{}")
    assert buttons(at) == ["Download metrics.csv", "Download review.json", "Download annotated.mp4"]
    words = " ".join(str(e.value) for kind in (at.markdown, at.info, at.subheader, at.caption) for e in kind).lower()
    assert "wrist" not in words
    at.sidebar.radio[0].set_value("handball").run()     # no basketball options for handball
    assert [s.label for s in at.sidebar.selectbox] == []


@pytest.mark.parametrize("missing,expected", [
    ({}, ["Download metrics.csv", "Download annotated.mp4"]),
    ({"video": None}, ["Download metrics.csv"]),
    ({"video": None, "csv_bytes": None}, []),
])
def test_no_button_for_a_file_that_does_not_exist(missing, expected):
    assert buttons(page("athletics", **missing)) == expected
