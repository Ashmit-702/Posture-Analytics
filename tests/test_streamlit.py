"""The Streamlit results page against a stubbed API: which view and which download buttons appear."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

FOOTBALL = {
    "sport": "football", "result": "analysed", "status": "identified",
    "conclusion": {"rating": "Measured only", "text": "Found 1 kick."},
    "player": {"person": 1, "reason": "clearest kick"}, "people": [{"number": 1}], "people_image": None,
    "kicks": [{"number": 1, "kicking_leg": "right", "status": "detected", "confidence": 0.9, "strike_seconds": 1.0,
               "image": None, "phases": [{"name": "strike (estimated)", "start_seconds": 1.0, "end_seconds": 1.0}],
               "measurements": {"a": {"name": "Knee", "value": 20, "unit": "deg", "reason": ""},
                                "b": {"name": "Hip", "value": None, "unit": "deg", "reason": "hidden"}}}],
    "running": None, "video_quality": [], "supported": ["kicks"], "unsupported": ["ball contact"], "disclaimer": "d",
}


def page(sport, **job):
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets["APP_PASSWORD"] = "x"
    at.session_state["authed"] = True
    at.session_state["sports"] = {k: {"label": k.title(), "focus": "f", "review": k == "basketball"}
                                  for k in ("basketball", "football", "athletics")}
    base = {"sport": sport, "name": "clip", "images": {}, "review": None, "report": None, "video": b"v",
            "csv_bytes": b"c", "review_bytes": None,
            "summary": {"frames_total": 1, "frames_locked": 1, "frames_lost": 0, "metrics": {}}}
    at.session_state["job"] = {**base, **job}
    at.run()
    assert not at.exception
    return at


def buttons(at):
    return [b.proto.label for b in at.get("download_button")]


def test_football_report_has_all_downloads_and_no_basketball_text():
    at = page("football", report=FOOTBALL, review_bytes=b"{}")
    assert buttons(at) == ["Download metrics.csv", "Download review.json", "Download annotated.mp4"]
    words = " ".join(str(e.value) for kind in (at.markdown, at.info, at.subheader, at.caption) for e in kind).lower()
    assert "shooting" not in words and "wrist" not in words
    at.sidebar.radio[0].set_value("football").run()     # no basketball options for football
    assert [s.label for s in at.sidebar.selectbox] == []


@pytest.mark.parametrize("missing,expected", [
    ({}, ["Download metrics.csv", "Download annotated.mp4"]),
    ({"video": None}, ["Download metrics.csv"]),
    ({"video": None, "csv_bytes": None}, []),
])
def test_no_button_for_a_file_that_does_not_exist(missing, expected):
    assert buttons(page("athletics", **missing)) == expected
