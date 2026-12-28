"""Frame rate, ball evidence for kicks, and athletics runner following.

The ball positions here are made up: these tests check the decision rules, not the ball detector.
"""
import csv
import json
import subprocess

import numpy as np
import pytest

from test_sports import full, kicker, runner_frames, standing       # also sets sys.path
from test_basketball import FakeModel, video
from analysis import ball, football
from analysis.gait import step_peaks
from pipeline import analyse as analyse_mod
from pipeline import ball as ball_model
from pipeline.video import constant_rate, frame_rate, frame_times, variable_rate
from sim import clip_of


# ---- frame rate ----

def times(fps, n=60):
    return [1000.0 * i / fps for i in range(n)]


@pytest.mark.parametrize("header,real,expected", [
    (600.0, 29.76, 29.76),      # jump clip: every time rule was 20 times off
    (30000.0, 30.3, 30.3),
    (25000.0, 25.0, 25.0),
    (29.97, 29.97, 29.97),      # a good header is kept exactly
    (59.98, 59.39, 59.98),
])
def test_frame_rate_follows_the_timestamps_when_the_header_is_wrong(header, real, expected):
    assert frame_rate(header, times(real)) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("header,stamps,expected", [(25.0, [], 25.0), (0.0, [0.0] * 60, 30.0), (30000.0, [], 30.0)])
def test_frame_rate_without_usable_timestamps(header, stamps, expected):
    assert frame_rate(header, stamps) == expected


def test_even_timestamps_are_left_alone_and_uneven_ones_are_not():
    assert variable_rate(times(30.0)) is None and variable_rate(times(23.976, 500)) is None
    assert variable_rate([0.0] * 60) is None                            # no usable timestamps
    slow_end = times(30.0, 90) + [3000.0 + 1000.0 * i / 15 for i in range(75)]
    assert variable_rate(slow_end) == pytest.approx(30.0, abs=0.5)


def test_a_variable_rate_file_is_resampled_to_its_real_duration(tmp_path):
    """Events in such a file were reported up to 1.3 s from where they happen."""
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    src = tmp_path / "vfr.mp4"
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30:duration=8",
                    "-vf", "select='lt(n,90)+not(mod(n,2))'", "-fps_mode", "vfr", str(src)], check=True)
    out = constant_rate(src, tmp_path / "copy")
    stamps = frame_times(out)[1]
    assert variable_rate(stamps) is None
    assert stamps[-1] / 1000 == pytest.approx(frame_times(src)[1][-1] / 1000, abs=0.1)
    steady = tmp_path / "cfr.mp4"
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30:duration=3",
                    str(steady)], check=True)
    assert constant_rate(steady, tmp_path / "copy2") is None


def test_a_ball_that_flies_off_the_legs_is_a_take_off():
    lower = {f: (80.0, 300.0, 140.0, 400.0) for f in range(40)}            # torso 100 px
    where = lambda f: (110.0 + max(0, f - 20) * 60.0, 395.0)                 # still, then 18 torso/s
    found = ball.takeoffs({f: [(0.8, *where(f))] for f in range(10, 30)}, lower, 100.0, 30.0)
    assert [f for f, _ in found] == [20]


def test_a_resting_rolling_or_passing_ball_is_no_take_off():
    lower = {f: (80.0, 300.0, 140.0, 400.0) for f in range(40)}
    resting = {f: [(0.8, 110.0, 395.0)] for f in range(10, 30)}
    passing = {f: [(0.8, -500.0 + 40.0 * f, 395.0)] for f in range(10, 30)}  # fast, but it never changes course
    dribble = {f: [(0.8, 110.0 + max(0, f - 20) * 10.0, 395.0)] for f in range(10, 30)}
    for balls in (resting, passing, dribble, {}):
        assert ball.takeoffs(balls, lower, 100.0, 30.0) == []


def test_a_camera_estimate_error_is_no_take_off():
    """A panning camera can be mis-estimated; the ball and the player then both seem to jump."""
    shift = lambda f: max(0, f - 20) * 60.0
    lower = {f: (80.0 + shift(f), 300.0, 140.0 + shift(f), 400.0) for f in range(40)}
    assert ball.takeoffs({f: [(0.8, 110.0 + shift(f), 395.0)] for f in range(10, 30)}, lower, 100.0, 30.0) == []


def test_the_release_is_the_last_frame_the_ball_is_at_the_hand():
    hands = {f: [(100.0, 100.0)] for f in range(60)}
    flight = {f: [(0.8, 100.0, 100.0 - max(0, f - 30) * 40.0)] for f in range(15, 45)}   # torso 100 px
    assert ball.release(flight, hands, 100.0, 27, 30.0) == 30      # the arm estimate was 3 frames early
    held = {f: [(0.8, 100.0, 100.0)] for f in range(15, 45)}
    assert ball.release(held, hands, 100.0, 27, 30.0) is None      # never leaves
    assert ball.release({}, hands, 100.0, 27, 30.0) is None
    vanishes = {f: [(0.8, 100.0, 100.0)] for f in range(15, 31)}
    assert ball.release(vanishes, hands, 100.0, 27, 30.0) is None  # not seeing it is no evidence
    caught_again = {**flight, **{f: [(0.8, 100.0, 100.0)] for f in range(45, 52)}}
    assert ball.release(caught_again, hands, 100.0, 27, 30.0) == 30


def test_steps_are_counted_from_the_front_and_jitter_adds_none():
    t = np.arange(60) / 30.0
    running = 0.4 * np.sin(2 * np.pi * 1.5 * t)                    # 180 steps a minute
    peaks = step_peaks(running)
    assert np.diff([i for i, _ in peaks]) == pytest.approx(10, abs=1)
    assert step_peaks(running + 0.05 * (-1.0) ** np.arange(60)) and len(step_peaks(0.05 * (-1.0) ** np.arange(60))) == 0


# ---- ball evidence ----

FPS, STRIKE, TORSO = 30.0, 40, 100.0
FOOT = {f: [(500.0 + 40 * (f - STRIKE), 800.0)] for f in range(STRIKE - 2, STRIKE + 6)}
SPOT = (0.9, 520.0, 800.0)


def balls(after):
    """A ball at SPOT up to the strike; `after(f)` gives the detections of later frames."""
    first, last = ball.window(STRIKE, FPS)
    return {f: [SPOT] if f <= STRIKE else after(f) for f in range(first, last + 1)}


@pytest.mark.parametrize("after,status", [
    (lambda f: [(0.8, 520.0 + 60 * (f - STRIKE), 700.0)], "left_foot"),
    (lambda f: [], "left_foot"),                   # hit out of the picture
    (lambda f: [SPOT], "stayed"),                  # practice swing over a ball
    (lambda f: [SPOT] if f % 3 == 0 else [], "unclear"),
])
def test_ball_after_the_strike(after, status):
    assert ball.judge(balls(after), FOOT, STRIKE, TORSO, FPS)["status"] == status


def test_a_ball_rolling_past_is_not_taken_for_a_kicked_one():
    """Seen on kick.mp4: a slowly rolling ball near a swinging foot counted as leaving it."""
    first, last = ball.window(STRIKE, FPS)
    rolling = {f: [(0.9, 520.0 + 8 * (f - STRIKE), 800.0)] for f in range(first, last + 1)}
    assert ball.judge(rolling, FOOT, STRIKE, TORSO, FPS)["status"] == "stayed"
    kicked = {f: found if f <= STRIKE else [(0.9, 520.0 + 90 * (f - STRIKE), 650.0)] for f, found in rolling.items()}
    assert ball.judge(kicked, FOOT, STRIKE, TORSO, FPS)["status"] == "left_foot"


def test_one_weak_sighting_that_vanishes_is_not_a_kicked_ball():
    """Seen on kick.mp4 person 6: a single 0.29 detection made a swing without a ball "left_foot"."""
    first, last = ball.window(STRIKE, FPS)
    once = {f: [(0.29, 520.0, 800.0)] if f == STRIKE - 3 else [] for f in range(first, last + 1)}
    assert ball.judge(once, FOOT, STRIKE, TORSO, FPS)["status"] == "unclear"


def test_no_ball_and_a_ball_elsewhere_are_not_support():
    first, last = ball.window(STRIKE, FPS)
    frames = range(first, last + 1)
    assert ball.judge({f: [] for f in frames}, FOOT, STRIKE, TORSO, FPS)["status"] == "not_seen"
    far = {f: [(0.9, 1500.0, 800.0)] for f in frames}
    assert ball.judge(far, FOOT, STRIKE, TORSO, FPS)["status"] == "not_at_foot"


def with_ball(status, *people, **kw):
    def check(players):
        for p in players:
            for k in p.kicks:
                ball.apply(k, {"status": status, "text": ball.TEXT[status], "ball_moves_frame": None})
    return football.analyse_people(clip_of(*people), ball_check=check, **kw)


def test_only_a_ball_leaving_the_foot_keeps_a_kick_clear():
    assert with_ball("left_foot", kicker())["kicks"][0]["status"] == "detected"
    for status in ("stayed", "not_seen", "not_at_foot", "unclear"):
        kick = with_ball(status, kicker())["kicks"][0]
        assert kick["status"] == "uncertain" and kick["contact_confirmed"] is False


def test_the_player_whose_ball_moved_is_chosen():
    def check(players):
        for p in players:
            for k in p.kicks:
                status = "left_foot" if p.track.id == 2 else "not_seen"
                ball.apply(k, {"status": status, "text": "", "ball_moves_frame": None})
    r = football.analyse_people(clip_of(kicker(at=300), kicker(at=900)), ball_check=check)
    assert r["status"] == "identified" and r["pick"].track.id == 2


def test_without_a_ball_model_nothing_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("POSTURE_BALL_MODEL", str(tmp_path / "absent.onnx"))
    assert ball_model.model_path() is None
    r = football.analyse_people(clip_of(kicker()))
    assert r["kicks"][0]["status"] == "detected" and "ball" not in r["kicks"][0] and not r["ball_checked"]


# ---- athletics ----

def test_athletics_follows_the_runner_not_the_larger_bystander(tmp_path):
    n = 75
    bystander = [(kp * 1.4 - [200, 150], sc) for kp, sc in standing(n, at=600)]
    moving = [(kp * 0.8 + [0, 40], sc) for kp, sc in runner_frames(n)]
    src = video(tmp_path / "in.mp4", n)
    res = analyse_mod.analyse(src, tmp_path / "out", model=FakeModel(bystander, moving), log=lambda m: None,
                              sport="athletics")
    review = json.loads((tmp_path / "out" / "review.json").read_text(encoding="utf-8"))
    assert review["schema"] == "athletics-1" and review["runners_seen"] == 1 and review["running"]["steps"] >= 5
    assert res["review"]["sport"] == "athletics" and "kicks" not in review
    with open(tmp_path / "out" / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["frame", "locked", "valid", "knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "sport"]
    assert sum(r["locked"] == "1" for r in rows) == n


def test_athletics_without_running_has_no_report(tmp_path):
    res, out, _ = full(tmp_path, standing(30, at=320), sport="athletics")
    assert res["review"] is None and not (out / "review.json").exists()
