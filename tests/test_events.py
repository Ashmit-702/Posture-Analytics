"""Dribbling, defence, handball, sprint, jumps and throws on synthetic people.

These check the rules of each analysis. They say nothing about accuracy on real footage.
"""
import json

from sim_legs import full, pose, runner_frames, standing       # also sets sys.path

import numpy as np
import sys
from pathlib import Path

import pytest

import server
from analysis import events as E
from analysis.motion import Motion, jumps, throws
from analysis.signals import Body
from sim import clip_of, ramp
from test_sports import api       # noqa: F401  (fixture)

STAND = [(3, 5), (-3, 5)]


def motion_of(frames, fps=30.0):
    return Motion(Body(dict(enumerate(frames)), fps, 0, len(frames) - 1, 2000, 720))


def run(sport, mode, *people, person="auto", **kw):
    height, ball = kw.pop("height", None), kw.pop("ball", None)
    return E.analyse(clip_of(*people, w=2000, **kw), sport, mode, person, height, ball)


def value(event, key):
    return event["measurements"][key]["value"]


def thrower(n=75, release=40, at=600.0, jump=False, seed=0):
    """Right arm: hands low, cocked behind the head, then whipped forward and up. With jump, airborne at release."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        up = ramp(t, release - 25, release - 12)
        go = ramp(t, release - 4, release + 3)
        down = ramp(t, release + 14, release + 26)
        back, high = np.array([-55.0, 25.0]), np.array([90.0, 55.0])
        rest = np.array([5.0, -100.0])
        hand = rest + (back - rest) * up + (high - back) * go + (rest - high) * down
        lift = 0.0
        if jump and release - 9 <= t <= release + 7:
            lift = 90 * np.sin(np.pi * (t - (release - 10)) / 18)
        out.append(pose(at, STAND, rng=rng, hands=((-2, -100), tuple(hand)), lift=lift))
    return out


def dribbler(n=90, period=18, hand=1, at=600.0, switch=None, seed=0):
    """One hand pumping below the chest; from frame `switch` on, the other hand."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        side = hand if switch is None or t < switch else 1 - hand
        hands = [(5, -100), (5, -100)]
        hands[side] = (35, -75 - 30 * np.cos(2 * np.pi * t / period))
        out.append(pose(at, [(15, 35), (-10, 30)], rng=rng, hands=tuple(hands)))
    return out


def defender(n=90, at=600.0, move_at=None, seed=0):
    """Crouched with the feet apart; from move_at on, sliding to the right with the arms going up."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        going = 0 if move_at is None else max(0, t - move_at)
        x = at + 5.0 * min(going, 20)
        up = 0 if move_at is None else ramp(t, move_at, move_at + 6)
        low, high = -60 + 100 * up, -55 + 95 * up      # hands held apart, as a defender does
        out.append(pose(x, [(35, 60), (-25, 20)], rng=rng, hands=((-35, low), (75, high))))
    return out


def jumper(n=90, takeoff=45, air=18, speed=8.0, height=110.0, seed=0):
    """Runs up, leaves the ground at `takeoff` and lands `air` frames later."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        x = 150 + speed * min(t, takeoff + air + 4)
        lift, legs = 0.0, STAND
        if takeoff < t < takeoff + air:
            u = (t - takeoff) / air
            lift = height * 4 * u * (1 - u)          # free flight is a parabola
            legs = [(40, 50), (10, 40)]
        out.append(pose(x, legs, rng=rng, lift=lift))
    return out


def sprinter(n=120, seed=0):
    """Accelerates for two seconds, leaning forwards at first, then holds its speed."""
    rng, out, x = np.random.default_rng(seed), [], 80.0
    for t in range(n):
        v = 3 + 9 * min(t / 60, 1)
        x += v
        legs = []
        for phase in (0.0, np.pi):
            a = np.pi * t / 9 + phase
            legs.append((32 * np.sin(a), 8 + (95 * np.cos(a) if np.cos(a) > 0 else 0)))
        out.append(pose(x, legs, rng=rng, lean=40 * (1 - min(t / 60, 1)) + 5))
    return out


def turning(frames):
    """A discus-like turn before the release: the shoulders swap sides in the picture."""
    out = []
    for t, (kp, sc) in enumerate(frames):
        kp = kp.copy()
        if 5 <= t < 22:
            middle = (kp[5] + kp[6]) / 2
            for a, b in ((5, 6), (7, 8), (9, 10)):
                if a == 5:
                    kp[[5, 6], 0] = 2 * middle[0] - kp[[5, 6], 0] + np.array([0, 0])
        out.append((kp, sc))
    return out


def straight_arm(frames):
    """The throwing elbow on the line from shoulder to wrist."""
    out = []
    for kp, sc in frames:
        kp = kp.copy()
        kp[8] = (kp[6] + kp[10]) / 2
        out.append((kp, sc))
    return out


def running_up(frames, speed=6.0):
    return [(kp + [speed * min(t, 44), 0], sc) for t, (kp, sc) in enumerate(frames)]


# ---- shared movement ----

def test_a_throw_is_found_at_its_release_and_waving_down_low_is_not():
    found = throws(motion_of(thrower()))
    assert len(found) == 1 and found[0]["side"] == "R" and abs(found[0]["release"] - 40) <= 3
    assert throws(motion_of(standing(75))) == [] and throws(motion_of(runner_frames(75))) == []
    assert throws(motion_of(dribbler())) == []


def test_a_jump_is_found_and_running_is_no_jump():
    found = jumps(motion_of(jumper()))
    assert len(found) == 1 and abs(found[0]["takeoff"] - 45) <= 3 and abs(found[0]["landing"] - 63) <= 3
    assert jumps(motion_of(runner_frames(90))) == [] and jumps(motion_of(standing(90))) == []


# ---- basketball skills ----

def test_dribbling_counts_one_hand_and_stays_estimated_without_a_ball():
    r = run("basketball", "dribbling", dribbler())
    assert r["result"] == "analysed" and len(r["events"]) == 1
    e = r["events"][0]
    assert e["status"] == "estimated" and value(e, "bounces") >= 4 and value(e, "hand_switches") == 0
    assert value(e, "bounces_right") == value(e, "bounces") and value(e, "bounces_left") == 0
    assert value(e, "rate") == pytest.approx(30 / 18, abs=0.25)
    assert value(e, "crossovers") is None and "ball model" in e["measurements"]["crossovers"]["reason"]


def test_a_change_of_hand_is_counted():
    e = run("basketball", "dribbling", dribbler(n=120, switch=60))["events"][0]
    assert value(e, "hand_switches") == 1 and value(e, "bounces_left") >= 2


@pytest.mark.parametrize("frames", [standing(90), runner_frames(90), defender()], ids=["standing", "running", "defending"])
def test_no_dribble_is_invented(frames):
    assert run("basketball", "dribbling", frames)["events"] == []


def test_a_ball_going_down_from_the_hand_confirms_a_dribble():
    frames = dribbler()

    def ball(requests):     # the ball follows the right hand down and goes further
        out = {}
        for f in requests:
            wrist = frames[f][0][10]
            drop = 90 * (1 + np.cos(2 * np.pi * f / 18)) / 2      # the hand is highest at f = 9
            out[f] = [(0.9, wrist[0], wrist[1] + drop)]
        return out

    e = run("basketball", "dribbling", frames, ball=ball)["events"][0]
    assert e["status"] == "detected" and e["ball"]["confirmed_pushes"] >= 3


def test_stance_and_sideways_slides_need_the_right_view():
    r = run("basketball", "defence", defender(move_at=45))
    stance = [e for e in r["events"] if e["kind"] == "stance"]
    assert stance and value(stance[0], "knee_bend") > 25
    assert value(stance[0], "slides") is None and "front" in stance[0]["measurements"]["slides"]["reason"]
    assert run("basketball", "defence", standing(90))["events"] == []


# ---- handball ----

def test_jump_shot_and_standing_throw_are_told_apart():
    jump = run("handball", "auto", thrower(jump=True))["events"]
    flat = run("handball", "auto", thrower())["events"]
    assert [e["kind"] for e in jump] == ["jump_shot"] and [e["kind"] for e in flat] == ["throw"]
    assert value(jump[0], "jump_height") > 0.3 and abs(jump[0]["key_frame"] - 40) <= 3
    assert value(jump[0], "elbow_release") > 120 and value(jump[0], "upper_arm_speed") > 100
    assert value(jump[0], "ball_speed") is None


def test_ball_speed_is_measured_from_the_ball_and_scaled_by_height():
    frames = thrower(jump=True)
    release = run("handball", "auto", frames)["events"][0]["key_frame"]
    start = frames[release][0][10]

    def ball(requests):
        return {f: [(0.9, start[0] + 80 * (f - release), start[1])] for f in requests if f >= release}

    e = run("handball", "auto", frames, ball=ball, height=190)["events"][0]
    assert value(e, "ball_speed") == pytest.approx(80 * 30 / 100, rel=0.1)          # torso = 100 px
    assert "ball_speed_ms" not in e["measurements"]      # a height is not a camera calibration


def test_goalkeeper_reaction_is_timed_from_the_throwers_release():
    r = run("handball", "goalkeeper", thrower(at=300), defender(at=1200, move_at=49))
    assert r["status"] == "identified" and r["pick"].track.id == 2
    e = r["events"][0]
    assert e["kind"] == "save_attempt"
    assert value(e, "reaction_time") == pytest.approx((49 - 40) / 30, abs=0.15)
    assert value(e, "positioning") is None and value(e, "lateral_movement") > 0.3


def test_goalkeeper_without_a_thrower_has_no_reaction_time():
    r = run("handball", "goalkeeper", defender(move_at=45))
    assert r["events"] and all(value(e, "reaction_time") is None and e["status"] == "uncertain" for e in r["events"])
    assert any("reaction time cannot be measured" in f["text"] for f in r["findings"])


def test_a_keeper_already_moving_gets_no_reaction_time():
    r = run("handball", "goalkeeper", thrower(at=300), defender(at=1200, move_at=30))
    assert value(r["events"][0], "reaction_time") is None


def test_fast_break_reports_speed_and_nothing_for_someone_standing():
    r = run("handball", "fast_break", runner_frames(90, speed=12))
    e = r["events"][0]
    assert e["kind"] == "fast_break" and value(e, "speed_top") == pytest.approx(3.6, abs=0.4)
    assert run("handball", "fast_break", standing(90))["result"] == "insufficient_data"


def test_passing_never_claims_an_accuracy():
    r = run("handball", "passing", thrower())
    assert len(r["events"]) == 1 and r["summary"]["throws"]["value"] == 1
    assert r["summary"]["accuracy"]["value"] is None and r["summary"]["reached"]["value"] is None


def test_a_pass_that_reaches_another_person_is_reported():
    frames, mate = thrower(at=300), standing(75, at=900)
    release = run("handball", "passing", frames, mate)["events"][0]["key_frame"]
    start, goal = frames[release][0][10], mate[0][0][10]

    def ball(requests):
        return {f: [(0.9, *(start + (goal - start) * min(1, (f - release) / 10)))] for f in requests if f >= release}

    r = run("handball", "passing", frames, mate, ball=ball)
    assert r["events"][0]["reached_person"] is not None and r["summary"]["reached"]["value"] == 1


def test_two_equal_throwers_are_ambiguous():
    r = run("handball", "auto", thrower(at=300), thrower(at=1200))
    assert r["status"] == "ambiguous" and r["events"] == []


# ---- athletics ----

def test_long_and_high_jump_report_take_off_and_flight():
    long = run("athletics", "long_jump", jumper(), height=180)["events"][0]
    assert abs(long["key_frame"] - 54) <= 3 and value(long, "approach_speed") == pytest.approx(2.4, abs=0.4)
    assert value(long, "flight_time") == pytest.approx(0.55, abs=0.15) and value(long, "flight_distance") > 0.8
    assert 20 < value(long, "takeoff_angle") < 80
    high = run("athletics", "high_jump", jumper(speed=4.0, height=140))["events"][0]
    assert value(high, "hip_rise") > 1.0 and value(high, "bar_clearance") is None
    assert run("athletics", "long_jump", runner_frames(90))["events"] == []


@pytest.mark.parametrize("mode", ["javelin", "discus"])
def test_throwing_events_report_the_body_and_never_the_implement(mode):
    frames = running_up(thrower()) if mode == "javelin" else turning(thrower())
    if mode == "discus":
        frames = straight_arm(frames)
    e = run("athletics", mode, frames)["events"][0]
    assert e["kind"] == mode and value(e, "elbow_release") > 100
    assert value(e, "implement_speed") is None and value(e, "implement_angle") is None


def test_sprint_phases_stride_and_acceleration(tmp_path):
    res, out, _ = full(tmp_path, sprinter(), sport="athletics", height=180)
    report = res["review"]
    assert report["schema"] == "athletics-1" and report["running"]["steps"] >= 5       # the old block is still there
    sprint = report["sprint"]
    m = {k: v["value"] for k, v in sprint["measurements"].items()}
    assert m["stride_frequency"] == pytest.approx(30 / 18, abs=0.2) and m["stride_length"] > 1
    assert m["acceleration"] > 0.5 and not any(k.endswith(("_m", "_ms", "_ms2")) for k in m)
    names = [p["name"] for p in sprint["phases"]]
    assert "top speed" in names and any("acceleration" in n for n in names)


def test_a_steady_runner_has_no_invented_phases():
    res = E.analyse(clip_of(runner_frames(90)), "athletics", "long_jump")
    assert res["events"] == []
    from pipeline import athletics
    clip = clip_of(runner_frames(90, speed=10))
    poses = clip["tracks"][0].poses
    report = athletics.report("x", clip, poses, athletics.running_of(poses, clip), [], False)
    assert [p["name"] for p in report["sprint"]["phases"]] == ["steady speed"]
    assert report["sprint"]["measurements"]["acceleration"]["value"] is None


# ---- through the real entry point and the API ----

@pytest.mark.parametrize("sport,mode,frames,schema", [
    ("handball", "auto", thrower(at=320, jump=True), "handball-1"),      # inside the 640 px test video
    ("basketball", "dribbling", dribbler(at=320), "basketball-skill-1"),
    ("athletics", "long_jump", jumper(speed=5.0), "athletics-event-1"),
])
def test_an_event_clip_writes_video_csv_images_and_report(tmp_path, sport, mode, frames, schema):
    res, out, rows = full(tmp_path, frames, sport=sport, mode=mode, review=sport == "basketball")
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    assert review["schema"] == schema and review["result"] == "analysed" and review["clip"] == "in.mp4"
    assert "shots" not in review and {r["sport"] for r in rows} == {sport}
    assert (out / review["events"][0]["image"]).stat().st_size > 0 and (out / "annotated.mp4").stat().st_size > 0


@pytest.mark.parametrize("query,word", [("sport=football", "unknown sport"), ("sport=handball&mode=nope", "mode must be"),
                                        ("sport=athletics&height=20", "height"), ("sport=athletics&height=x", "height")])
def test_the_api_refuses_football_and_bad_options(api, query, word):       # noqa: F811
    code, _, body = api(f"/api/analyze?{query}", b"clip")
    assert code == 400 and word in json.loads(body)["error"]


def test_the_api_lists_three_sports_and_files_a_skill_result_as_report(api, monkeypatch):     # noqa: F811
    listed = json.loads(api("/api/sports")[2])
    assert list(listed) == ["basketball", "athletics", "handball"]
    monkeypatch.setattr(server, "run_pipeline", lambda *a, **k: ({}, {"events": [], "mode": k["mode"]}))
    server.JOBS["a" * 32] = {"log": [], "status": "queued", "review": None, "report": None}
    server.run_job("a" * 32, None, None, "basketball", "auto", mode="dribbling")
    job = server.JOBS["a" * 32]
    assert job["report"]["mode"] == "dribbling" and job["review"] is None


# ---- the API keeps each report under its own key ----

@pytest.mark.parametrize("sport,mode,key", [("basketball", "auto", "review"), ("basketball", "dribbling", "report"),
                                            ("handball", "auto", "report"), ("athletics", "auto", "report")])
def test_the_job_key_follows_the_mode_not_the_report_contents(monkeypatch, tmp_path, sport, mode, key):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    import server
    report = {"events": ["dip", "release"]}             # the shooting report names its events too
    monkeypatch.setattr(server, "run_pipeline", lambda *a, **k: ({}, report))
    server.JOBS["t"] = {"status": "queued", "log": [], "summary": None, "review": None, "report": None}
    try:
        server.run_job("t", tmp_path / "a.mp4", tmp_path, sport, "auto", mode=mode)
        assert server.JOBS["t"][key] == report
        assert server.JOBS["t"]["report" if key == "review" else "review"] is None
    finally:
        del server.JOBS["t"]


# ---- false detections seen on real clips ----

def test_a_jump_on_the_spot_or_a_small_hop_is_no_athletics_jump():
    spot = jumper(speed=0.0)
    hop = jumper(speed=4.0, height=45)
    assert jumps(motion_of(spot))                                   # it is a jump ...
    assert run("athletics", "long_jump", spot)["events"] == []      # ... but not a long jump
    assert run("athletics", "high_jump", hop)["events"] == []


def test_hips_that_do_not_fall_freely_are_no_jump():
    frames = []
    for t, (kp, sc) in enumerate(standing(90)):
        kp = kp.copy()
        if 40 <= t < 58:
            kp = kp - [0, 80]           # lifted and held level, as a tracking switch looks
        frames.append((kp, sc))
    assert jumps(motion_of(frames)) == []


def test_a_wrist_that_jumps_for_one_frame_is_no_throw():
    frames = standing(75)
    kp = frames[40][0].copy()
    kp[[8, 10]] += [180, -140]
    frames[40] = (kp, frames[40][1])
    assert throws(motion_of(frames)) == []


def test_standing_throws_are_not_javelin_or_discus():
    assert run("athletics", "javelin", thrower())["events"] == []
    assert run("athletics", "discus", thrower())["events"] == []


def test_holding_the_ball_low_is_not_a_defensive_stance():
    holding = []
    for kp, sc in defender():
        kp = kp.copy()
        kp[5, 0], kp[6, 0] = kp[5, 0] - 36, kp[6, 0] + 36          # seen from the front
        kp[10] = kp[9] + [12, 0]
        holding.append((kp, sc))
    assert run("basketball", "defence", holding)["events"] == []

# ---- false detections seen on real footage (2026-12-29) ----

def test_feet_seeming_to_leave_the_ground_without_a_climb_is_no_jump():
    """Running towards or away from the camera makes the feet seem airborne; only a take-off lifts the hips fast."""
    slow = jumper(air=36, height=110.0, speed=8.0)          # same height, climbed half as fast as in a jump
    for mode in ("long_jump", "high_jump"):
        assert run("athletics", mode, slow)["events"] == []


def test_a_flight_that_is_not_followed_to_the_landing_has_no_flight_measurements():
    e = run("athletics", "high_jump", jumper(speed=4.0, height=140)[:56])["events"][0]
    assert e["status"] == "uncertain"
    assert value(e, "hip_rise") is None and value(e, "flight_time") is None
    assert [p["name"] for p in e["phases"]] == ["approach", "take-off", "flight"]


def walking(n=90, speed=7.0, swing=30.0, at=200.0, seed=0):
    """Walking briskly with both arms swinging in turn; the elbow opens a little on each swing."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        wave = np.cos(2 * np.pi * t / 30)
        hands = ((20, -75 - swing * wave), (20, -75 + swing * wave))
        out.append(pose(at + speed * t, STAND, rng=rng, hands=hands))
    return out


def test_arms_swinging_while_walking_are_not_a_dribble():
    assert run("basketball", "dribbling", walking())["events"] == []


def test_hands_on_the_floor_are_not_a_defensive_stance():
    rng = np.random.default_rng(0)
    crouch = [pose(600, [(35, 60), (-25, 20)], rng=rng, hands=((-35, -260), (75, -260))) for _ in range(60)]
    assert run("basketball", "defence", crouch)["events"] == []


def test_one_swap_of_the_shoulders_is_not_a_discus_turn():
    once = [turning(thrower())[t] if t >= 5 else thrower()[t] for t in range(75)]
    for t in range(22, 75):         # stays turned: the shoulders swap once and never come back
        kp = once[t][0].copy()
        kp[[5, 6], 0] = kp[[6, 5], 0]
        once[t] = (kp, once[t][1])
    assert run("athletics", "discus", straight_arm(once))["events"] == []


def test_a_handball_jump_shot_from_pose_alone_is_only_estimated():
    e = run("handball", "auto", thrower(jump=True))["events"][0]
    assert e["status"] == "estimated" and "ball was not seen" in e["note"]
    cut = run("handball", "auto", thrower(jump=True)[:46])["events"][0]       # ends in the air
    assert value(cut, "flight_time") is None and value(cut, "jump_height") is None
    assert "landing" not in [p["name"] for p in cut["phases"]]


def test_a_bounce_is_timed_only_from_the_ball():
    frames = dribbler()
    assert all("bounce_frame" not in p for p in run("basketball", "dribbling", frames)["events"][0]["pumps"])

    def ball(requests):
        return {f: [(0.9, frames[f][0][10][0], frames[f][0][10][1] + 90 * (1 + np.cos(2 * np.pi * f / 18)) / 2)]
                for f in requests}

    pumps = run("basketball", "dribbling", frames, ball=ball)["events"][0]["pumps"]
    timed = [p for p in pumps if "bounce_frame" in p]
    assert timed and all(p["top_frame"] < p["bounce_frame"] for p in timed)


def test_a_flying_body_keeps_its_track_when_its_box_turns_wide():
    from pipeline.tracker import Tracker
    tracker = Tracker(30)
    for i in range(10):
        first = tracker.update(i, [np.array([100 + 8 * i, 200, 160 + 8 * i, 400], float)])[0]
    wide = tracker.update(10, [np.array([150, 275, 330, 325], float)])[0]
    assert wide is first
    still = Tracker(30)
    for i in range(10):
        standing_track = still.update(i, [np.array([172, 200, 232, 400], float)])[0]
    assert still.update(10, [np.array([150, 275, 330, 325], float)])[0] is not standing_track     # the same jump in shape, standing


# ---- second round of false detections (2026-12-29) ----

def test_running_legs_with_a_pumping_hand_are_not_a_dribble():
    rng, frames = np.random.default_rng(0), []
    for t in range(90):
        legs = []
        for phase in (0.0, np.pi):
            a = np.pi * t / 6 + phase
            legs.append((32 * np.sin(a), 8 + (95 * np.cos(a) if np.cos(a) > 0 else 0)))
        hands = ((5, -100), (35, -80 - 18 * np.cos(2 * np.pi * t / 18)))      # a short pump
        frames.append(pose(300 + 3 * t, legs, rng=rng, hands=hands))
    assert run("basketball", "dribbling", frames)["events"] == []


def front_on(frames):
    """Widen the shoulders so the player is seen from the front."""
    out = []
    for kp, sc in frames:
        kp = kp.copy()
        kp[5, 0], kp[6, 0] = kp[5, 0] - 36, kp[6, 0] + 36
        out.append((kp, sc))
    return out


def test_one_straight_leg_is_not_a_defensive_stance():
    def crouch(other):
        rng = np.random.default_rng(0)
        return front_on([pose(600, [(35, 60), other], rng=rng, hands=((-35, -60), (75, -55))) for _ in range(60)])

    assert run("basketball", "defence", crouch((-25, 20)))["events"]
    assert run("basketball", "defence", crouch((-10, 8)))["events"] == []


def test_running_with_bent_knees_is_not_a_defensive_stance():
    rng, frames = np.random.default_rng(0), []
    for t in range(90):
        legs = []
        for phase in (0.0, np.pi):
            a = np.pi * t / 6 + phase
            legs.append((20 * np.sin(a), 50 + 40 * max(np.cos(a), 0)))
        frames.append(pose(150 + 8 * t, legs, rng=rng, hands=((-35, -60), (75, -55))))
    assert run("basketball", "defence", frames)["events"] == []


def test_a_throwing_motion_without_a_ball_is_not_called_a_pass_or_shot():
    frames, mate = thrower(at=300), standing(75, at=900)
    looked = run("handball", "passing", frames, mate, ball=lambda requests: {f: [] for f in requests})["events"][0]
    assert looked["status"] == "uncertain" and "no ball seen" in looked["label"] and looked["ball_in_hand"] is False
    unchecked = run("handball", "passing", frames, mate)["events"][0]      # no ball model: nothing was looked for
    assert unchecked["status"] == "uncertain" and unchecked["label"] == "Throwing motion (pass or shot)"


def test_a_ball_far_from_the_hand_does_not_support_a_dribble():
    elsewhere = lambda requests: {f: [(0.9, 100.0, 100.0)] for f in requests}
    e = run("basketball", "dribbling", dribbler(), ball=elsewhere)["events"][0]
    assert e["status"] == "uncertain" and e["ball"]["pushes_with_ball_at_hand"] == 0


def test_a_ball_that_leaves_the_player_gives_no_bounce_time_and_no_error():
    from analysis import dribble
    m = motion_of(dribbler())
    wrist = m.k[8, 10]
    ev = {"pumps": [{"top_frame": 9, "bottom_frame": 18, "hand": "right"}], "measurements": {}}
    dribble.confirm(m, ev, {8: [(0.9, wrist[0], wrist[1])], 15: [(0.9, wrist[0] + 900, wrist[1] + 200)]})
    assert ev["ball"]["confirmed_pushes"] == 1 and "bounce_frame" not in ev["pumps"][0]


def test_no_jump_found_says_that_one_may_have_been_missed():
    r = run("athletics", "long_jump", runner_frames(90))
    assert r["events"] == [] and any("slow-motion" in f["text"] for f in r["findings"])


# ---- posture cues, sprint start, launch angle, basketball fast break ----

def test_posture_cues_follow_the_measurement_and_say_they_are_unvalidated():
    from analysis import cues
    item = {"name": "Knee bend (median)", "value": 20, "unit": "deg"}
    assert cues.cues("stance", {"knee_bend": item}) and not cues.cues("stance", {"knee_bend": {**item, "value": 60}})
    assert not cues.cues("stance", {"knee_bend": {**item, "value": None}}) and not cues.cues("pass", {"knee_bend": item})
    r = run("athletics", "long_jump", jumper(), height=180)
    told = [f for f in r["findings"] if f["topic"] == "technique cue"]
    assert len(told) == sum(len(e["cues"]) for e in r["events"])
    assert all("Unvalidated" in f["advice"] and "possibly" in f["text"] for f in told)


def test_basketball_has_a_fast_break_mode_without_claiming_pick_and_roll():
    r = run("basketball", "fast_break", runner_frames(90, speed=12))
    assert r["events"][0]["kind"] == "fast_break" and any("pick-and-roll" in x for x in r["unsupported"])


def test_a_sprint_start_gives_the_first_movement_but_no_reaction_time():
    from analysis.sprint import first_movement
    rng = np.random.default_rng(0)
    crouched = [pose(200, [(60, 100), (20, 90)], rng=rng, lean=70) for _ in range(30)]
    away = [pose(200 + 8 * t, [(30, 40), (-30, 10)], rng=rng, lean=30) for t in range(1, 40)]
    assert abs(first_movement(motion_of(crouched + away), 35) - 30) <= 3
    assert first_movement(motion_of(runner_frames(90)), 0) is None


def test_release_angle_comes_only_from_a_flight_that_starts_at_the_hand():
    from analysis import ball
    fps, torso = 30.0, 100.0
    at = lambda s: (500 + 300 * s, 600 - 900 * s + 0.5 * 2000 * s ** 2)
    balls = {f: [(0.3, *at((f - 20) / fps)), (0.9, 1500.0, 900.0)] for f in range(21, 50)}   # one still ball too
    hands = {f: [(500.0, 600.0)] for f in range(14, 21)}
    found = ball.flight(balls, 22, hands, torso, fps)          # the arm estimate is two frames late
    assert abs(found["release"] - 20) <= 1 and found["angle"] == pytest.approx(np.degrees(np.arctan2(900, 300)), abs=2)
    assert found["rise"] == pytest.approx(900 ** 2 / (2 * 2000) / torso, abs=0.2)
    assert ball.flight({f: balls[f] for f in range(21, 26)}, 22, hands, torso, fps) is None      # too few sightings
    assert ball.flight(balls, 22, {20: [(100.0, 100.0)]}, torso, fps) is None                    # not from this hand
    assert ball.flight({f: [(0.9, 500.0 + 10 * f, 600.0)] for f in range(20, 50)}, 22, hands, torso, fps) is None


def test_a_painted_figure_is_not_a_defender_in_basketball():
    from analysis.events import is_picture
    from analysis.motion import people
    painted = [(kp * 0.6 + [700, 40], sc) for kp, sc in [defender()[0]] * 90]
    moving = runner_frames(90, speed=12)
    assert run("basketball", "defence", moving, painted)["events"] == []
    found = people(clip_of(moving, painted))
    assert sorted(is_picture(p) for p in found) == [False, True]
    assert run("basketball", "defence", [defender()[0]] * 90)["events"]      # alone, a still player is kept


def test_hand_speed_and_ball_measurements_are_absent_without_evidence():
    ms = run("basketball", "dribbling", dribbler())["events"][0]["measurements"]
    for key in ("crossovers", "ball_bounce_depth", "ball_bounce_variation"):
        assert ms[key]["value"] is None and ms[key]["reason"]


def test_a_bounce_is_timed_only_when_the_ball_is_seen_turning_and_a_crossover_only_when_followed():
    from analysis import dribble
    seen = {0: (0.0, 100.0), 1: (0.0, 180.0), 2: (0.0, 120.0), 10: (0.0, 200.0), 20: (0.0, 90.0)}
    assert [f for f, _, _ in dribble.bounces(seen, 100.0)] == [1]
    m = motion_of(standing(30, at=600))
    hip = m.hip[0, 0]
    across = {f: (hip - 60 + 12 * f, 400.0) for f in range(11)}
    assert dribble.crossed_over(m, across, 0, 10)
    assert not dribble.crossed_over(m, {f: across[f] for f in (0, 1, 10)}, 0, 10)          # unseen on the way
    assert not dribble.crossed_over(m, {f: (hip + 60, 400.0) for f in range(11)}, 0, 10)


def test_a_fast_run_already_under_way_has_no_time_to_top_speed():
    ms = run("basketball", "fast_break", runner_frames(90, speed=12))["events"][0]["measurements"]
    assert ms["time_to_top"]["value"] is None and ms["acceleration"]["value"] is None and ms["time_to_top"]["reason"]


def test_somebody_far_behind_is_not_counted_as_near():
    from analysis.events import _spacing
    me = motion_of(standing(30, at=600))
    level = motion_of(standing(30, at=700))
    far = motion_of([(kp * 0.4 + [380, 150], sc) for kp, sc in standing(30, at=600)])
    assert _spacing(me, [far], 0, 29) is None
    assert _spacing(me, [level, far], 0, 29) == pytest.approx(_spacing(me, [level], 0, 29))


def test_dribble_reports_who_is_near_and_a_fast_run_how_it_ends():
    d = run("basketball", "dribbling", dribbler())["events"][0]["measurements"]
    assert d["spacing"]["value"] is None and d["time_close"]["value"] is None and d["spacing"]["reason"]
    f = run("basketball", "fast_break", runner_frames(90, speed=12))["events"][0]["measurements"]
    assert {"time_to_top", "deceleration", "spacing"} <= set(f)


def test_stance_reports_the_speed_of_its_slides():
    e = run("basketball", "defence", defender())["events"][0]["measurements"]
    assert {"slide_speed", "slide_distance"} <= set(e)
    assert (e["slide_speed"]["value"] is None) == bool(e["slide_speed"]["reason"])
