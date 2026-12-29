"""Sport routing, football detection, result files and the downloads.

The kicker and runner here are synthetic (side view, 30 fps); tests/data/kick.npz is a real clip.
"""
import csv
import json
import pathlib
import sys
import threading
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "tools", ROOT / "tests"):
    sys.path.insert(0, str(p))

import numpy as np
import pytest

import runner
import server
import validate_basketball as V
from analysis import football
from pipeline import analyse as analyse_mod
from pipeline import basketball as basketball_mod
from sim import clip_of, player, ramp
from test_basketball import FakeModel, video

BASKETBALL_KEYS = {"shots", "shooter", "shooting_arm", "arm", "release", "issues", "wrong_frames", "correct_frames",
                   "shots_detected", "flagged_frames"}


def leg(hip, thigh, knee, facing):
    """Knee and ankle from the thigh angle (from vertical, forward positive) and the knee bend."""
    a, b = np.radians(thigh), np.radians(thigh - knee)
    k = hip + 94 * np.array([facing * np.sin(a), np.cos(a)])
    return k, k + 94 * np.array([facing * np.sin(b), np.cos(b)])


def pose(x, legs, facing=1, noise=0.3, rng=None):
    """An upright side-view person at x whose legs are [(thigh, knee bend)] for left, right."""
    kp, sc = np.zeros((133, 2)), np.full(133, 0.9)
    hip = np.array([x, 420.0])
    chest = hip - [0, 100]
    kp[:] = hip
    kp[0] = chest + [18 * facing, -35]
    for side, (sho, elb, wri, hp, kne, ank, big, small, heel, hand) in enumerate(
            ((5, 7, 9, 11, 13, 15, 17, 18, 19, 100), (6, 8, 10, 12, 14, 16, 20, 21, 22, 121))):
        dx = (-1 if side else 1) * 9
        kp[sho], kp[elb], kp[wri], kp[hand] = chest + [dx, 0], chest + [dx, 55], chest + [dx, 105], chest + [dx, 118]
        kp[hp] = hip + [dx * 0.7, 0]
        kp[kne], kp[ank] = leg(kp[hp], *legs[side], facing)
        kp[big] = kp[small] = kp[ank] + [25 * facing, 12]
        kp[heel] = kp[ank] + [-8 * facing, 10]
    return kp + (rng or np.random.default_rng(0)).normal(0, noise, kp.shape), sc


def kicker(n=90, strike=45, facing=1, at=600.0, seed=0):
    """Stands on the left leg, takes the right leg back and swings it through at `strike`."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        back = ramp(t, strike - 14, strike - 5)
        swing = ramp(t, strike - 5, strike + 3)
        rest = ramp(t, strike + 12, strike + 24)
        thigh = (-35 * back + 90 * swing) * (1 - rest)
        knee = 5 + (105 * back - 110 * ramp(t, strike - 4, strike + 1)) * (1 - rest)
        out.append(pose(at, [(3, 5), (thigh, max(knee, 2))], facing, rng=rng))
    return out


def runner_frames(n=90, step=10, speed=6.0, lift=True, seed=0):
    """Legs alternate every `step` frames; lift=False gives a walk-like pass with almost straight knees."""
    rng, out = np.random.default_rng(seed), []
    for t in range(n):
        legs = []
        for phase in (0.0, np.pi):
            a = np.pi * t / step + phase
            forward = np.cos(a) > 0                      # this leg is swinging forwards
            knee = 8 + ((95 if lift else 8) * np.cos(a) if forward else 0)
            legs.append((32 * np.sin(a), knee))
        out.append(pose(150 + speed * t, legs, rng=rng))
    return out


def standing(n=60, at=600.0, seed=0):
    rng = np.random.default_rng(seed)
    return [pose(at, [(3, 5), (-3, 5)], rng=rng) for _ in range(n)]


def football_of(*people, person="auto", **kw):
    return football.analyse_people(clip_of(*people, **kw), person)


# ---- kicks ----

@pytest.mark.parametrize("facing", [1, -1])
def test_kick_is_found_with_leg_phases_and_measurements(facing):
    r = football_of(kicker(facing=facing))
    assert r["result"] == "analysed" and len(r["kicks"]) == 1
    k = r["kicks"][0]
    assert k["kicking_leg"] == "right" and k["plant_leg"] == "left" and abs(k["strike_frame"] - 45) <= 3
    assert k["direction"] == ("right" if facing > 0 else "left") and k["contact_confirmed"] is False
    names = [p["name"] for p in k["phases"]]
    assert names == ["backswing", "forward swing", "strike (estimated)", "follow-through"]
    assert all(a["end_frame"] < b["start_frame"] for a, b in zip(k["phases"], k["phases"][1:]))
    m = {key: v["value"] for key, v in k["measurements"].items()}
    assert m["knee_bend_backswing"] > 80 and m["knee_bend_strike"] < 45 and m["knee_extension"] > 50
    assert m["thigh_angle_backswing"] < 0 < m["thigh_angle_follow"]


def test_recorded_kick_clip_finds_the_kicker_and_the_strike():
    r = football.analyse_people(V.load_clip(V.DATA / "kick.npz"))
    assert r["status"] == "identified"
    assert [k["kicking_leg"] for k in r["kicks"]] == ["right"]
    assert abs(r["kicks"][0]["strike_frame"] - 31) <= 2          # the ball leaves between frames 30 and 32


@pytest.mark.parametrize("frames", [standing(), runner_frames(), runner_frames(lift=False, speed=2.0)],
                         ids=["standing", "running", "walking"])
def test_standing_running_and_walking_are_not_kicks(frames):
    assert football_of(frames)["kicks"] == []


def test_ankles_swapping_sides_is_not_a_kick():
    frames = kicker()
    for t in range(40, 50, 2):
        kp, sc = frames[t]
        kp[[15, 16]] = kp[[16, 15]]
    assert football_of(frames)["kicks"] == []


# ---- running ----

def test_running_cadence_and_knee_drive():
    r = football_of(runner_frames(step=10))
    run = r["running"]
    m = {key: v["value"] for key, v in run["measurements"].items()}
    assert run["steps"] >= 5 and m["cadence"] == pytest.approx(180, abs=12)
    assert m["knee_drive_left"] == pytest.approx(32, abs=5) and abs(m["knee_drive_difference"]) <= 4


def test_walking_is_not_reported_as_running():
    assert football_of(runner_frames(lift=False, speed=2.0))["running"] is None


# ---- unsuitable footage and who is analysed ----

@pytest.mark.parametrize("people", [[], [standing()], [standing(at=300), standing(at=900, seed=1)]],
                         ids=["nobody", "standing", "two standing"])
def test_nothing_recognised_gives_insufficient_data(people):
    r = football_of(*people)
    assert r["result"] == "insufficient_data" and r["kicks"] == [] and r["running"] is None
    assert r["conclusion"]["rating"] == "Not enough data"


def test_too_low_frame_rate_is_not_measured():
    r = football_of(kicker(), fps=15.0)
    assert r["kicks"] == [] and any(f["level"] == "blocking" for f in r["findings"])


def test_hidden_legs_are_not_measured():
    frames = kicker()
    for _, sc in frames[35:55]:
        sc[[13, 14, 15, 16]] = 0.1
    assert football_of(frames)["result"] == "insufficient_data"


def test_tracking_gap_at_the_strike_invents_no_kick():
    frames = kicker()
    for t in range(38, 52):
        frames[t] = None
    assert football_of(frames)["kicks"] == []


def test_kicker_is_chosen_over_a_larger_central_bystander():
    big = [(kp * 1.5 - [260, 210], sc) for kp, sc in standing(90, at=600)]
    small = [(kp * 0.7 + [0, 150], sc) for kp, sc in kicker(at=200)]
    r = football_of(big, small)
    assert r["status"] == "identified" and r["pick"].track.id == 2 and r["pick"].number == 2
    assert football_of(big, small, person=1)["result"] == "insufficient_data"


def test_two_equal_kickers_are_ambiguous():
    r = football_of(kicker(at=300), kicker(at=900))
    assert r["status"] == "ambiguous" and r["pick"] is None and r["kicks"] == []


# ---- routing ----

def full(tmp_path, frames, **kw):
    """Run one clip through the real entry point with fake models."""
    src = video(tmp_path / "in.mp4", len(frames))
    res = analyse_mod.analyse(src, tmp_path / "out", model=FakeModel(frames), log=lambda m: None, **kw)
    with open(tmp_path / "out" / "metrics.csv") as f:
        return res, tmp_path / "out", list(csv.DictReader(f))


def forbid(monkeypatch, *targets):
    def boom(*a, **k):
        raise AssertionError("basketball analysis ran for another sport")
    for name in targets:
        monkeypatch.setattr(name, boom)


BASKETBALL_CODE = ("pipeline.basketball.analyse_people", "pipeline.analyse.analyse_basketball",
                   "analysis.shots.find_shots", "pipeline.shooter.find_shots", "pipeline.basketball.review_shot")


def test_football_request_runs_football_and_never_basketball_rules(tmp_path, monkeypatch):
    forbid(monkeypatch, *BASKETBALL_CODE)
    drawn = []
    football_render = sys.modules["pipeline.football"]
    for name in ("hud", "label", "banner"):
        original = getattr(football_render, name)
        monkeypatch.setattr(football_render, name,
                            lambda img, *a, _f=original, **k: (drawn.append(str(a[0])), _f(img, *a, **k))[1])
    # review=True is what a stale caller might pass; the sport decides
    res, out, rows = full(tmp_path, kicker(n=70, at=320, strike=35), sport="football", review=True)
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    assert review["sport"] == "football" and review["schema"] == "football-1" and review["clip"] == "in.mp4"
    assert review["result"] == "analysed" and len(review["kicks"]) == 1
    assert not BASKETBALL_KEYS & set(review)
    assert {r["sport"] for r in rows} == {"football"} and not {"wrist_L", "elbow_R", "shot"} & set(rows[0])
    assert (out / review["kicks"][0]["image"]).stat().st_size > 0 and (out / "annotated.mp4").stat().st_size > 0
    text = " ".join(drawn).lower()
    assert drawn and not any(w in text for w in ("shoot", "wrist", "elbow", "jump", "shot"))


def test_athletics_has_no_shooting_arm_and_no_report(tmp_path, monkeypatch):
    forbid(monkeypatch, *BASKETBALL_CODE)
    hud = []
    monkeypatch.setattr("pipeline.annotate.hud", lambda img, lines, *a: hud.extend(lines))
    monkeypatch.setattr("pipeline.annotate.angle_arc", lambda *a, **k: hud.append("arc"))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "review.json").write_text("{}")          # left over from an earlier run
    res, out, rows = full(tmp_path, standing(30, at=320), sport="athletics")
    assert res["review"] is None and not (out / "review.json").exists()
    assert {r["sport"] for r in rows} == {"athletics"} and "wrist_L" not in rows[0]
    assert hud and not any(w in " ".join(hud) for w in ("arc", "arm", "Wrist", "Elbow"))


def test_basketball_request_runs_basketball(tmp_path, monkeypatch):
    forbid(monkeypatch, "pipeline.analyse.analyse_football", "pipeline.football.analyse_people")
    res, out, rows = full(tmp_path, player(), sport="basketball")
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    assert review["sport"] == "basketball" and review["schema"] == 2 and review["shots_detected"] == 1
    assert {r["sport"] for r in rows} == {"basketball"}


def test_unknown_sport_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown sport"):
        analyse_mod.analyse("x.mp4", tmp_path, model=object(), sport="cricket")


def test_static_raised_arm_is_not_a_shot():
    up = player(motion=lambda i: ((0.35, 1.0), (0.3, 0.2)))
    r = basketball_mod.analyse_people(clip_of(up), "auto", "auto", "auto")
    assert r["shots"] == []


def test_worker_job_carries_the_sport(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(runner, "_run_in_worker", lambda job, log: sent.append(job) or {"codec": "h264"})
    for sport in runner.SPORTS:
        runner.run_pipeline("x.mp4", tmp_path, sport, log=lambda m: None)
    assert [j["sport"] for j in sent] == list(runner.SPORTS)
    assert [j["review"] for j in sent] == [True, False, False]


# ---- API and downloads ----

@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(server, "TOKEN", "")
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(path, data=None):
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}{path}", data=data,
                                     method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type"), e.read()

    yield call
    srv.shutdown()
    srv.server_close()
    server.JOBS.clear()


def add_job(tmp_path, job_id, status, files):
    (tmp_path / job_id).mkdir()
    for name, data in files.items():
        (tmp_path / job_id / name).write_bytes(data)
    server.JOBS[job_id] = {"status": status, "sport": "football", "person": "auto", "filename": "c.mp4",
                           "log": [], "summary": None, "review": None, "report": None}


ALL = {"annotated.mp4": b"video-bytes", "metrics.csv": b"frame\n0\n", "review.json": b'{"sport":"x"}'}
TYPES = {"annotated.mp4": "video/mp4", "metrics.csv": "text/csv", "review.json": "application/json"}


def test_each_download_returns_its_own_jobs_file(api, tmp_path):
    a, b = "a" * 32, "b" * 32
    add_job(tmp_path, a, "done", ALL)
    add_job(tmp_path, b, "done", {k: v + b"-b" for k, v in ALL.items()})
    for name, data in ALL.items():
        assert api(f"/api/jobs/{a}/{name}") == (200, TYPES[name], data)
        assert api(f"/api/jobs/{b}/{name}")[2] == data + b"-b"
    assert json.loads(api(f"/api/jobs/{a}")[2])["files"] == list(ALL)


def test_missing_and_unfinished_results_are_not_served(api, tmp_path):
    add_job(tmp_path, "c" * 32, "done", {"metrics.csv": b"x"})
    assert api(f"/api/jobs/{'c' * 32}/review.json")[0] == 404
    assert json.loads(api(f"/api/jobs/{'c' * 32}")[2])["files"] == ["metrics.csv"]
    for job_id, status in (("d" * 32, "running"), ("e" * 32, "failed")):
        add_job(tmp_path, job_id, status, ALL)
        assert [api(f"/api/jobs/{job_id}/{n}")[0] for n in ALL] == [404] * 3
        assert json.loads(api(f"/api/jobs/{job_id}")[2])["files"] == []
    assert api(f"/api/jobs/{'f' * 32}/review.json")[0] == 404


@pytest.mark.parametrize("sport,key", [("basketball", "review"), ("football", "report"), ("athletics", None)])
def test_report_field_follows_the_sport(api, tmp_path, monkeypatch, sport, key):
    def fake(src, job_dir, sport_, *a, **k):
        assert sport_ == sport and src.parent.name == "input" and src.name == "annotated.mp4"
        assert src.read_bytes() == b"clip"
        return {"frames_total": 1}, {"sport": sport_} if key else None

    monkeypatch.setattr(server, "run_pipeline", fake)
    started = []
    monkeypatch.setattr(server, "run_job", lambda *a, _real=server.run_job: (_real(*a), started.append(1)))
    code, _, body = api(f"/api/analyze?sport={sport}&name=annotated.mp4", b"clip")
    assert code == 202
    job_id = json.loads(body)["job_id"]
    for _ in range(200):
        if started:
            break
        threading.Event().wait(0.02)
    job = json.loads(api(f"/api/jobs/{job_id}")[2])
    assert job["status"] == "done" and job["sport"] == sport and job["filename"] == "annotated.mp4"
    assert [k for k in ("review", "report") if job[k]] == ([key] if key else [])
