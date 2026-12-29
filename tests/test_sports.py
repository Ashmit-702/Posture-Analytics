"""Sport routing, running, result files and the downloads."""
import json
import threading
import urllib.error
import urllib.request

from sim_legs import full, pose, runner_frames, standing       # also sets sys.path

import numpy as np
import pytest

import runner
import server
from analysis.gait import find_running
from analysis.signals import Body
from pipeline import analyse as analyse_mod
from pipeline import basketball as basketball_mod
from sim import clip_of, player

BASKETBALL_KEYS = {"shots", "shooter", "shooting_arm", "arm", "release", "issues", "wrong_frames", "correct_frames",
                   "shots_detected", "flagged_frames"}


def running_of(frames):
    return find_running(Body(dict(enumerate(frames)), 30.0, 0, len(frames) - 1, 1280, 720))


# ---- running ----

def test_running_cadence_and_knee_drive():
    run = running_of(runner_frames(step=10))
    m = {key: v["value"] for key, v in run["measurements"].items()}
    assert run["steps"] >= 5 and m["cadence"] == pytest.approx(180, abs=12)
    assert m["knee_drive_left"] == pytest.approx(32, abs=5) and abs(m["knee_drive_difference"]) <= 4


def test_walking_is_not_reported_as_running():
    assert running_of(runner_frames(lift=False, speed=2.0)) is None


# ---- routing ----

def forbid(monkeypatch, *targets):
    def boom(*a, **k):
        raise AssertionError("basketball analysis ran for another sport")
    for name in targets:
        monkeypatch.setattr(name, boom)


BASKETBALL_CODE = ("pipeline.basketball.analyse_people", "pipeline.analyse.analyse_basketball",
                   "analysis.shots.find_shots", "pipeline.shooter.find_shots", "pipeline.basketball.review_shot")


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
    forbid(monkeypatch, "pipeline.analyse.analyse_event_clip")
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
    assert [j["review"] for j in sent] == [True, False, False] and list(runner.SPORTS)[2] == "handball"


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
    server.JOBS[job_id] = {"status": status, "sport": "handball", "person": "auto", "filename": "c.mp4",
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


@pytest.mark.parametrize("sport,key", [("basketball", "review"), ("handball", "report"), ("athletics", None)])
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
