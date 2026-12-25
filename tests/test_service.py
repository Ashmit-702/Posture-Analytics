"""The worker process and the API options, without loading real models."""
import pathlib
import sys
import threading
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app"):
    sys.path.insert(0, str(p))

import pytest

import runner
import server

WORKER = '''
import json, os, sys
n = 0
for line in sys.stdin:
    job = json.loads(line); n += 1
    say = lambda **d: print("@@posture " + json.dumps(d), flush=True)
    print("noise from a library", flush=True)
    say(kind="log", text=f"job {n} person {job['person']!r} arm {job['arm']}")
    if job["profile"] == "layup": sys.exit("boom")
    if job["profile"] == "free_throw": say(kind="failed", text="bad video"); continue
    open(os.path.join(job["out"], "metrics.csv"), "w").write("frame,locked,valid\\n0,1,1\\n")
    say(kind="done", codec="h264")
'''


@pytest.fixture
def worker(tmp_path, monkeypatch):
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline" / "worker.py").write_text(WORKER)
    runner.stop_worker()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    yield tmp_path
    runner.stop_worker()


def test_worker_is_reused_reports_failures_and_recovers_from_a_crash(worker):
    log = []
    go = lambda **k: runner.run_pipeline("x.mp4", worker, "basketball", log=log.append, **k)
    summary, review = go(person="2", arm="left")
    assert summary["frames_locked"] == 1 and review is None
    with pytest.raises(RuntimeError, match="bad video"):
        go(profile="free_throw")
    go()
    with pytest.raises(RuntimeError, match="crashed.*boom"):
        go(profile="layup")
    go()
    jobs = [m for m in log if m.startswith("job")]
    assert jobs[0] == "job 1 person 2 arm L"
    assert [m.split()[1] for m in jobs] == ["1", "2", "3", "4", "1"]    # a new process only after the crash
    assert not any("noise" in m for m in log)


def test_api_rejects_unknown_options():
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for query, word in (("arm=both", "arm"), ("profile=dunk", "profile"), ("person=0", "person")):
            req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/analyze?sport=basketball&{query}",
                                         data=b"", method="POST")
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=5)
            assert e.value.code == 400 and word in e.value.read().decode()
    finally:
        srv.shutdown()
        srv.server_close()
