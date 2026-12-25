"""Regression tests: phantom people, frame validity, summary filtering, "not assessed"."""
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "tests"):
    sys.path.insert(0, str(p))

import cv2
import numpy as np
import pytest

from pipeline import analyse as analyse_mod
from pipeline.form_review import RULES
from pipeline.person_lock import PersonLock
from pipeline.pose_rtmw import detect_people
from runner import summarise

W, H = 320, 240


def person(low=()):
    """An upright, fully visible person; joints listed in `low` get low confidence."""
    kp = np.full((133, 2), 100.0)
    body = {0: (100, 30), 5: (90, 60), 6: (110, 60), 7: (85, 90), 8: (115, 90), 9: (85, 120), 10: (115, 60),
            11: (92, 120), 12: (108, 120), 13: (92, 160), 14: (108, 160), 15: (92, 200), 16: (108, 200),
            100: (85, 130), 121: (115, 50)}
    for j, xy in body.items():
        kp[j] = xy
    sc = np.full(133, 0.9)
    sc[list(low)] = 0.2
    return kp, sc


class FakeModel:
    """One entry per frame: a list of (kp, sc) detections. An empty list means nobody was found."""

    def __init__(self, frames):
        self.frames = iter(frames)
        self.pose_calls = 0

    def det_model(self, img):
        self.current = next(self.frames)
        return np.array([[70 + 90 * i, 20, 130 + 90 * i, 210] for i in range(len(self.current))], float).reshape(-1, 4)

    def pose_model(self, img, bboxes):
        assert len(bboxes), "pose must never run on the whole frame"
        self.pose_calls += 1
        return np.stack([p[0] for p in self.current]), np.stack([p[1] for p in self.current])


def run(tmp_path, monkeypatch, frames, review=True):
    src = tmp_path / "in.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for _ in frames:
        vw.write(np.zeros((H, W, 3), np.uint8))
    vw.release()
    model = FakeModel(frames)
    monkeypatch.setattr(analyse_mod, "build_model", lambda device="cuda": model)
    out = tmp_path / "out"
    res = analyse_mod.analyse(src, out, device="cpu", review=review, log=lambda m: None)
    with open(out / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    return res, out, rows, model


# ---- no detection and phantom people ----

def test_no_detection_returns_nobody_and_skips_pose():
    model = FakeModel([[]])
    kps, scs = detect_people(model, None)
    assert len(kps) == 0 and len(scs) == 0
    assert model.pose_calls == 0


def test_detection_with_too_few_confident_joints_is_rejected():
    false_positive = person(low=range(2, 133))  # two confident body joints
    real = person()
    kps, scs = detect_people(FakeModel([[false_positive, real]]), None)
    assert len(kps) == 1
    assert np.array_equal(scs[0], real[1])


def test_phantom_is_never_locked():
    model = FakeModel([[], [person(low=range(133))], [person()]])
    lock = PersonLock(W, H)
    picks = [lock.update(i, *detect_people(model, None)) for i in range(3)]
    assert picks == [None, None, 0]
    assert lock.lock_frame == 2


@pytest.mark.parametrize("review", [True, False])
@pytest.mark.parametrize("frame", [[], [person(low=range(2, 133))]], ids=["nobody", "false person"])
def test_clip_without_people_is_not_analysed(tmp_path, monkeypatch, frame, review):
    res, out, rows, model = run(tmp_path, monkeypatch, [frame] * 20, review)
    assert res["locked"] == 0 and (frame or model.pose_calls == 0)
    assert [(r["locked"], r["valid"], r["knee_R"]) for r in rows] == [("0", "0", "")] * 20
    assert (out / "annotated.mp4").stat().st_size > 0
    assert list((out / "frames").iterdir()) == []
    assert summarise(out, "basketball")["metrics"] == {}
    if review:
        r = res["review"]
        assert r["status"] == "no_person" and r["shooting_arm"] is None
        assert r["conclusion"]["rating"] == "Not enough data"
        assert [i["assessed_frames"] for i in r["issues"]] == [0] * (len(RULES) + 1)   # plus the retired wrist rule
        assert r["correct_frames"] == []


# ---- validity ----

@pytest.mark.parametrize("review", [True, False])
def test_csv_valid_reflects_the_validity_check(tmp_path, monkeypatch, review):
    frames = [[person()]] * 17 + [[person(low=[16])]] * 3  # right ankle unreliable
    res, _, rows, _ = run(tmp_path, monkeypatch, frames, review)
    assert [r["locked"] for r in rows] == ["1"] * 20
    assert [r["valid"] for r in rows] == ["1"] * 17 + ["0"] * 3
    assert rows[18]["knee_R"] == "" and rows[18]["knee_L"] != ""
    if review:
        assert res["review"]["usable_frames"] == 17


def test_person_who_does_not_shoot_is_not_assessed(tmp_path, monkeypatch):
    res, out, _, _ = run(tmp_path, monkeypatch, [[person()]] * 40)
    review = res["review"]
    assert review["status"] == "only_person" and review["shots"] == []
    assert all(i["state"] == "not_assessed" and i["assessed_frames"] == 0 for i in review["issues"])
    assert review["correct_frames"] == [] and [p.name for p in (out / "frames").iterdir()] == ["people.jpg"]
    assert review["conclusion"]["rating"] == "Not enough data"


# ---- summary ----

def test_summary_uses_only_valid_frames(tmp_path):
    (tmp_path / "metrics.csv").write_text(
        "frame,locked,valid,knee_L,knee_R,trunk_lean\n"
        "0,1,1,100,,10\n"
        "1,1,0,5,5,80\n"
        "2,1,1,120,150,20\n"
        "3,0,0,,,\n")
    s = summarise(tmp_path, "athletics")
    assert (s["frames_total"], s["frames_locked"], s["frames_lost"]) == (4, 3, 1)
    assert s["metrics"]["knee_L"] == {"mean": 110, "min": 100, "max": 120}
    assert s["metrics"]["knee_R"] == {"mean": 150, "min": 150, "max": 150}
    assert s["metrics"]["trunk_lean"]["max"] == 20
