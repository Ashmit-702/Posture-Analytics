"""Basketball engine: shooter, shots, phases, arm, measurements, rules, reports.

Synthetic players (tests/sim.py) cover the cases; recorded keypoints of real clips
(tests/data) guard against tuning to the simulator.
"""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "tools", ROOT / "tests"):
    sys.path.insert(0, str(p))

import cv2
import numpy as np
import pytest

import validate_basketball as V
from analysis.basketball_config import RULE_LIMITS
from pipeline import pose_rtmw
from pipeline.basketball import analyse_basketball, analyse_people
from pipeline.form_review import RULES, conclude, judge, summarise_rules
from pipeline.tracker import SceneMonitor, Tracker, drop_duplicates
from sim import RELEASE, box_of, clip_of, player

LABELS = json.loads(V.LABELS.read_text(encoding="utf-8"))["clips"]


def run(*people, person="auto", arm="auto", profile="auto", **kw):
    return analyse_people(clip_of(*people, **kw), person, arm, profile)


def measured(shot, mid):
    return shot["measurements"][mid]["value"]


def state(shot, rule):
    return next(c["state"] for c in shot["checks"] if c["id"] == rule)


def standing(i):
    return (0.1, -1.0), (-0.1, -1.0)


def hide(frames, joints, when=lambda i: True, conf=0.1):
    out = []
    for i, (kp, sc) in enumerate(frames):
        sc = sc.copy()
        if when(i):
            sc[list(joints)] = conf
        out.append((kp, sc))
    return out


# ---- who shoots ----

def test_no_person():
    r = run()
    assert r["pick"]["status"] == "no_person" and r["shots"] == []
    assert r["conclusion"]["rating"] == "Not enough data" and r["quality"]["rating"] == "unsuitable"


def test_shooter_is_whoever_shoots_not_the_largest_or_most_central():
    bystander = player(motion=standing, at=(640, 420))
    big = [(kp * 1.4 - [250, 180], sc) for kp, sc in bystander]
    shooter = [(kp * 0.7 + [20, 100], sc) for kp, sc in player(at=(150, 420))]
    r = run(big, shooter)
    assert r["pick"]["status"] == "identified"
    assert r["pick"]["group"][0].track.id == 2 and r["pick"]["group"][0].number != 1


def test_two_equal_shooters_are_ambiguous_and_nothing_is_judged():
    r = run(player(at=(300, 420)), player(at=(900, 420), seed=1))
    assert r["pick"]["status"] == "ambiguous" and r["pick"]["group"] == []
    assert r["shots"] == [] and r["conclusion"]["checks_made"] == 0
    assert "More than one person" in r["conclusion"]["text"]


def test_manual_choice_overrides_and_unknown_number_is_reported():
    people = player(at=(300, 420)), player(at=(900, 420), seed=1, arm="L")
    picked = {n: run(*people, person=n) for n in (1, 2)}
    assert {r["pick"]["group"][0].track.id for r in picked.values()} == {1, 2}
    assert all(r["pick"]["status"] == "manual" and len(r["shots"]) == 1 for r in picked.values())
    assert run(*people, person=9)["pick"]["status"] == "not_found"


def test_several_people_without_a_shot():
    r = run(player(motion=standing, at=(300, 420)), player(motion=standing, at=(900, 420)))
    assert r["pick"]["status"] == "no_shot" and r["conclusion"]["rating"] == "Not enough data"


# ---- tracking ----

def follow(paths, hidden=(), colours=None, size=(80, 200)):
    """Track moving boxes; returns {track id: [person index per frame]}."""
    tr, who = Tracker(30), {}
    for i in range(len(paths[0])):
        seen = [p for p in range(len(paths)) if (p, i) not in hidden]
        boxes = [np.array([paths[p][i] - size[0] / 2, 100, paths[p][i] + size[0] / 2, 100 + size[1]], float) for p in seen]
        for p, t in zip(seen, tr.update(i, boxes, [colours[p] if colours else None for p in seen])):
            who.setdefault(t.id, []).append(p)
    return who


def test_crossing_players_keep_their_identity():
    red, blue = np.array([60.0, 180, 150]), np.array([60.0, 130, 60])
    who = follow([np.linspace(100, 700, 60), np.linspace(700, 100, 60)], colours=[red, blue])
    assert len(who) == 2 and all(len(set(v)) == 1 for v in who.values())


def test_short_occlusion_keeps_the_track():
    hidden = {(0, i) for i in range(20, 30)}
    who = follow([np.linspace(300, 360, 60), np.full(60, 800)], hidden)
    assert sorted(len(v) for v in who.values()) == [50, 60]


def test_good_match_is_not_given_up_for_an_impossible_one():
    # a crowd far away must not make the solver reshuffle a perfect match
    who = follow([np.full(20, 200)] + [np.linspace(900 + 90 * k, 960 + 90 * k, 20) for k in range(8)],
                 hidden={(k, i) for k in range(4, 9) for i in range(0, 20, 3)})
    assert [v for v in who.values() if 0 in v] == [[0] * 20]


def test_duplicate_boxes_are_dropped():
    boxes = np.array([[0, 0, 100, 200], [3, 2, 101, 205], [300, 0, 400, 200]], float)
    assert len(drop_duplicates(boxes)) == 2


def test_camera_movement_ignores_people():
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (400, 700, 3), np.uint8), (0, 0), 3)
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    person = cv2.GaussianBlur(rng.integers(0, 255, (220, 160, 3), np.uint8), (0, 0), 3)

    def frame(camera, body):
        f = scene[20 + camera:380 + camera, 20:660].copy()
        f[100 + body:320 + body, 240:400] = person
        return f
    for camera, body in ((0, -12), (6, 0)):
        m = SceneMonitor()
        assert not m.is_cut(frame(0, 0)) and not m.is_cut(frame(camera, body))
        dx, dy = m.shift([[240, 100 + min(body, 0), 400, 320]], 640)
        assert abs(dx) < 1 and abs(dy + camera) < 1


# ---- shots and phases ----

def test_one_shot_with_ordered_phases():
    r = run(player(shots=(30,)))
    assert len(r["shots"]) == 1
    s = r["shots"][0]
    frames = [s["events"][e]["frame"] for e in ("dip", "set_point", "release", "landing")]
    assert None not in frames and frames == sorted(frames)
    assert abs(s["events"]["release"]["frame"] - (30 + RELEASE)) <= 3
    assert s["events"]["release"]["status"] == "estimated" and not s["events"]["release"]["confirmed_by_ball"]
    assert s["events"]["release"]["seconds"] == pytest.approx(s["events"]["release"]["frame"] / 30, abs=0.01)
    assert s["type"] == "jump_shot"
    ends = [(a, b) for _, a, b in s["phases"]]
    assert all(a <= b for a, b in ends) and all(x[1] + 1 == y[0] for x, y in zip(ends, ends[1:]))


def test_rising_onto_the_toes_is_not_a_jump():
    frames = player(jump=0.0)
    for i, (kp, _) in enumerate(frames):
        if 44 <= i <= 70:       # heels and ankles go up, toes stay
            kp[[15, 16, 19, 22], 1] -= 0.14 * 100
    s = run(frames)["shots"][0]
    assert s["type"] == "set_shot" and s["jump_height"] is None and s["events"]["landing"]["frame"] is None


def test_one_handed_finish_before_going_out_of_sight():
    """The other hand never rises, and what is seen after the gap is not part of the finish."""
    def motion(i):
        up = np.clip((i - 40) / 8, 0, 1)
        return (0.3 - 0.1 * up, -0.6 + 1.7 * up), (0.25 - 0.1 * up, -0.6 - 0.3 * up)
    frames = player(motion=motion)
    for i in range(54, 62):
        frames[i] = None
    for i in range(62, 100):
        frames[i] = player(n=1, motion=standing)[0]
    r = run(frames)
    assert [s["type"] for s in r["shots"]] == ["layup"] and r["arm"] == "R"
    assert r["conclusion"]["rating"] == "Measured only"


def test_shot_cut_in_two_by_a_sudden_shift_counts_once():
    """Real recording: the pose jumps at frame 47, in the middle of the only shot (release 53)."""
    clip = V.load_clip(V.DATA / "split_shot.npz")
    r = analyse_people(clip, 1, "auto", "auto")
    assert [b.start for b in r["people"][0].bodies][:2] == [0, 47]
    assert [s["events"]["release"]["frame"] for s in r["shots"]] == [54]


def test_several_shots_in_one_clip():
    r = run(player(n=250, shots=(20, 100, 180)))
    assert [abs(s["events"]["release"]["frame"] - f - RELEASE) <= 3 for s, f in zip(r["shots"], (20, 100, 180))] == [True] * 3


@pytest.mark.parametrize("name,motion", [
    ("standing", standing),
    ("walking", lambda i: ((0.35 * np.sin(i / 5), -1.0), (-0.35 * np.sin(i / 5), -1.0))),
    ("stretching with wide arms", lambda i: ((0.9 * np.cos(i / 25), 1.1 * np.sin(i / 25)), (-0.9 * np.cos(i / 25), 1.1 * np.sin(i / 25)))),
    ("waving one arm", lambda i: ((0.3, 0.6 + 0.4 * np.sin(i / 4)), (-0.1, -1.0))),
    ("picking the ball up", lambda i: ((0.3, -1.05 + 0.6 * np.clip((i - 40) / 20, 0, 1)), (0.25, -1.05 + 0.6 * np.clip((i - 40) / 20, 0, 1)))),
    ("holding the ball overhead", lambda i: ((0.1, 0.7), (0.0, 0.7))),
])
def test_other_movements_are_not_shots(name, motion):
    r = run(player(motion=motion))
    assert [s for s in r["shots"] if s["status"] == "detected"] == []
    assert r["conclusion"]["rating"] == "Not enough data"


def test_clip_that_starts_during_the_shot():
    r = run(player(shots=(30,))[44:])
    assert all(s["events"]["dip"]["frame"] is None for s in r["shots"])
    assert all(state(s, "knee_bend") == "not_assessed" for s in r["shots"])


def test_clip_that_ends_at_the_release_gives_no_release_verdict():
    r = run(player(shots=(30,))[:30 + RELEASE + 1])
    for s in r["shots"]:
        assert s["events"]["release"]["status"] == "uncertain"
        assert state(s, "follow_through") == state(s, "arm_extension") == "not_assessed"


# ---- shooting arm ----

@pytest.mark.parametrize("arm,facing,view", [("R", 1, "side"), ("L", 1, "side"), ("R", -1, "side"),
                                             ("L", -1, "side"), ("R", 1, "front"), ("L", 1, "front")])
def test_shooting_arm(arm, facing, view):
    r = run(player(arm=arm, facing=facing, view=view))
    assert r["arm"] == arm and r["arm_confidence"] > 0.6


def test_near_tie_is_undecided_and_can_be_overridden():
    frames = player(both_arms=True, view="front")
    r = run(frames)
    assert r["arm"] is None
    assert measured(r["shots"][0], "elbow_extension") is None
    assert state(r["shots"][0], "arm_extension") == "not_assessed"
    forced = run(frames, arm="L")
    assert forced["arm"] == "L" and measured(forced["shots"][0], "elbow_extension") is not None


# ---- visibility ----

def test_short_dropout_is_bridged():
    frames = player()
    for i in (40, 41):
        frames[i] = None
    r = run(frames)
    assert len(r["shots"]) == 1 and abs(r["shots"][0]["events"]["release"]["frame"] - 30 - RELEASE) <= 3


def test_hidden_shooting_hand_gives_no_arm_verdict():
    r = run(hide(player(), (8, 10), lambda i: i > 45), player(motion=standing, at=(900, 420)), person=1)
    for s in r["shots"]:
        assert state(s, "arm_extension") == "not_assessed" and state(s, "elbow_flare") == "not_assessed"
    assert "arm extension" in r["conclusion"]["not_assessed"]


def test_hidden_hip_leaves_only_body_lean_unassessed():
    s = run(hide(player(), (11,), lambda i: i > 44))["shots"][0]
    assert state(s, "trunk_lean") == "not_assessed" and measured(s, "trunk_lean") is None
    assert state(s, "arm_extension") == "no_issue"


def test_cropped_legs_are_not_judged():
    r = run([(kp + [0, 230], sc) for kp, sc in player()], h=700)     # knees and feet below the picture
    s = r["shots"][0]
    assert measured(s, "knee_flexion") is None and state(s, "knee_bend") == "not_assessed"
    assert any(f["topic"] == "legs" for f in r["quality"]["findings"])


# ---- measurements ----

def test_camera_view_gates_measurements():
    side, front = run(player())["shots"][0], run(player(view="front"))["shots"][0]
    assert (side["view"], front["view"]) == ("side", "front")
    assert measured(side, "knee_flexion") > 40 and measured(front, "knee_flexion") is None
    assert measured(side, "elbow_flare") is None and measured(front, "elbow_flare") is not None
    assert "front" in side["measurements"]["elbow_flare"]["reason"]


@pytest.mark.parametrize("facing", [1, -1])
@pytest.mark.parametrize("lean", [15, -15])
def test_trunk_lean_is_signed_by_facing_direction(facing, lean):
    s = run(player(lean=lean, facing=facing))["shots"][0]
    assert measured(s, "trunk_lean") == pytest.approx(lean, abs=3)


def test_arm_pointing_at_the_camera_is_not_measured():
    frames = player()
    for i, (kp, _) in enumerate(frames):        # shorten the forearm in the picture around the release
        if i >= 47:
            kp[10] = kp[8] + (kp[10] - kp[8]) * 0.4
    r = run(frames, arm="R")
    assert all(measured(s, "elbow_extension") is None for s in r["shots"])


def test_unmeasured_values_are_none_never_zero():
    for r in (run(player()), run(player(view="front")), run(player(both_arms=True))):
        for m in r["shots"][0]["measurements"].values():
            assert (m["value"] is None) == (m["status"] == "not_measured") and (m["value"] is not None or m["reason"])


# ---- rules ----

@pytest.mark.parametrize("rule,bad,good", [
    ("knee_bend", dict(dip=0.0), dict()),
    ("arm_extension", dict(reach=1.02), dict()),
    ("trunk_lean", dict(lean=32), dict()),
    ("elbow_flare", dict(view="front", flare=0.9), dict(view="front", flare=0.05)),
    ("follow_through", dict(hold=-1), dict()),
])
def test_rules_flag_a_fault_and_pass_good_form(rule, bad, good):
    assert state(run(player(**good), arm="R")["shots"][0], rule) == "no_issue"
    assert state(run(player(**bad), arm="R")["shots"][0], rule) == "issue"


@pytest.mark.parametrize("rule", [r["id"] for r in RULES])
def test_values_near_the_limit_are_not_called(rule):
    lim = RULE_LIMITS[rule]
    edge, sign = (lim["min"], 1) if "min" in lim else (lim["max"], -1)
    assert judge(rule, edge) == judge(rule, edge + 0.9 * lim["margin"]) == judge(rule, edge - 0.9 * lim["margin"]) == "too_close"
    assert judge(rule, edge + sign * 1.1 * lim["margin"]) == "no_issue"
    assert judge(rule, edge - sign * 1.1 * lim["margin"]) == "issue"


def test_elbow_far_across_the_body_is_not_called_fine():
    assert judge("elbow_flare", -0.9) == "not_assessed"


def test_layup_profile_measures_but_does_not_judge():
    r = run(player(), profile="layup")
    assert {c["state"] for c in r["shots"][0]["checks"]} == {"not_applicable"}
    assert r["conclusion"]["rating"] == "Measured only" and r["conclusion"]["not_assessed"] == []


def checks(**states):
    return [{"id": r["id"], "state": states.get(r["id"], "not_assessed"), "reason": "x"} for r in RULES]


@pytest.mark.parametrize("per_shot,expected", [
    (["issue", "issue", "no_issue"], "issue"), (["issue", "no_issue", "no_issue"], "occasional_issue"),
    (["no_issue", "not_assessed"], "no_issue"), (["too_close", "not_assessed"], "insufficient_evidence"),
    (["not_assessed"], "not_assessed"), ([], "not_assessed")])
def test_rule_summary_states(per_shot, expected):
    issues = summarise_rules([(i + 1, checks(knee_bend=s)) for i, s in enumerate(per_shot)])
    assert next(i for i in issues if i["id"] == "knee_bend")["state"] == expected


def test_thin_evidence_is_never_praise():
    shots = [{"status": "detected"}]
    one = conclude(shots, summarise_rules([(1, checks(knee_bend="no_issue"))]))
    none = conclude(shots, summarise_rules([(1, checks())]))
    assert one["rating"] == "Partly assessed" and "body lean" in one["not_assessed"]
    assert none["rating"] == "Not enough data" and none["checks_made"] == 0
    for c in (one, none, conclude([], summarise_rules([]))):
        assert "good" not in (c["rating"] + c["text"]).lower() and c["exercises"] == []


def test_advice_is_only_given_for_assessed_issues():
    r = run(player(lean=32))
    assert [p["title"] for p in r["conclusion"]["problems"]] == ["Body leans at release"]
    assert {e["for"] for e in r["conclusion"]["exercises"]} == {"Body leans at release"}


# ---- footage ----

def test_low_quality_footage_is_reported():
    clip = clip_of([(kp * 0.25, sc) for kp, sc in player()], fps=15.0)
    clip["crops"] = {(1, i): (3.0, 20.0) for i in range(0, 100, 3)}
    q = analyse_people(clip, 1, "auto", "auto")["quality"]
    assert {"frame rate", "distance", "sharpness", "lighting"} <= {f["topic"] for f in q["findings"]}
    assert q["rating"] != "good" and all(f["advice"] for f in q["findings"])


# ---- recorded clips ----

@pytest.mark.parametrize("name", [n for n, c in LABELS.items() if len(c["shots"])])
def test_recorded_clip(name):
    r = analyse_people(V.load_clip(V.DATA / f"{name}.npz"), "auto", "auto", "auto")
    assert r["pick"]["status"] == "identified"
    pairs, extra = V.match([s for s in r["shots"] if s["status"] == "detected"], LABELS[name]["shots"])
    # finishes: one shot is hidden behind a mannequin
    missed = {"finishes": 1}.get(name, 0)
    assert extra == []
    assert sum(s is None for _, s in pairs) <= missed
    for truth, s in pairs:
        if s:
            rel = s["events"]["release"]
            assert rel["status"] == "uncertain" or abs(rel["frame"] - truth["release"]) <= 3
            assert r["arm"] == truth.get("arm", r["arm"])


@pytest.mark.parametrize("name", [n for n, c in LABELS.items() if any("phases" in s for s in c["shots"])])
def test_recorded_phases(name):
    r = analyse_people(V.load_clip(V.DATA / f"{name}.npz"), "auto", "auto", "auto")
    for truth, s in V.match(r["shots"], LABELS[name]["shots"])[0]:
        if "phases" not in truth:
            continue
        at = {k: e["frame"] for k, e in s["events"].items()}
        assert abs(at["dip"] - truth["phases"]["dip"][0]) <= truth["phases"]["dip"][1]
        assert abs(at["set_point"] - truth["phases"]["set_point"][0]) <= 8      # tends to be early
        if truth["phases"].get("landing"):
            assert abs(at["landing"] - truth["phases"]["landing"][0]) <= 2
        if truth["type"] == "set":
            assert s["type"] == "set_shot" and at["landing"] is None


def test_recorded_manual_choice_in_a_crowd():
    clip = V.load_clip(V.DATA / "wc_tolo_freethrow.npz")
    auto = analyse_people(clip, "auto", "auto", "auto")
    shooter = auto["pick"]["group"][0]
    seen = set()
    for n in range(1, len(auto["people"]) + 1):
        r = analyse_people(clip, n, "auto", "auto")
        assert r["pick"]["status"] == "manual" and n in [p.number for p in r["pick"]["group"]]
        seen.add(next(p.track.id for p in r["pick"]["group"] if p.number == n))
        if n == shooter.number:
            assert [s["events"]["release"] for s in r["shots"]] == [s["events"]["release"] for s in auto["shots"]]
    assert len(seen) == len(auto["people"])
    left = analyse_people(clip, shooter.number, "L", "auto")
    assert left["arm"] == "L" and left["arm_reason"] == "set by the user"
    assert measured(left["shots"][0], "elbow_extension") != measured(auto["shots"][0], "elbow_extension")


@pytest.mark.parametrize("name", ["kick", "wc_tiro_de_salto"])
def test_recorded_clip_without_a_shot(name):
    r = analyse_people(V.load_clip(V.DATA / f"{name}.npz"), "auto", "auto", "auto")
    assert r["pick"]["group"] == [] and r["conclusion"]["rating"] == "Not enough data"


@pytest.mark.parametrize("name", ["bb_2278", "bb_44444", "wc_mcandrew_freethrow"])
def test_mirrored_clip_is_left_handed(name):
    clip = V.load_clip(V.DATA / f"{name}.npz")
    left, right = [1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19, 100], [2, 4, 6, 8, 10, 12, 14, 16, 20, 21, 22, 121]
    for t in clip["tracks"]:
        for f, (kp, sc) in t.poses.items():
            kp, sc = kp.copy(), sc.copy()
            kp[left + right], sc[left + right] = kp[right + left], sc[right + left]
            kp[:, 0] = clip["w"] - 1 - kp[:, 0]
            t.poses[f] = (kp, sc)
        t.boxes = {f: np.array([clip["w"] - 1 - b[2], b[1], clip["w"] - 1 - b[0], b[3]]) for f, b in t.boxes.items()}
    clip["camera"] = clip["camera"] * [-1, 1]
    r = analyse_people(clip, "auto", "auto", "auto")
    assert r["arm"] == "L" and len(r["shots"]) == len(LABELS[name]["shots"])


# ---- whole pipeline, with fake models ----

class FakeModel:
    """people: one frame list per person. pose_model answers for the boxes it is given."""

    def __init__(self, *people):
        self.people, self.i, self.pose_calls = people, -1, 0

    def det_model(self, img):
        self.i += 1
        self.now = [p[self.i] for p in self.people if p[self.i] is not None]
        return np.array([box_of(k) for k, _ in self.now]).reshape(-1, 4)

    def pose_model(self, img, bboxes):
        assert len(bboxes)
        self.pose_calls += 1
        pick = [min(self.now, key=lambda v: np.abs(box_of(v[0]) - b).sum()) for b in bboxes]
        return np.stack([k for k, _ in pick]), np.stack([s for _, s in pick])


def video(path, n, w=640, h=720):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for _ in range(n):
        vw.write(np.full((h, w, 3), 90, np.uint8))
    vw.release()
    return path


def full_run(tmp_path, *people, **kw):
    src = video(tmp_path / "in.mp4", len(people[0]))
    analyse_basketball(src, tmp_path / "out", FakeModel(*people), log=lambda m: None, **kw)
    out = tmp_path / "out"
    with open(out / "metrics.csv") as f:
        return json.loads((out / "review.json").read_text(encoding="utf-8")), list(csv.DictReader(f)), out


def test_report_of_a_full_run(tmp_path):
    review, rows, out = full_run(tmp_path, player(lean=32))
    # keys the API clients of the first version read
    assert {"clip", "shooting_arm", "total_frames", "usable_frames", "flagged_frames", "release", "issues",
            "wrong_frames", "correct_frames", "conclusion", "disclaimer"} <= set(review)
    assert review["status"] == "identified" and review["shooting_arm"] == "right" and review["shots_detected"] == 1
    wrong = [p["id"] for f in review["wrong_frames"] for p in f["problems"]]
    assert wrong == ["leaning"]
    for f in review["wrong_frames"] + review["correct_frames"]:
        assert (out / f["image"]).stat().st_size > 0
    assert (out / "frames" / "people.jpg").exists()
    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    assert sum(cap.read()[0] for _ in range(130)) == 100
    assert len(rows) == 100 and {r["phase"] for r in rows if r["shot"] == "1"} >= {"upward motion", "follow-through"}


# What clients of the first version read. Changing any of this breaks them.
OLD_ISSUE = {"id": str, "title": str, "severity": str, "why": str, "fix": str, "short": str, "count": int, "check": str,
             "assessed_frames": int, "frames": list}
OLD_IDS = {"elbow_out", "arm_not_extended", "no_wrist_flick", "leaning", "not_bending_knees"}


def test_api_contract_of_the_first_version(tmp_path):
    review, rows, _ = full_run(tmp_path, player(n=250, shots=(20, 100, 180), lean=32))
    assert OLD_IDS <= {i["id"] for i in review["issues"]}
    for issue in review["issues"]:
        assert all(type(issue[k]) is t for k, t in OLD_ISSUE.items())
        assert 0 <= issue["count"] <= issue["assessed_frames"]
        assert all({"frame", "seconds", "image"} <= set(f) for f in issue["frames"])
    lean = next(i for i in review["issues"] if i["id"] == "leaning")
    assert lean["rule"] == "trunk_lean" and lean["count"] == lean["assessed_shots"] == 3
    assert review["flagged_frames"] == 3 <= review["usable_frames"]
    problem = review["wrong_frames"][0]["problems"][0]
    assert {"id", "title", "measured", "target", "correction", "fix"} <= set(problem) and problem["id"] == "leaning"
    c = review["conclusion"]
    assert {"rating", "text", "problems", "exercises", "not_assessed"} <= set(c)
    assert {"title", "frames", "short"} <= set(c["problems"][0]) and {"for", "drill"} <= set(c["exercises"][0])
    # release angles keep their old meaning: the values of that frame, unsigned, straight wrist = 180
    rel = review["release"]
    row = rows[rel["frame"]]
    assert rel["wrist_flex"] == round(float(row["wrist_R"])) > 150 and rel["elbow_angle"] == round(float(row["elbow_R"]))
    assert rel["trunk_lean"] == pytest.approx(32, abs=2)
    assert list(rows[0])[:10] == ["frame", "locked", "valid", "knee_L", "knee_R", "hip_L", "hip_R", "trunk_lean", "wrist_L", "wrist_R"]


def test_flagged_frames_is_not_limited_by_the_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.basketball.GALLERY", 1)
    review, _, _ = full_run(tmp_path, player(n=170, shots=(20, 100), lean=32))
    assert len(review["wrong_frames"]) == 1 and review["flagged_frames"] == 2


def test_csv_leaves_unreliable_joints_blank(tmp_path):
    _, rows, _ = full_run(tmp_path, hide(player(), (15,), lambda i: i < 20))
    assert all(r["knee_L"] == "" and r["knee_R"] != "" for r in rows[:20]) and rows[30]["knee_L"] != ""


def test_ambiguous_run_measures_nobody_but_shows_the_choice(tmp_path):
    review, rows, out = full_run(tmp_path, player(at=(160, 420)), player(at=(480, 420), seed=1))
    assert review["status"] == "ambiguous" and review["shooting_arm"] is None
    assert {r["locked"] for r in rows} == {"0"} and review["wrong_frames"] == review["correct_frames"] == []
    assert [p["number"] for p in review["people"]] == [1, 2] and (out / review["people_image"]).exists()


# ---- inference helpers ----

def test_batched_pose_pads_to_fixed_sizes_and_returns_only_real_people():
    sizes = []

    class Session:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})]

        def run(self, _, feeds):
            batch = next(iter(feeds.values()))
            sizes.append(len(batch))
            return batch[:, 0, 0, :1], batch[:, 0, 0, :1]

    class Pose:
        session = Session()

        def preprocess(self, frame, box):
            return np.full((4, 3, 3), box[0], np.float32), box[:2], box[2:]

        def postprocess(self, outputs, centre, scale):
            return np.full((1, 133, 2), outputs[0][0, 0]), np.ones((1, 133))

    model = type("M", (), {"pose_model": Pose()})
    for n in (2, 3, 5, 8, 9):
        kp, sc = pose_rtmw.poses_for_boxes(model, None, np.arange(n)[:, None] * np.ones(4))
        assert len(kp) == len(sc) == n and [k[0, 0] for k in kp] == list(range(n))
    assert sizes == [2, 4, 8, 8, 9]


def test_existing_sports_get_poses_that_do_not_depend_on_batching():
    """On CUDA a batch shifts the scores a little and can flip a tie between two joint positions.
    Football and athletics must get the single-person result, even with others in the frame."""
    class Session:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})]

        def run(self, _, feeds):
            raise AssertionError("a batch was used")

    class Pose:
        session = Session()

        def __call__(self, frame, bboxes):
            return np.stack([np.full((133, 2), b[0]) for b in bboxes]), np.ones((len(bboxes), 133))

    boxes = np.arange(3)[:, None] * np.ones(4)
    model = type("M", (), {"pose_model": Pose(), "det_model": lambda self, f: boxes})()
    kp, _ = pose_rtmw.detect_people(model, None)
    assert [k[0, 0] for k in kp] == [0, 1, 2]


@pytest.mark.parametrize("providers,expected", [(["CPUExecutionProvider"], "cpu"),
                                                (["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda")])
def test_real_inference_device_is_reported(monkeypatch, providers, expected):
    part = type("P", (), {"session": type("S", (), {"get_providers": lambda self: providers})()})()
    model = type("M", (), {"det_model": part, "pose_model": part})()
    assert pose_rtmw.inference_device(model) == expected
    monkeypatch.setattr(pose_rtmw, "Wholebody", lambda **k: model)
    said = []
    pose_rtmw.build_model("cuda", log=said.append)
    assert bool(said) == (expected == "cpu")
    if expected == "cpu":
        monkeypatch.setenv("POSTURE_REQUIRE_GPU", "1")
        with pytest.raises(RuntimeError, match="running on the CPU"):
            pose_rtmw.build_model("cuda")


def test_a_launch_angle_from_the_ball_reaches_the_shot_and_is_absent_without_a_ball_model():
    def watched(found):
        for _, raw in found:
            raw["ball_launch"] = (52.0, 3.1)

    clip = clip_of(player())
    shot = analyse_people(clip, "auto", "auto", "auto", watched)["shots"][0]
    assert shot["view"] in ("side", "oblique")
    assert measured(shot, "launch_angle") == 52 and measured(shot, "arc_height") == 3.1
    assert "launch_angle" not in analyse_people(clip, "auto", "auto", "auto")["shots"][0]["measurements"]


def test_launch_angle_is_withheld_when_the_shot_is_not_seen_from_the_side():
    from analysis.measurements import METRICS
    assert METRICS["launch_angle"]["views"] == ("side",)


def test_a_ball_still_in_the_hand_moves_the_release_later_but_does_not_confirm_it():
    def held(found):
        for body, raw in found:
            raw["ball_held"] = raw["found"][raw["lead"]]["release"] + 4

    clip = clip_of(player())
    before = analyse_people(clip, "auto", "auto", "auto")["shots"][0]["events"]["release"]
    after = analyse_people(clip, "auto", "auto", "auto", held)["shots"][0]["events"]["release"]
    assert after["frame"] == before["frame"] + 4 and not after["confirmed_by_ball"]
    assert "still in the hand" in after["note"]


def test_held_until_needs_an_unbroken_hold_that_outlasts_the_arm_estimate():
    from analysis import ball
    hands = {f: [(0.0, 0.0)] for f in range(40)}
    at_hand = lambda frames: {f: [(0.9, 5.0, 0.0)] for f in frames}
    assert ball.held_until(at_hand(range(10, 27)), hands, 100.0, 20, 30.0) == 26
    assert ball.held_until(at_hand(range(10, 22)), hands, 100.0, 20, 30.0) is None          # one frame is no evidence
    assert ball.held_until(at_hand(range(28, 34)), hands, 100.0, 20, 30.0) is None          # caught afterwards
    gone_and_back = {**at_hand([18, 19, 20]), **at_hand([29, 30])}
    assert ball.held_until(gone_and_back, hands, 100.0, 20, 30.0) is None
