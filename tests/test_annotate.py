import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from pipeline import annotate


@pytest.mark.parametrize("side", ["L", "R", None])
def test_no_valid_keypoints(monkeypatch, side):
    drawn, hud_lines = [], []
    for name in ("draw_locked", "skeleton", "angle_arc", "label"):
        monkeypatch.setattr(annotate, name, lambda *a, _n=name, **k: drawn.append(_n))
    monkeypatch.setattr(annotate, "hud", lambda img, lines, *a: hud_lines.extend(lines))
    img = np.zeros((480, 640, 3), np.uint8)
    kp = np.full((133, 2), 100.0)
    sc = np.full(133, annotate.THR - 0.01)
    m = {"elbow_angle": 90, "wrist_flex": 160, "knee_flex": 170, "trunk_lean": 5}

    out = annotate.render_frame(img, kp, sc, ([], []), 30, 30.0, m, side)

    assert out is img
    assert drawn == []
    assert hud_lines == ["Frame 30  (1.0 s)", "LOW CONFIDENCE - pose not detected"]


def test_box_uses_only_valid_keypoints(monkeypatch):
    boxes = []
    monkeypatch.setattr(annotate, "draw_locked", lambda img, kp, sc, box, title: boxes.append(box))
    kp = np.zeros((133, 2))
    sc = np.zeros(133)
    kp[0], kp[1] = [100, 120], [300, 400]
    sc[0] = sc[1] = annotate.THR

    annotate.render_frame(np.zeros((480, 640, 3), np.uint8), kp, sc, None, 0, 30.0, None, None)

    assert boxes == [[100, 120, 300, 400]]
