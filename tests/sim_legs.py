"""Synthetic side-view people with controllable legs and hands, and helpers to run a clip."""
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "tools", ROOT / "tests"):
    sys.path.insert(0, str(p))

import numpy as np

from pipeline import analyse as analyse_mod
from test_basketball import FakeModel, video


def leg(hip, thigh, knee, facing):
    """Knee and ankle from the thigh angle (from vertical, forward positive) and the knee bend."""
    a, b = np.radians(thigh), np.radians(thigh - knee)
    k = hip + 94 * np.array([facing * np.sin(a), np.cos(a)])
    return k, k + 94 * np.array([facing * np.sin(b), np.cos(b)])


def pose(x, legs, facing=1, noise=0.3, rng=None, hip_y=420.0, hands=(None, None), lean=0.0, lift=0.0):
    """An upright side-view person at x whose legs are [(thigh, knee bend)] for left, right.

    hands: (left, right) wrist positions relative to the chest, (forward, up) in pixels.
    lift raises the whole body; lean tips the trunk forwards, in degrees.
    """
    kp, sc = np.zeros((133, 2)), np.full(133, 0.9)
    hip = np.array([x, hip_y - lift])
    chest = hip + 100 * np.array([facing * np.sin(np.radians(lean)), -np.cos(np.radians(lean))])
    kp[:] = hip
    kp[0] = chest + [18 * facing, -35]
    kp[3] = kp[4] = chest + [0, -40]
    for side, (sho, elb, wri, hp, kne, ank, big, small, heel, hand) in enumerate(
            ((5, 7, 9, 11, 13, 15, 17, 18, 19, 100), (6, 8, 10, 12, 14, 16, 20, 21, 22, 121))):
        dx = (-1 if side else 1) * 9
        kp[sho] = chest + [dx, 0]
        if hands[side] is None:
            kp[elb], kp[wri] = chest + [dx, 55], chest + [dx, 105]
        else:
            forward, up = hands[side]
            kp[wri] = kp[sho] + [facing * forward, -up]
            v = kp[wri] - kp[sho]
            d = min(np.linalg.norm(v), 109.9)
            off = np.sqrt(55 ** 2 - (d / 2) ** 2)
            normal = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-9)
            kp[elb] = kp[sho] + v / 2 + normal * off * -facing
        kp[hand] = kp[wri] + [0, 13]
        kp[hp] = hip + [dx * 0.7, 0]
        kp[kne], kp[ank] = leg(kp[hp], *legs[side], facing)
        kp[big] = kp[small] = kp[ank] + [25 * facing, 12]
        kp[heel] = kp[ank] + [-8 * facing, 10]
    return kp + (rng or np.random.default_rng(0)).normal(0, noise, kp.shape), sc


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


def full(tmp_path, frames, **kw):
    """Run one clip through the real entry point with fake models."""
    src = video(tmp_path / "in.mp4", len(frames))
    res = analyse_mod.analyse(src, tmp_path / "out", model=FakeModel(frames), log=lambda m: None, **kw)
    with open(tmp_path / "out" / "metrics.csv") as f:
        return res, tmp_path / "out", list(csv.DictReader(f))
