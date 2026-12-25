"""A synthetic player for tests: keypoints of a person who shoots, or does something else."""
import numpy as np

T = 100.0           # torso length in pixels
UPPER, FORE, LEG = 0.60, 0.56, 0.942      # upper arm, forearm, thigh = shin; standing legs are straight


def _joint(a, c, l1, l2, lower):
    """Middle joint of a two-part limb from a to c. lower: +1 picks the point lower in the picture."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    d = np.clip(np.linalg.norm(c - a), 1e-6, l1 + l2 - 1e-6)
    x = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(max(l1 ** 2 - x ** 2, 0))
    u = (c - a) / np.linalg.norm(c - a)
    options = [a + u * x + s * h * np.array([-u[1], u[0]]) for s in (1, -1)]
    return max(options, key=lambda p: lower * p[1])


def ramp(t, t0, t1):
    x = np.clip((t - t0) / (t1 - t0), 0, 1)
    return x * x * (3 - 2 * x)


def player(n=100, shots=(30,), arm="R", view="side", facing=1, at=(320, 420), dip=0.35, jump=0.25, lean=0.0,
           reach=1.12, flare=0.0, both_arms=False, hold=22, noise=0.4, seed=0, motion=None):
    """[(kp[133,2], sc[133])] per frame at 30 fps.

    Each number in `shots` is the frame in which a shot starts; the release is RELEASE frames later.
    motion(frame) -> (right wrist, left wrist) replaces the shooting motion; in torso lengths from
    the shoulder centre, y up.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        s = next((s for s in reversed(shots) if i >= s), None)
        t = -1 if s is None else i - s
        bend = dip * (ramp(t, 0, 10) - ramp(t, 10, 19))
        up = jump * np.sin(np.pi * np.clip((t - 16) / 14, 0, 1)) if t >= 0 else 0.0
        down = ramp(t, RELEASE + hold, RELEASE + hold + 10)
        # wrist path in torso lengths from the shoulder: waist, set point, release
        lift, push = ramp(t, 8, 15) * (1 - down), ramp(t, 15, RELEASE) * (1 - down)
        fwd = facing * (0.35 if view == "side" else 0.0)
        main = np.array([fwd * (1 - 0.3 * push), -0.55 + 0.95 * lift + (reach - 0.40) * push])
        guide = main if both_arms else np.array([fwd, -0.55 + 0.95 * lift + 0.15 * push])
        if motion:
            wr, wl = (np.asarray(v, float) for v in motion(i))
        else:
            wr, wl = (main, guide) if arm == "R" else (guide, main)
        half = 0.09 if view == "side" else 0.30
        # facing the camera, the player's right side is on the left of the picture
        side = {"R": -1, "L": 1}
        hip = np.array([at[0], at[1] + (bend - up) * T])
        tilt = np.radians(lean) * (facing if view == "side" else 1)
        chest = hip + T * np.array([np.sin(tilt), -np.cos(tilt)])
        kp, sc = np.tile(hip, (133, 1)).astype(float), np.full(133, 0.9)
        kp[0] = chest + T * np.array([0.18 * facing if view == "side" else 0, -0.35])
        ground = at[1] + 1.88 * T - up * T
        idx = {"L": (5, 7, 9, 11, 13, 15, 17, 18, 19, 100), "R": (6, 8, 10, 12, 14, 16, 20, 21, 22, 121)}
        for name, w in (("R", wr), ("L", wl)):
            sho, elb, wri, hp, kne, ank, big, small, heel, hand = idx[name]
            x = side[name] * half * T
            kp[sho] = chest + [x, 0]
            inward = 0.0 if view == "side" else 0.12 * side[name] * T
            kp[wri] = [chest[0] + w[0] * T + inward, chest[1] - w[1] * T]
            kp[elb] = _joint(kp[sho], kp[wri], UPPER * T, FORE * T, 1)
            if view == "front":
                kp[elb][0] = kp[sho][0] + side[name] * (flare * (1 - 0.7 * push) if name == arm or both_arms else 0.2) * 2 * half * T
            kp[hand] = kp[wri] + (kp[wri] - kp[elb]) * 0.25
            kp[hp], kp[ank] = hip + [x * 0.7, 0], [at[0] + x * 0.8, ground]
            knee = _joint(kp[hp], kp[ank], LEG * T, LEG * T, 1)
            straight = (kp[hp] + kp[ank]) / 2
            off = np.linalg.norm(knee - straight) * (facing if view == "side" else 0.15 * side[name])
            kp[kne] = straight + [off, 0]
            toe = facing if view == "side" else 0
            kp[big] = kp[small] = kp[ank] + [0.25 * T * toe, 0.12 * T]
            kp[heel] = kp[ank] + [-0.08 * T * toe, 0.1 * T]
        out.append((kp + rng.normal(0, noise, kp.shape), sc))
    return out


RELEASE = 21


def box_of(kp):
    b = kp[:17]
    return np.array([b[:, 0].min() - 15, b[:, 1].min() - 20, b[:, 0].max() + 15, b[:, 1].max() + 20])


def clip_of(*people, fps=30.0, w=1280, h=720, cuts=(), camera=None):
    """The structure pipeline.basketball.track_clip returns, for people given as frame lists.
    A frame may be None (not detected)."""
    from pipeline.tracker import Track
    tracks, n = [], max(len(p) for p in people) if people else 60
    for i, frames in enumerate(people):
        seen = {f: v for f, v in enumerate(frames) if v is not None}
        first = min(seen)
        t = Track(i + 1, 0, first, box_of(seen[first][0]), np.array([60.0 + 60 * i, 128, 128]))
        t.boxes = {f: box_of(v[0]) for f, v in seen.items()}
        t.poses = seen
        tracks.append(t)
    return {"fps": fps, "w": w, "h": h, "n": n, "tracks": tracks, "cuts": list(cuts),
            "camera": np.zeros((n, 2)) if camera is None else camera, "crops": {}}
