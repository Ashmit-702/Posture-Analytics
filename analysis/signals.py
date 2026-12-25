"""Turn one person's per-frame keypoints into clean time series.

Missing or low-confidence joints are NaN, never zero. Only very short gaps are bridged,
and only to keep the timing signals continuous; `measured` says which samples are real.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from analysis.metrics import (L_ELB, L_HIP, L_KNE, L_SHO, L_WRI, R_ELB, R_HIP, R_KNE, R_SHO, R_WRI)

JOINT_CONF = 0.3        # below this a keypoint is treated as missing
MAX_BRIDGE_S = 0.12     # gaps up to this long are bridged for timing signals
EDGE = 0.005            # share of the frame treated as its border
SMOOTH_S = 0.17         # Savitzky-Golay window; keeps fast arm motion, removes jitter


USED_JOINTS = (*range(23), 100, 121)     # body, feet, middle knuckles; the rest is not analysed


def runs(mask):
    """[(start, end)] of the True runs in a boolean array, end inclusive."""
    idx = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(idx[::2], idx[1::2])]


def bridge(x, max_gap):
    """Linear fill of interior NaN gaps no longer than max_gap samples."""
    x = np.array(x, float)
    for a, b in runs(~np.isfinite(x)):
        if a > 0 and b < len(x) - 1 and b - a + 1 <= max_gap:
            x[a:b + 1] = np.interp(np.arange(a, b + 1), [a - 1, b + 1], [x[a - 1], x[b + 1]])
    return x


def smooth(x, fps):
    """Median filter against single-frame spikes, then Savitzky-Golay. NaN stays NaN."""
    x = np.array(x, float)
    win = max(5, int(round(SMOOTH_S * fps)) | 1)
    out = np.full_like(x, np.nan)
    for a, b in runs(np.isfinite(x)):
        seg = x[a:b + 1]
        if len(seg) >= 3:
            seg = median_filter(seg, 3, mode="nearest")
        w = min(win, len(seg) if len(seg) % 2 else len(seg) - 1)
        out[a:b + 1] = savgol_filter(seg, w, 2, mode="interp") if w >= 5 else seg
    return out


def velocity(x, fps):
    """Per-second derivative; NaN where a neighbour is missing."""
    return np.gradient(x) * fps if len(x) > 1 else np.zeros_like(x)


def interior_angle(a, b, c):
    """Angle at b in degrees for arrays of points (T,2); 180 = straight."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(v1 * v2, axis=-1) / np.where(n > 1e-6, n, np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def split_at_jumps(poses, fps):
    """Cut a track where the whole body teleports: an edited clip with the same background.

    Returns [(start, end)]. A jump is one step in which most joints move far, and much
    further than in the steps around it; fast running or a panning camera is not a jump.
    """
    frames = sorted(poses)
    if len(frames) < 3:
        return [(frames[0], frames[-1])] if frames else []
    steps = []
    for a, b in zip(frames, frames[1:]):
        (ka, sa), (kb, sb) = poses[a], poses[b]
        ok = (sa[5:17] >= 0.5) & (sb[5:17] >= 0.5)
        torso = np.linalg.norm((ka[5] + ka[6] - ka[11] - ka[12]) / 2) + 1e-6
        d = np.linalg.norm(kb[5:17][ok] - ka[5:17][ok], axis=1) / torso / (b - a)
        steps.append(np.median(d) if ok.sum() >= 8 else 0.0)
    out, start = [], frames[0]
    for i, d in enumerate(steps):
        near = steps[max(0, i - 3):i] + steps[i + 1:i + 4]
        if d > 0.20 and d > 5 * np.median(near) + 0.02:
            out.append((start, frames[i]))
            start = frames[i + 1]
    out.append((start, frames[-1]))
    return out


class Body:
    """Smoothed keypoints of one person over consecutive frames start..start+T-1."""

    def __init__(self, poses, fps, start, end, width, height, camera=None):
        n = end - start + 1
        self.fps, self.start, self.n = fps, start, n
        self.raw = np.full((n, 133, 2), np.nan)
        self.conf = np.zeros((n, 133))
        for f, (kp, sc) in poses.items():
            if start <= f <= end:
                self.raw[f - start], self.conf[f - start] = kp, sc
        self.present = np.isfinite(self.raw[:, 0, 0])
        x, y = self.raw[..., 0], self.raw[..., 1]
        # joints cut off by the frame are placed on its edge, so the edge does not count as inside
        mx, my = EDGE * width, EDGE * height
        with np.errstate(invalid="ignore"):
            self.inside = (x >= mx) & (x < width - mx) & (y >= my) & (y < height - my)
        self.measured = self.inside & (self.conf >= JOINT_CONF)
        gap = max(1, int(round(MAX_BRIDGE_S * fps)))
        self.kp = np.full_like(self.raw, np.nan)
        for j in USED_JOINTS:
            if self.measured[:, j].sum() >= 3:
                for d in (0, 1):
                    self.kp[:, j, d] = smooth(bridge(np.where(self.measured[:, j], self.raw[:, j, d], np.nan), gap), fps)
        # camera shift since the first frame, to tell a jump from a tilting camera
        self.camera = np.zeros((n, 2)) if camera is None else np.asarray(camera[start:end + 1], float)
        self.scale = self._scale()

    def _scale(self):
        """Body size in pixels per frame: torso length, or an estimate from the shoulders."""
        k = self.kp
        hips = (self.conf[:, [L_HIP, R_HIP]] >= 0.5).all(axis=1)
        torso = np.linalg.norm((k[:, L_SHO] + k[:, R_SHO] - k[:, L_HIP] - k[:, R_HIP]) / 2, axis=1)
        torso = np.where(hips, torso, np.nan)
        self.torso_seen = bool(np.isfinite(torso).mean() > 0.3)
        if not self.torso_seen:
            torso = 2.0 * np.linalg.norm(k[:, L_SHO] - k[:, R_SHO], axis=1)
        if not np.isfinite(torso).any():
            return np.full(self.n, np.nan)
        # slow-moving 80th percentile: bending forward shortens the torso in the image
        half = int(round(self.fps))
        out = np.array([np.nanpercentile(torso[max(0, i - half):i + half + 1], 80)
                        if np.isfinite(torso[max(0, i - half):i + half + 1]).any() else np.nan
                        for i in range(self.n)])
        good = np.isfinite(out)
        return np.interp(np.arange(self.n), np.flatnonzero(good), out[good])

    def arm(self, side):
        """Timing signals of one arm, lengths in torso units, up positive."""
        sho, elb, wri = (L_SHO, L_ELB, L_WRI) if side == "L" else (R_SHO, R_ELB, R_WRI)
        k = self.kp
        return {
            "wrist_h": (k[:, sho, 1] - k[:, wri, 1]) / self.scale,
            "elbow_h": (k[:, sho, 1] - k[:, elb, 1]) / self.scale,
            "elbow": interior_angle(k[:, sho], k[:, elb], k[:, wri]),
            "head_h": (k[:, 0, 1] - k[:, wri, 1]) / self.scale,
        }

    def hands_apart(self):
        return np.linalg.norm(self.kp[:, L_WRI] - self.kp[:, R_WRI], axis=1) / self.scale

    def knee(self, side):
        hip, kne, ank = (L_HIP, L_KNE, L_KNE + 2) if side == "L" else (R_HIP, R_KNE, R_KNE + 2)
        return interior_angle(self.kp[:, hip], self.kp[:, kne], self.kp[:, ank])
