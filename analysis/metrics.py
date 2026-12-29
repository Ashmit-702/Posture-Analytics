"""Joint-angle and posture metrics from COCO-WholeBody keypoints."""
import numpy as np

# COCO-17 body indices (first 17 of the 133 whole-body set)
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
# Hand roots in whole-body layout: left hand 91-111, right hand 112-132
L_HAND_BASE, L_HAND_MID = 91, 100
R_HAND_BASE, R_HAND_MID = 112, 121


def angle(a, b, c):
    """Angle at b (degrees) between segments b->a and b->c; works in 2D or 3D."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def trunk_lean(k):
    """Angle (deg) of hip-mid -> shoulder-mid vector from vertical (image y up = -y)."""
    sho = (k[L_SHO] + k[R_SHO]) / 2
    hip = (k[L_HIP] + k[R_HIP]) / 2
    v = sho - hip
    return float(np.degrees(np.arctan2(abs(v[0]), abs(v[1]) + 1e-9)))


def wrist_flexion(k, side="L"):
    """Elbow->wrist vs wrist->hand-mid angle; 180 = straight wrist."""
    elb, wri, hand = (
        (L_ELB, L_WRI, L_HAND_MID) if side == "L" else (R_ELB, R_WRI, R_HAND_MID)
    )
    return angle(k[elb], k[wri], k[hand])


def shooting_arm(seq):
    """Side ('L'/'R') whose wrist rises highest (smallest image y) over the clip."""
    seq = np.asarray(seq)
    return "L" if seq[:, L_WRI, 1].min() < seq[:, R_WRI, 1].min() else "R"


def shot_joints(side):
    return (
        (L_SHO, L_ELB, L_WRI, L_HIP, L_KNE, L_ANK, L_HAND_MID)
        if side == "L"
        else (R_SHO, R_ELB, R_WRI, R_HIP, R_KNE, R_ANK, R_HAND_MID)
    )


VALID_CONF = 0.5

# joints behind each frame_metrics value written to metrics.csv
CSV_JOINTS = {
    "knee_L": (L_HIP, L_KNE, L_ANK),
    "knee_R": (R_HIP, R_KNE, R_ANK),
    "hip_L": (L_SHO, L_HIP, L_KNE),
    "hip_R": (R_SHO, R_HIP, R_KNE),
    "trunk_lean": (L_SHO, R_SHO, L_HIP, R_HIP),
    "elbow_L": (L_SHO, L_ELB, L_WRI),
    "elbow_R": (R_SHO, R_ELB, R_WRI),
    "wrist_L": (L_ELB, L_WRI, L_HAND_MID),
    "wrist_R": (R_ELB, R_WRI, R_HAND_MID),
}


def joints_ok(k, s, joints, w, h, thr=VALID_CONF):
    """True if every listed joint is confident and inside the frame."""
    j = list(joints)
    pts = k[j]
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    return bool(np.all(s[j] >= thr) and np.all(inside))


def is_valid(k, s, side, w, h, thr=VALID_CONF):
    """True if every joint used by shot_metrics is confident and inside the frame."""
    return joints_ok(k, s, list(shot_joints(side)) + [L_SHO, R_SHO], w, h, thr)


def shot_metrics(k, side):
    """Basketball shooting-form metrics for one frame (2D, image coords, y down)."""
    sho, elb, wri, hip, kne, ank = (
        (L_SHO, L_ELB, L_WRI, L_HIP, L_KNE, L_ANK)
        if side == "L"
        else (R_SHO, R_ELB, R_WRI, R_HIP, R_KNE, R_ANK)
    )
    span = np.linalg.norm(k[L_SHO] - k[R_SHO]) + 1e-9
    fore = k[wri] - k[elb]
    return {
        "elbow_angle": angle(k[sho], k[elb], k[wri]),
        # forearm elevation above horizontal; proxy for release angle (not ball trajectory)
        "forearm_elev": float(np.degrees(np.arctan2(-fore[1], abs(fore[0]) + 1e-9))),
        "knee_flex": angle(k[hip], k[kne], k[ank]),
        "elbow_flare": float(abs(k[elb][0] - k[sho][0]) / span),
        "wrist_flex": wrist_flexion(k, side),
        "wrist_y": float(k[wri][1]),
    }


def frame_metrics(k):
    return {
        "knee_L": angle(k[L_HIP], k[L_KNE], k[L_ANK]),
        "knee_R": angle(k[R_HIP], k[R_KNE], k[R_ANK]),
        "hip_L": angle(k[L_SHO], k[L_HIP], k[L_KNE]),
        "hip_R": angle(k[R_SHO], k[R_HIP], k[R_KNE]),
        "trunk_lean": trunk_lean(k),
        "wrist_L": wrist_flexion(k, "L"),
        "wrist_R": wrist_flexion(k, "R"),
    }


def signed_angle(v1, v2):
    """Rotation from v1 to v2 in degrees, -180..180, clockwise on screen positive (y is down)."""
    v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
    cross = v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]
    return np.degrees(np.arctan2(cross, np.sum(v1 * v2, axis=-1)))
