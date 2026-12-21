"""Run MediaPipe Pose (Tasks API) on a clip and report how many frames pass the
same kind of validity check the RTMW pipeline uses (confident + inside frame).

Usage: python app/compare_mediapipe.py samples/bb_44446.mp4 outputs_compare/mediapipe_bb_44446
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "app" / "models" / "pose_landmarker_full.task"

# MediaPipe 33-landmark indices
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
THR = 0.5


def angle(a, b, c):
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def main(src, out_dir):
    out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(ROOT / src))
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = detected = valid = 0
    rows = []
    # Per-frame records: detected?, all shooting-side joints confident & in frame?
    with vision.PoseLandmarker.create_from_options(options) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = lm.detect_for_video(img, int(n * 1000 / fps))
            n += 1
            if not res.pose_landmarks:
                continue
            detected += 1
            p = res.pose_landmarks[0]
            xy = np.array([[pt.x * w, pt.y * h] for pt in p])
            vis = np.array([pt.visibility for pt in p])
            joints = [L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI,
                      L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK]
            inside = (xy[joints, 0] >= 0) & (xy[joints, 0] < w) & (xy[joints, 1] >= 0) & (xy[joints, 1] < h)
            ok_frame = bool(np.all(vis[joints] >= THR) and np.all(inside))
            valid += ok_frame
            rows.append({
                "frame": n - 1, "valid": int(ok_frame),
                "knee_L": angle(xy[L_HIP], xy[L_KNE], xy[L_ANK]),
                "knee_R": angle(xy[R_HIP], xy[R_KNE], xy[R_ANK]),
                "elbow_L": angle(xy[L_SHO], xy[L_ELB], xy[L_WRI]),
                "elbow_R": angle(xy[R_SHO], xy[R_ELB], xy[R_WRI]),
                "min_vis_side": float(min(vis[joints])),
            })
    cap.release()
    with open(out_dir / "mediapipe_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else ["frame"])
        wr.writeheader()
        wr.writerows(rows)
    vrows = [r for r in rows if r["valid"]]
    print(f"frames: {n}")
    print(f"person detected: {detected}/{n}")
    print(f"pass confidence + in-frame check: {valid}/{n}")
    if vrows:
        for k in ("knee_L", "knee_R", "elbow_L", "elbow_R"):
            vals = np.array([r[k] for r in vrows])
            jitter = np.abs(np.diff(vals)).mean() if len(vals) > 1 else 0.0
            print(f"{k}: mean {vals.mean():.1f}, min {vals.min():.1f}, max {vals.max():.1f}, "
                  f"mean frame-to-frame change {jitter:.2f} deg")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
