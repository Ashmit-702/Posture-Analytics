"""Optional ball detector: a COCO-trained YOLOX ONNX file (class "sports ball").

It runs only on crops around the places the analysis asks about. Without the model file nothing
changes and releases and bounces stay estimates. See docs/basketball.md, Optional ball model.
"""
import os
from pathlib import Path

import cv2
import numpy as np

from analysis import ball as evidence
from pipeline.video import read_frames

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "ball.onnx"
BALL_CLASS = 32          # "sports ball" in the COCO class list
MIN_SCORE = 0.2
FLIGHT_SCORE = 0.05      # a blurred ball in flight scores low; the parabola fit throws out the false ones


def model_path():
    path = Path(os.environ.get("POSTURE_BALL_MODEL") or DEFAULT_MODEL)
    return path if path.is_file() else None


class BallDetector:
    def __init__(self, path, device="cpu"):
        import onnxruntime

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = onnxruntime.InferenceSession(str(path), providers=providers)
        self.input = self.session.get_inputs()[0].name
        size = self.session.get_inputs()[0].shape[2]
        self.size = size if isinstance(size, int) else 640
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.size // stride
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, img):
        """[(score, x, y)] ball centres in the image."""
        return [b[:3] for b in self.sized(img)]

    def tiled(self, img, min_score):
        """[(score, x, y)] in the whole frame and four overlapping parts of it, for a ball in flight."""
        h, w = img.shape[:2]
        tw, th = int(w * 0.6), int(h * 0.6)
        out = [b[:3] for b in self.sized(img, min_score)]
        for x0 in (0, w - tw):
            for y0 in (0, h - th):
                out += [(s, x + x0, y + y0) for s, x, y, _ in self.sized(img[y0:y0 + th, x0:x0 + tw], min_score)]
        return out

    def sized(self, img, min_score=MIN_SCORE):
        """[(score, x, y, diameter)] of the balls in the image."""
        r = min(self.size / img.shape[0], self.size / img.shape[1])
        small = cv2.resize(img, (max(1, int(img.shape[1] * r)), max(1, int(img.shape[0] * r))))
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:small.shape[0], :small.shape[1]] = small
        out = self.session.run(None, {self.input: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        if out.shape != (len(self.grid), 85):
            raise RuntimeError("the ball model is not an 80-class YOLOX export")
        score = out[:, 4] * out[:, 5 + BALL_CLASS]
        keep = np.flatnonzero(score >= min_score)
        if not len(keep):
            return []
        xy = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / r
        wh = np.exp(out[keep, 2:4]) * self.stride[keep] / r
        boxes = np.hstack([xy - wh / 2, wh])
        picked = cv2.dnn.NMSBoxes(boxes.tolist(), score[keep].tolist(), min_score, 0.45)
        return [(float(score[keep][i]), float(xy[i, 0]), float(xy[i, 1]), float(wh[i].max())) for i in np.ravel(picked)]


HAND_POINTS = [9, 10, *range(91, 133)]     # wrists and all finger joints


def find_releases(src, clip, found, detector, log=print):
    """Look for the ball around each basketball shot and note the frame it leaves the hand.

    found: [(Body, raw shot)] of the shooter. Sets shot["ball_release"] (index within the body).
    """
    fps, camera = clip["fps"], clip["camera"]
    jobs, wanted = [], {}
    for body, shot in found:
        estimate = body.start + shot["found"][shot["lead"]]["release"]
        torso = float(np.nanmedian(body.scale))
        hands, centres = {}, {}
        for f in range(max(0, estimate - int(0.6 * fps)), min(clip["n"], estimate + int(1.4 * fps) + 1)):
            i = f - body.start
            if not 0 <= i < body.n or not np.isfinite(body.raw[i, [5, 6], 0]).all():
                continue
            points = [body.raw[i, j] - camera[f] for j in HAND_POINTS
                      if body.conf[i, j] >= 0.3 and np.isfinite(body.raw[i, j]).all()]
            if points:
                hands[f] = points
            centres[f] = body.raw[i, [5, 6]].mean(axis=0) - [0, 1.2 * torso]
        n = len(jobs)
        jobs.append((body, shot, estimate, torso, hands))
        for f, centre in centres.items():
            wanted.setdefault(f, []).append((n, centre, max(320.0, 4.0 * torso)))
            if f > estimate:        # a ball just released is above the first crop
                wanted[f].append((n, centre - [0, 2.0 * torso], max(640.0, 8.0 * torso)))
    balls, flying = {}, {}
    around = {}                     # frames in which each shot's ball may be in the air
    for n, (_, _, estimate, _, _) in enumerate(jobs):
        first, end = estimate - evidence.FLIGHT["before_s"] * fps, estimate + evidence.FLIGHT["after_s"] * fps
        for f in range(max(0, int(first)), min(clip["n"], int(end) + 1)):
            around.setdefault(f, []).append(n)
    if wanted:
        last = max([*wanted, *around])
        for f, frame in enumerate(read_frames(src)):
            if f > last:
                break
            if f in around:
                seen = detector.tiled(frame, FLIGHT_SCORE)
                there = []
                for s, x, y in sorted(seen, reverse=True):
                    x, y = x - camera[f][0], y - camera[f][1]
                    reach = 0.3 * min(jobs[n][3] for n in around[f])    # one ball seen in several parts
                    if all(np.hypot(x - a, y - b) > reach for _, a, b in there):
                        there.append((s, x, y))
                for n in around[f]:
                    flying.setdefault(n, {})[f] = there
            for n, (cx, cy), side in wanted.get(f, []):
                x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                crop = frame[y0:int(cy + side / 2), x0:int(cx + side / 2)]
                seen = detector(crop) if min(crop.shape[:2], default=0) >= 16 else []
                there = balls.setdefault(n, {}).setdefault(f, [])
                for s, x, y in seen:
                    x, y = x + x0 - camera[f][0], y + y0 - camera[f][1]
                    reach = 0.3 * jobs[n][3]                # the same ball seen in both crops
                    if all(np.hypot(x - a, y - b) > reach for _, a, b in there):
                        there.append((s, x, y))
    for n, (body, shot, estimate, torso, hands) in enumerate(jobs):
        found_flight = evidence.flight(flying.get(n, {}), estimate, hands, torso, fps)
        shot["ball_launch"] = (None, None) if found_flight is None else (found_flight["angle"], found_flight["rise"])
        frame = evidence.release(balls.get(n, {}), hands, torso, estimate, fps)
        if frame is None and found_flight and found_flight["touching"]:
            frame = found_flight["release"]     # the ball was followed away from the hand
        if frame is not None:
            shot["ball_release"] = frame - body.start
            log(f"ball left the hand at frame {frame} (arm estimate {estimate})")
        else:
            held_to = evidence.held_until(balls.get(n, {}), hands, torso, estimate, fps)
            if held_to is not None:
                shot["ball_held"] = held_to - body.start
                log(f"ball still in the hand at frame {held_to} (arm estimate {estimate})")
