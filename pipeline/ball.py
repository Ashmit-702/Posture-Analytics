"""Optional ball detector for football: a COCO-trained YOLOX ONNX file (class "sports ball").

It runs only on crops around the kicking foot near an estimated strike. Without the model
file nothing changes and ball contact stays unverified. See docs/football.md.
"""
import os
from pathlib import Path

import cv2
import numpy as np

from analysis import ball as evidence
from analysis.football import ball_kick
from analysis.gait import LEGS, Legs
from analysis.signals import Body, split_at_jumps
from pipeline.video import read_frames

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "ball.onnx"
BALL_CLASS = 32          # "sports ball" in the COCO class list
MIN_SCORE = 0.2
MAX_KICKS = 8            # most confident candidates checked per clip
MAX_PLAYERS = 10         # most prominent players whose surroundings are searched for a take-off
MAX_CROPS = 2500         # ball detector runs per clip for that search
MIN_FOOT_SPEED = 4.0     # torso lengths per second: only moving legs can have kicked
MIN_TORSO_PX = 25.0
BALL_SIZE = (0.2, 1.1)   # ball diameter in torso lengths of the player who could have kicked it
CROP_TORSOS = 8.0        # crop side in torso lengths
MIN_CROP = 256
FEET = {"left": (15, 17, 18), "right": (16, 20, 21)}     # ankle and toes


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

    def sized(self, img):
        """[(score, x, y, diameter)] of the balls in the image."""
        r = min(self.size / img.shape[0], self.size / img.shape[1])
        small = cv2.resize(img, (max(1, int(img.shape[1] * r)), max(1, int(img.shape[0] * r))))
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:small.shape[0], :small.shape[1]] = small
        out = self.session.run(None, {self.input: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        if out.shape != (len(self.grid), 85):
            raise RuntimeError("the ball model is not an 80-class YOLOX export")
        score = out[:, 4] * out[:, 5 + BALL_CLASS]
        keep = np.flatnonzero(score >= MIN_SCORE)
        if not len(keep):
            return []
        xy = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / r
        wh = np.exp(out[keep, 2:4]) * self.stride[keep] / r
        boxes = np.hstack([xy - wh / 2, wh])
        picked = cv2.dnn.NMSBoxes(boxes.tolist(), score[keep].tolist(), MIN_SCORE, 0.45)
        return [(float(score[keep][i]), float(xy[i, 0]), float(xy[i, 1]), float(wh[i].max())) for i in np.ravel(picked)]


def check_kicks(src, clip, players, detector, log=print):
    """Look for the ball around the strike of each candidate kick and attach the evidence."""
    fps, camera = clip["fps"], clip["camera"]
    jobs = sorted(((p, k) for p in players for k in p.kicks), key=lambda j: -j[1]["confidence"])
    prepared, wanted = [], {}
    for n, (player, kick) in enumerate(jobs[:MAX_KICKS]):
        strike = kick["strike_frame"]
        first, last = evidence.window(strike, fps)
        poses = player.track.poses
        torsos = [np.linalg.norm((kp[5] + kp[6] - kp[11] - kp[12]) / 2) for f, (kp, sc) in poses.items()
                  if abs(f - strike) <= fps and sc[[5, 6, 11, 12]].min() >= 0.3]
        feet = {f: [poses[f][0][j] - camera[f] for j in FEET[kick["kicking_leg"]] if poses[f][1][j] >= 0.3]
                for f in range(max(0, strike - 2), min(clip["n"], strike + 6)) if f in poses}
        path = [p for found in feet.values() for p in found]
        if not torsos or not path:
            evidence.apply(kick, {"status": "unclear", "text": evidence.TEXT["unclear"], "ball_moves_frame": None})
            continue
        torso = float(np.percentile(torsos, 80))
        centre = np.median(path, axis=0)
        prepared.append((n, kick, strike, torso, feet))
        for f in range(max(0, first), min(clip["n"], last + 1)):
            wanted.setdefault(f, []).append((n, centre + camera[f], max(MIN_CROP, CROP_TORSOS * torso)))
    balls = {}
    if wanted:
        last_wanted = max(wanted)
        for i, frame in enumerate(read_frames(src)):
            if i > last_wanted:
                break
            for n, (cx, cy), side in wanted.get(i, []):
                x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                crop = frame[y0:int(cy + side / 2), x0:int(cx + side / 2)]
                found = detector(crop) if min(crop.shape[:2], default=0) >= 16 else []
                balls.setdefault(n, {})[i] = [(s, x + x0 - camera[i][0], y + y0 - camera[i][1]) for s, x, y in found]
    for n, kick, strike, torso, feet in prepared:
        evidence.apply(kick, evidence.judge(balls.get(n, {}), feet, strike, torso, fps))
        log(f"ball around frame {strike}: {kick['ball']['status']}")
    for _, kick in jobs[MAX_KICKS:]:
        evidence.apply(kick, {"status": "unclear", "text": "Not checked: too many candidate kicks.",
                              "ball_moves_frame": None})


def _moving(clip, player):
    """[(speed, frame, torso)] of the frames in which this player's feet move fast."""
    out = []
    for a, b in split_at_jumps(player.track.poses, clip["fps"]):
        if b - a < 0.4 * clip["fps"]:
            continue
        body = Body(player.track.poses, clip["fps"], a, b, clip["w"], clip["h"], clip["camera"])
        if not np.isfinite(body.scale).any() or np.nanmedian(body.scale) < MIN_TORSO_PX:
            continue
        legs = Legs(body)
        speed = np.fmax(legs.speed["L"], legs.speed["R"])
        out += [(float(speed[i]), body.start + i, float(np.nanmedian(body.scale)))
                for i in np.flatnonzero(speed >= MIN_FOOT_SPEED)]
    return out


def find_takeoffs(src, clip, players, detector, log=print):
    """Kicks seen from the ball: add one where a ball flew off a player's legs.

    A pose kick at the same moment is marked as supported instead of being listed twice.
    """
    fps, camera = clip["fps"], clip["camera"]
    moments = sorted(((speed, f, torso, n) for n, p in enumerate(players[:MAX_PLAYERS])
                      for speed, f, torso in _moving(clip, p)), reverse=True)
    wanted, torsos, total = {}, {}, 0
    reach = int(round(0.35 * fps))
    for _, frame, torso, n in moments:
        torsos.setdefault(n, []).append(torso)
        for f in range(max(0, frame - reach), min(clip["n"], frame + reach + 1)):
            if total < MAX_CROPS and f in players[n].track.boxes and n not in wanted.get(f, ()):
                wanted.setdefault(f, set()).add(n)
                total += 1
    balls = {}
    if wanted:
        last_wanted = max(wanted)
        for i, frame in enumerate(read_frames(src)):
            if i > last_wanted:
                break
            for n in wanted.get(i, ()):
                x0, y0, x1, y1 = players[n].track.boxes[i]
                torso = float(np.median(torsos[n]))
                side = max(MIN_CROP, CROP_TORSOS * torso)
                left, top = int(max(0, (x0 + x1) / 2 - side / 2)), int(max(0, y1 - 0.6 * side))
                crop = frame[top:int(top + side), left:int(left + side)]
                found = detector.sized(crop) if min(crop.shape[:2], default=0) >= 16 else []
                # a ball far behind or in front of the player has the wrong size for that player
                balls.setdefault(n, {})[i] = [(s, x + left - camera[i][0], y + top - camera[i][1])
                                              for s, x, y, d in found if BALL_SIZE[0] <= d / torso <= BALL_SIZE[1]]
    log(f"searched for the ball around {len(balls)} player(s), {total} crops")
    for n, seen in balls.items():
        player = players[n]
        lower = {f: (b[0] - camera[f][0], b[1] + 0.6 * (b[3] - b[1]) - camera[f][1], b[2] - camera[f][0], b[3] - camera[f][1])
                 for f, b in player.track.boxes.items() if f < len(camera)}
        for frame, _ in evidence.takeoffs(seen, lower, float(np.median(torsos[n])), fps):
            proof = {"status": "left_foot", "text": evidence.TEXT["left_foot"], "ball_moves_frame": frame}
            near = [k for k in player.kicks if abs(k["strike_frame"] - frame) <= 0.4 * fps]
            if near:
                kick = max(near, key=lambda k: k["confidence"])
                kick["ball"] = proof
                if kick["confidence"] >= 0.5 and kick["view"] in ("side", "oblique"):
                    kick["status"] = "detected"
            else:
                player.kicks.append(ball_kick(player, clip, frame, proof))
                player.kicks.sort(key=lambda k: k["strike_frame"])
            log(f"ball left a player's legs at frame {frame}")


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
    balls = {}
    if wanted:
        last = max(wanted)
        for f, frame in enumerate(read_frames(src)):
            if f > last:
                break
            for n, (cx, cy), side in wanted.get(f, []):
                x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                crop = frame[y0:int(cy + side / 2), x0:int(cx + side / 2)]
                seen = detector(crop) if min(crop.shape[:2], default=0) >= 16 else []
                balls.setdefault(n, {})[f] = [(s, x + x0 - camera[f][0], y + y0 - camera[f][1]) for s, x, y in seen]
    for n, (body, shot, estimate, torso, hands) in enumerate(jobs):
        frame = evidence.release(balls.get(n, {}), hands, torso, estimate, fps)
        if frame is not None:
            shot["ball_release"] = frame - body.start
            log(f"ball left the hand at frame {frame} (arm estimate {estimate})")
