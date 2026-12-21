"""Lock onto one person and follow them through the clip.

RTMW returns every detected person on each frame, in no fixed order. Picking
"the best one" per frame lets the analysis jump between people. PersonLock
chooses one target on the first frame where a person is seen, then on each
later frame keeps the detection that overlaps the previous box most (with the
centre distance as a fallback). If nobody matches, the frame is marked lost and
no measurements are taken for it.

Limit: when two people overlap closely, the match can switch. Lost frames are
reported so this is visible in the output.
"""
import numpy as np

KPT_CONF = 0.3          # keypoint confidence used to build a person's box
MATCH_COST = 1.0        # (1 - IoU) + centre distance / box height must be below this
BODY = slice(0, 17)     # COCO body keypoints, used to rank people


def person_box(kp, sc):
    """Box [x0, y0, x1, y1] around the confident keypoints of one person."""
    ok = sc >= KPT_CONF
    pts = kp[ok] if ok.sum() >= 4 else kp
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return np.array([x0, y0, x1, y1], dtype=float)


def _centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (area + 1e-9)


class PersonLock:
    """person: 'auto' (largest and most central on first sight) or an int rank (1 = top)."""

    def __init__(self, frame_w, frame_h, person="auto"):
        self.w, self.h = frame_w, frame_h
        self.person = person
        self.box = None          # last known box of the locked person
        self.lost = 0           # consecutive frames without a match
        self.lock_frame = None  # frame index where the lock was taken

    def _rank_first(self, kps, scs, boxes):
        cx, cy = self.w / 2, self.h / 2
        diag = np.hypot(self.w, self.h)
        scores = []
        for k, s, b in zip(kps, scs, boxes):
            area = (b[2] - b[0]) * (b[3] - b[1]) / (self.w * self.h)
            off = np.hypot(*(_centre(b) - [cx, cy])) / diag
            conf = float(np.mean(s[BODY]))
            scores.append(area * (1 - off) * conf)
        return list(np.argsort(-np.array(scores)))

    def update(self, idx, kps, scs):
        """Feed one frame's detections. Returns the index of the locked person, or None."""
        if len(kps) == 0:
            if self.box is not None:
                self.lost += 1
            return None
        boxes = [person_box(k, s) for k, s in zip(kps, scs)]

        if self.box is None:
            order = self._rank_first(kps, scs, boxes)
            rank = self.person - 1 if isinstance(self.person, int) else 0
            if rank >= len(order):
                return None  # the requested person is not visible yet; keep waiting
            pick = int(order[rank])
            self.box = boxes[pick]
            self.lock_frame = idx
            self.lost = 0
            return pick

        h_last = max(self.box[3] - self.box[1], 1.0)
        c_last = _centre(self.box)
        costs = [
            (1 - _iou(b, self.box)) + np.linalg.norm(_centre(b) - c_last) / h_last
            for b in boxes
        ]
        best = int(np.argmin(costs))
        if costs[best] < MATCH_COST:
            self.box = boxes[best]
            self.lost = 0
            return best
        self.lost += 1
        return None
