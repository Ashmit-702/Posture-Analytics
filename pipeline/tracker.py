"""Follow every person through a clip.

PersonLock keeps one box and forgets everybody else, so it cannot tell who the shooter
is and it swaps people easily. Tracker keeps one track per person. Boxes are matched to
tracks with an optimal assignment (scipy) on three cues:
  - overlap and distance to the position predicted from the track's recent motion
  - clothing colour, which separates players who cross
A track survives short gaps. Nothing is invented during a gap: the track simply has no
entry for those frames. A scene cut ends every track.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_GAP_S = 1.0         # a person missing longer than this starts a new track
MATCH_COST = 1.2        # assignments costing more than this are refused
MATCH_COST_PLAIN = 0.75 # stricter limit when clothing colour is not used
COLOUR_SCALE = 60.0     # Lab distance that counts as one full unit of cost
CUT_CORR = 0.60         # histogram correlation below this ...
CUT_DIFF = 18.0         # ... with a mean grey change above this is a scene cut
SMALL = (160, 90)
FLOW_WIDTH = 320        # frame width used to measure camera movement
FLIGHT_SPEED = 0.03     # box heights per frame: a track moving this fast ...
FLIGHT_GAP = 6          # ... and lost at most this many frames ...
FLIGHT_SHAPE = 0.8      # ... may continue as a box at least this wide for its height (a body in flight) ...
FLIGHT_REACH = 0.45     # ... whose centre is this close to where it was heading, box heights


def _centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (area + 1e-9)


def torso_colour(frame, box):
    """Median Lab colour of the upper-middle part of a person's box."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    xa, xb = int(max(0, x0 + 0.3 * bw)), int(min(W, x1 - 0.3 * bw))
    ya, yb = int(max(0, y0 + 0.2 * bh)), int(min(H, y0 + 0.5 * bh))
    if xb - xa < 2 or yb - ya < 2:
        return None
    patch = frame[ya:yb:max(1, (yb - ya) // 16), xa:xb:max(1, (xb - xa) // 16)]
    lab = cv2.cvtColor(np.ascontiguousarray(patch), cv2.COLOR_BGR2LAB)
    return np.median(lab.reshape(-1, 3), axis=0).astype(float)


class SceneMonitor:
    """Scene cuts and camera movement, from small copies of the frames."""

    def __init__(self):
        self.prev = self.hist = None            # tiny copy, for cuts
        self.grey = self.last_grey = None       # larger copy, for camera movement

    def is_cut(self, frame):
        small = cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(hist, hist)
        cut = False
        if self.prev is not None:
            diff = float(np.mean(cv2.absdiff(grey, self.prev)))
            cut = float(cv2.compareHist(hist, self.hist, cv2.HISTCMP_CORREL)) < CUT_CORR and diff > CUT_DIFF
        self.prev, self.hist = grey, hist
        h = int(round(FLOW_WIDTH * frame.shape[0] / frame.shape[1]))
        self.last_grey = None if cut else self.grey
        self.grey = cv2.cvtColor(cv2.resize(frame, (FLOW_WIDTH, h)), cv2.COLOR_BGR2GRAY)
        return cut

    def shift(self, boxes, width):
        """(dx, dy) of the background since the last frame, in full-size pixels.

        Points on people are left out: a jumping player must not look like a tilting camera.
        (0, 0) when too little background is visible to tell.
        """
        if self.last_grey is None:
            return 0.0, 0.0
        k = width / FLOW_WIDTH
        mask = np.full(self.last_grey.shape, 255, np.uint8)
        for x0, y0, x1, y1 in np.asarray(boxes).reshape(-1, 4) / k:
            px, py = 0.1 * (x1 - x0) + 3, 0.1 * (y1 - y0) + 3
            mask[int(max(0, y0 - py)):int(max(0, y1 + py)), int(max(0, x0 - px)):int(max(0, x1 + px))] = 0
        points = cv2.goodFeaturesToTrack(self.last_grey, 120, 0.01, 7, mask=mask)
        if points is None or len(points) < 8:
            return 0.0, 0.0
        moved, found, _ = cv2.calcOpticalFlowPyrLK(self.last_grey, self.grey, points, None, winSize=(15, 15), maxLevel=3)
        step = (moved - points)[found.ravel() == 1].reshape(-1, 2)
        if len(step) < 8:
            return 0.0, 0.0
        dx, dy = np.median(step, axis=0) * k
        return float(dx), float(dy)


class Track:
    def __init__(self, tid, scene, idx, box, colour):
        self.id, self.scene = tid, scene
        self.boxes = {idx: box}
        self.poses = {}         # frame -> (keypoints, scores), only where pose was run
        self.velocity = np.zeros(2)
        self.colour = colour
        self.last = idx
        self.height = box[3] - box[1]

    def predict(self, idx):
        """Last box moved along the recent velocity (at most a few frames ahead)."""
        shift = self.velocity * min(idx - self.last, 8)
        return self.boxes[self.last] + np.concatenate([shift, shift])

    def add(self, idx, box, colour):
        step = (_centre(box) - _centre(self.boxes[self.last])) / max(idx - self.last, 1)
        self.velocity = step if len(self.boxes) == 1 else 0.6 * self.velocity + 0.4 * step
        self.boxes[idx] = box
        self.last = idx
        self.height = 0.9 * self.height + 0.1 * (box[3] - box[1])
        if colour is not None:
            self.colour = colour if self.colour is None else 0.95 * self.colour + 0.05 * colour


class Tracker:
    def __init__(self, fps):
        self.max_gap = max(2, round(MAX_GAP_S * fps))
        self.tracks, self.active = [], []
        self.scene = 0

    def cut(self):
        self.active = []
        self.scene += 1

    def _cost(self, track, idx, box, colour):
        pred = track.predict(idx)
        h = max(track.height, 1.0)
        dist = np.linalg.norm(_centre(box) - _centre(pred)) / h
        gap = idx - track.last
        if dist > 0.6 + 0.05 * min(gap, 10):
            return 1e3
        cost = 0.5 * (1 - iou(box, pred)) + dist + 0.5 * abs(np.log((box[3] - box[1] + 1e-6) / h))
        if colour is not None and track.colour is not None:
            cost += min(1.0, np.linalg.norm(colour - track.colour) / COLOUR_SCALE)
        return cost

    def update(self, idx, boxes, colours=None):
        """Feed one frame's boxes. Returns the Track of each box, in order."""
        colours = colours or [None] * len(boxes)
        self.active = [t for t in self.active if idx - t.last <= self.max_gap]
        out = [None] * len(boxes)
        # Second round without colour: a sideways arm widens the box, the colour patch then
        # lands on the background and the first round refuses a person who is clearly there.
        for use_colour in (True, False):
            free = [j for j in range(len(boxes)) if out[j] is None]
            idle = [t for t in self.active if t.last < idx]
            if not free or not idle:
                break
            cost = np.array([[self._cost(t, idx, boxes[j], colours[j] if use_colour else None) for j in free]
                             for t in idle])
            limit = MATCH_COST if use_colour else MATCH_COST_PLAIN
            # capped, so an impossible pair costs the same as leaving a track unmatched;
            # otherwise correct pairs get reshuffled just to avoid the impossible ones
            cost = np.minimum(cost, limit)
            for i, k in zip(*linear_sum_assignment(cost)):
                if cost[i, k] < limit:
                    idle[i].add(idx, np.asarray(boxes[free[k]], float), colours[free[k]] if use_colour else None)
                    out[free[k]] = idle[i]
        # A body going over a bar or landing is wide and short, which the size check above refuses.
        for j, b in enumerate(boxes):
            if out[j] is not None or (b[2] - b[0]) < FLIGHT_SHAPE * (b[3] - b[1]):
                continue
            near = [(np.linalg.norm(_centre(b) - _centre(t.predict(idx))) / max(t.height, 1.0), t.id, t)
                    for t in self.active if t.last < idx and idx - t.last <= FLIGHT_GAP
                    and np.linalg.norm(t.velocity) >= FLIGHT_SPEED * t.height]
            if near and min(near)[0] <= FLIGHT_REACH:
                track = min(near)[2]
                track.add(idx, np.asarray(b, float), None)
                out[j] = track
        for j, b in enumerate(boxes):
            if out[j] is None:
                out[j] = Track(len(self.tracks) + 1, self.scene, idx, np.asarray(b, float), colours[j])
                self.tracks.append(out[j])
                self.active.append(out[j])
        return out


def drop_duplicates(boxes, max_overlap=0.6):
    """Indices to keep when the detector boxes one person twice (boxes come best first).

    A second box can also sit inside the first one; it is dropped when most of it is covered.
    Two players standing close still differ in height or position enough to be kept.
    """
    keep = []
    for j, b in enumerate(boxes):
        area = (b[2] - b[0]) * (b[3] - b[1])
        dup = False
        for i in keep:
            a = boxes[i]
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            other = (a[2] - a[0]) * (a[3] - a[1])
            same_size = 0.5 < area / (other + 1e-9) < 2.0
            dup |= iou(a, b) > max_overlap or (same_size and inter / (min(area, other) + 1e-9) > 0.85)
        if not dup:
            keep.append(j)
    return keep


def pose_candidates(tracks, limit, min_rel_height):
    """Indices of the boxes worth running pose on: the largest people, established tracks first.

    Spectators are far smaller than the players, and pose cost grows with every person.
    """
    if not tracks:
        return []
    tallest = max(t.height for t in tracks)
    keep = [j for j, t in enumerate(tracks) if t.height >= min_rel_height * tallest]
    keep.sort(key=lambda j: -tracks[j].height * (1.25 if tracks[j].poses else 1.0))
    return sorted(keep[:limit])
