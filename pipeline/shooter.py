"""Decide which tracked person is the shooter, and say how sure that is.

The shooter is the person who makes the shooting motion, not the largest or most central
one. When two people look equally likely, or nobody clearly shoots, no person is analysed
unless the user picks one.
"""
import numpy as np

from analysis.basketball_config import SHOOTER, SHOT
from analysis.shots import find_shots
from analysis.signals import Body, split_at_jumps


class Person:
    """One track with the shots found on it."""

    def __init__(self, track, bodies, found, rejected):
        self.track, self.bodies = track, bodies
        self.found = found          # [(Body, raw shot)]
        self.rejected = rejected
        self.number = None          # the number shown to the user for manual selection

    @property
    def score(self):
        return max((s["confidence"] for _, s in self.found), default=0.0)

    @property
    def frames(self):
        return min(self.track.poses), max(self.track.poses)


def _release_of(shot):
    return shot["found"][shot["lead"]]["release"]


def build_people(tracks, fps, width, height, camera):
    """People seen long enough to analyse, numbered 1.. by size, centrality and time on screen."""
    people = []
    for t in tracks:
        if len(t.poses) < SHOOTER["min_track_s"] * fps:
            continue
        bodies, found, rejected = [], [], []
        for a, b in split_at_jumps(t.poses, fps):
            if b - a < 0.4 * fps:
                continue
            body = Body(t.poses, fps, a, b, width, height, camera)
            shots, rej = find_shots(body)
            if found and shots and bodies[-1] is found[-1][0]:
                # one shot cut in two by a sudden shift: the arm finishes in the second half
                released = found[-1][0].start + _release_of(found[-1][1])
                if a - released <= 0.1 * fps and a + _release_of(shots[0]) - released <= 0.5 * fps:
                    found.pop()
            bodies.append(body)
            found += [(body, s) for s in shots]
            rejected += rej
        people.append(Person(t, bodies, found, rejected))

    def prominence(p):
        boxes = np.array([p.track.boxes[f] for f in p.track.poses if f in p.track.boxes])
        w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        off = np.hypot((boxes[:, 0] + w / 2) / width - 0.5, (boxes[:, 1] + h / 2) / height - 0.5)
        return float(np.median(w * h * (1 - np.minimum(off, 0.7)))) * len(boxes) ** 0.5

    people.sort(key=prominence, reverse=True)
    for i, p in enumerate(people):
        p.number = i + 1
    return people


def _same_person(a, b):
    """The same clothes in another scene. People seen in one scene together are never merged."""
    if a is b:
        return True
    if a.track.scene == b.track.scene and not (a.frames[1] < b.frames[0] or b.frames[1] < a.frames[0]):
        return False
    if a.track.colour is None or b.track.colour is None:
        return False
    return bool(np.linalg.norm(a.track.colour - b.track.colour) < SHOOTER["colour_match"])


def _linked(main, people):
    """main plus its best match in every other stretch of the clip, without overlaps."""
    group = [main]
    for p in sorted(people, key=lambda p: (-p.score, -len(p.track.poses))):
        if p is not main and all(_same_person(p, q) for q in group):
            group.append(p)
    return sorted(group, key=lambda p: p.frames[0])


def choose(people, person="auto"):
    """Returns {"status", "group", "confidence", "reason"}; group is [] when nobody is analysed.

    status: identified | manual | only_person (no shot) | ambiguous | no_shot | not_found | no_person
    """
    def result(status, group=(), confidence=0.0, reason=""):
        return {"status": status, "group": list(group), "confidence": round(float(confidence), 2), "reason": reason}

    if not people:
        return result("no_person", reason="No person was seen clearly enough to follow.")
    if person != "auto":
        pick = next((p for p in people if p.number == int(person)), None)
        if pick is None:
            return result("not_found", reason=f"Person {person} does not exist. {len(people)} people can be selected.")
        return result("manual", _linked(pick, people), 1.0, f"Person {person} was selected by the user.")

    best = max(people, key=lambda p: (p.score, len(p.track.poses)))
    if not best.score:
        if len(people) == 1:
            return result("only_person", [best], 0.0, "Only one person is visible, but no shot was found.")
        return result("no_shot", reason="Nobody in the clip makes a clear shooting motion.")
    group = _linked(best, people)
    rival = max((p for p in people if p not in group), key=lambda p: p.score, default=None)
    second = rival.score if rival else 0.0
    confidence = best.score - 0.5 * second
    if confidence < SHOOTER["min_confidence"]:
        if best.score < SHOT["sure_confidence"]:
            reason = "Only unclear shooting-like motions were seen."
        else:
            reason = ("More than one person could be the shooter: numbers "
                      f"{', '.join(str(n) for n in sorted((best.number, rival.number)))}.")
        return result("ambiguous", confidence=confidence, reason=reason + " Choose the person to follow if there is a shooter.")
    reason = "This person makes the clearest shooting motion."
    if second:
        reason += f" Person {rival.number} makes a weaker one."
    return result("identified", group, confidence, reason)
