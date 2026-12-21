"""Shooting-form rules: decide which frames need a correction, and what to do about it.

The thresholds are rough coaching rules of thumb, not validated biomechanics.
Each rule is scoped so it only judges the moment it describes:
  release      frames within RELEASE_WINDOW of the highest wrist (arm, wrist, elbow)
  all          every usable frame (body lean)
  lowest_knee the single frame with the deepest knee bend
"""

RELEASE_WINDOW = 8  # frames either side of release

RULES = [
    {
        "id": "elbow_out",
        "title": "Elbow sticks out to the side",
        "metric": "elbow_flare",
        "measure": lambda v: f"{v * 100:.0f}% of shoulder width out",
        "target": "under 45% of shoulder width",
        "test": lambda m: m["elbow_flare"] > 0.45,
        "scope": "release",
        "why": "The elbow is far from the body line, so the ball drifts sideways.",
        "fix": "Keep the elbow under the ball, pointing at the basket. Drill: shoot close to the wall, elbow touching it.",
        "short": "Bring the elbow under the ball, pointing at the basket.",
        "exercises": [
            "Wall shooting: stand 1 m from a wall, elbow touching it, 20 shots",
            "Close-range form shots: 3 x 10 from 2 m, elbow in line with the eye",
        ],
        "severity": "High",
    },
    {
        "id": "arm_not_extended",
        "title": "Arm not fully straightened at release",
        "metric": "elbow_angle",
        "measure": lambda v: f"{v:.0f} deg",
        "target": "150 deg or more",
        "test": lambda m: m["elbow_angle"] < 150,
        "scope": "release",
        "why": "The shooting arm stops bent, so the shot lacks reach and power.",
        "fix": "Push up and through, finishing with the arm straight. Drill: hold the follow-through for two seconds.",
        "short": "Push up and through so the arm finishes straight.",
        "exercises": [
            "Follow-through hold: 3 x 10 shots, hold the finish for 2 seconds each",
            "Overhead reach stretch: 2 x 30 s each arm, to build shoulder and triceps reach",
        ],
        "severity": "High",
    },
    {
        "id": "no_wrist_flick",
        "title": "Wrist does not flick at release",
        "metric": "wrist_flex",
        "measure": lambda v: f"{v:.0f} deg",
        "target": "150 deg or more",
        "test": lambda m: m["wrist_flex"] < 150,
        "scope": "release",
        "why": "The wrist stays stiff, so the ball loses backspin and accuracy.",
        "fix": "Snap the wrist down after release, like reaching into a cookie jar. Drill: wrist-only flicks against a wall.",
        "short": "Snap the wrist down after release, like reaching into a cookie jar.",
        "exercises": [
            "Wrist-only flicks against a wall: 3 x 15",
            "Forearm stretch and wrist curls with a light dumbbell: 2 x 12",
        ],
        "severity": "Medium",
    },
    {
        "id": "leaning",
        "title": "Upper body leans too far",
        "metric": "trunk_lean",
        "measure": lambda v: f"{v:.0f} deg from upright",
        "target": "under 20 deg",
        "test": lambda m: m["trunk_lean"] > 20,
        "scope": "all",
        "why": "A big lean moves the shot off balance and changes the direction.",
        "fix": "Stay tall with the chest over the hips. Drill: shoot while standing with feet against a line.",
        "short": "Keep the chest tall over the hips.",
        "exercises": [
            "Plank: 3 x 30 s",
            "Dead bug: 3 x 8 each side, keeps the trunk still while the arms move",
        ],
        "severity": "Medium",
    },
    {
        "id": "not_bending_knees",
        "title": "Not bending knees for the shot",
        "metric": "knee_flex",
        "measure": lambda v: f"{v:.0f} deg at the knee",
        "target": "under 165 deg",
        "test": lambda m: m["knee_flex"] > 165,
        "scope": "lowest_knee",
        "why": "The legs do little work, so the shot relies on the arm alone.",
        "fix": "Bend the knees into a small dip before the shot and drive up. Drill: dip-and-shoot.",
        "short": "Bend the knees into a small dip, then drive up through the shot.",
        "exercises": [
            "Dip-and-shoot: 3 x 10 shots with a small knee dip before each",
            "Goblet squat: 3 x 10, builds the leg drive used in the shot",
        ],
        "severity": "Medium",
    },
]

RULE_BY_ID = {r["id"]: r for r in RULES}


def evaluate(metrics, usable, release, low_knee):
    """metrics: {frame: dict}. Returns (issues, hits) where hits maps frame -> [rule ids]."""
    release_frames = [i for i in usable if release is not None and abs(i - release) <= RELEASE_WINDOW]
    scope = {
        "release": release_frames,
        "all": usable,
        "lowest_knee": [low_knee] if low_knee is not None else [],
    }
    issues, hits = [], {}
    for rule in RULES:
        flagged = [i for i in scope[rule["scope"]] if rule["test"](metrics[i])]
        for i in flagged:
            hits.setdefault(i, []).append(rule["id"])
        issues.append({
            "id": rule["id"], "title": rule["title"], "severity": rule["severity"],
            "why": rule["why"], "fix": rule["fix"], "short": rule["short"],
            "count": len(flagged), "frame_ids": sorted(flagged),
        })
    return issues, hits


def conclude(usable_count, flagged_frames, issues):
    """Plain-language summary and exercise plan for the whole clip."""
    if usable_count == 0:
        return {"rating": "Not enough data",
                "text": "The shooter was not clear enough to judge. Film from the side with the whole body in view.",
                "problems": [], "exercises": []}
    good = usable_count - flagged_frames
    pct = round(100 * good / usable_count)
    if pct >= 80:
        rating = "Good form"
    elif pct >= 50:
        rating = "Fair form, some corrections needed"
    else:
        rating = "Needs work"
    problems = sorted([i for i in issues if i["count"]], key=lambda i: -i["count"])[:3]
    text = f"{pct}% of the clear frames ({good} of {usable_count}) show no fault. Rating: {rating}."
    if not problems:
        text += " No fault was found in the rules checked."
    exercises, seen = [], set()
    for p in problems:
        for ex in RULE_BY_ID[p["id"]]["exercises"]:
            if ex not in seen:
                seen.add(ex)
                exercises.append({"for": p["title"], "drill": ex})
    if problems:
        exercises.append({"for": "Overall", "drill": "Warm up 5 minutes, then 3 sessions a week of 50 shots "
                          "from a short distance focusing on the first problem above, with video review after each session."})
    return {
        "rating": rating,
        "text": text,
        "problems": [{"title": p["title"], "frames": p["count"], "short": p["short"]} for p in problems],
        "exercises": exercises,
    }
