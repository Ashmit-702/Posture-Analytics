"""Shooting-form rules: judge each shot's measurements, then summarise the clip.

A rule never looks at raw frames. It takes one measurement that is already tied to a phase,
a camera view and clearly visible joints (analysis/measurements.py). Its answer per shot:

  issue         measured, and outside the limit by more than the measurement error
  no_issue      measured, and inside the limit by more than the measurement error
  too_close     measured, but too near the limit to tell from video
  not_assessed  no trustworthy measurement (wrong view, hidden joints, uncertain release, ...)
  not_applicable the rule does not belong to this kind of shot

The limits live in analysis/basketball_config.py. All of them are EXPERIMENTAL: the sources
below support the direction of a rule, none of them gives a pass/fail number.
"""
from analysis.basketball_config import MIN_RULES_FOR_SUMMARY, RULE_LIMITS

SOURCES = {
    "ku_free_throw_2023": {
        "title": "Cabarkapa et al. 2023, Biomechanical characteristics of proficient free-throw shooters",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10436204/"},
    "ku_photo_2022": {
        "title": "University of Kansas 2022, characteristics of proficient basketball scorers",
        "url": "https://news.ku.edu/2022/05/26/study-photographically-identifies-characteristics-make-proficient-basketball-scorers"},
    "breakthrough_form": {
        "title": "Breakthrough Basketball, shooting technique and fundamentals",
        "url": "https://www.breakthroughbasketball.com/fundamentals/shooting-technique"},
    "breakthrough_beef": {
        "title": "Breakthrough Basketball, why the BEEF formula misses (argues against 'elbow under the ball')",
        "url": "https://www.breakthroughbasketball.com/training/beef-shooting-formula"},
}

# Which rules make sense for which kind of shot. A layup is a running, often one-handed
# finish: none of these set-position rules fits it, so it is measured but not judged.
PROFILES = {
    "jump_shot": {"label": "Jump shot", "rules": ("knee_bend", "arm_extension", "elbow_flare", "trunk_lean", "follow_through")},
    "free_throw": {"label": "Free throw", "rules": ("knee_bend", "arm_extension", "elbow_flare", "trunk_lean", "follow_through")},
    "layup": {"label": "Layup", "rules": ()},
}
TYPE_PROFILE = {"jump_shot": "jump_shot", "set_shot": "jump_shot", "jump_or_set_shot": "jump_shot", "layup": "layup"}


def _deg(v):
    return f"{v:.0f} deg"


RULES = [
    {
        "id": "knee_bend", "check": "knee bend", "metric": "knee_flexion", "phase": "dip", "severity": "Medium",
        "title": "Little knee bend before the shot", "measure": _deg, "value": lambda v: v,
        "why": "With straight legs the arm has to supply the power, which gets harder with distance.",
        "fix": "Bend the knees into a small dip before the lift and drive up through the shot.",
        "short": "Dip a little deeper, then drive up.",
        "exercises": ["Dip-and-shoot: 3 x 10 close shots with a clear knee dip before each"],
        "basis": "Checks only how deep the knees bend, not whether hips or knees start the dip. Deeper hip, knee and "
                 "ankle bend in the preparation went with better free-throw accuracy.",
        "sources": ["ku_photo_2022"],
    },
    {
        "id": "arm_extension", "check": "arm extension", "metric": "elbow_extension", "phase": "release", "severity": "Medium",
        "title": "Shooting arm stays bent at release", "measure": _deg, "value": lambda v: v,
        "why": "The arm stops short, so the push behind the ball varies more from shot to shot.",
        "fix": "Push up through the ball until the arm is straight.",
        "short": "Finish the push with a straight arm.",
        "exercises": ["One-hand form shots from 1-2 m: 3 x 10, freeze with the arm straight"],
        "basis": "Common coaching advice. No study found gives a limit, and one links a smaller elbow angle "
                 "to success at mid range.",
        "sources": ["breakthrough_form"],
    },
    {
        "id": "elbow_flare", "check": "elbow alignment", "metric": "elbow_flare", "phase": "set point to release",
        "severity": "Medium", "title": "Elbow points out to the side",
        "measure": lambda v: f"{abs(v) * 100:.0f}% of shoulder width {'outwards' if v >= 0 else 'inwards'}", "value": lambda v: v,
        "why": "Pushing from outside the shoulder line adds sideways force to the ball.",
        "fix": "Lift the ball with the forearm close to vertical, elbow near the shoulder line.",
        "short": "Bring the elbow in towards the shoulder line.",
        "exercises": ["Form shots facing a line on the floor: 3 x 10, forearm and ball over the line"],
        "basis": "Proficient shooters kept the forearm closer to vertical. Coaches disagree on how strict to be.",
        "sources": ["ku_photo_2022", "breakthrough_beef"],
    },
    {
        "id": "trunk_lean", "check": "body lean", "metric": "trunk_lean", "phase": "release", "severity": "Medium",
        "title": "Body leans at release", "measure": _deg, "value": abs,
        "why": "Leaning makes balance and release height change between shots.",
        "fix": "Keep the chest over the hips and land where you took off.",
        "short": "Stay upright through the release.",
        "exercises": ["Shoot and hold the landing for 2 seconds: 3 x 8"],
        "basis": "Proficient free-throw shooters leaned forward less at release.",
        "sources": ["ku_free_throw_2023"],
    },
    {
        "id": "follow_through", "check": "follow-through", "metric": "follow_through", "phase": "follow-through",
        "severity": "Low", "title": "Follow-through drops early",
        "measure": lambda v: f"held {v:.2f} s", "value": lambda v: v,
        "why": "Pulling the hand down early can cut the push short.",
        "fix": "Keep the shooting hand up until the ball reaches the rim.",
        "short": "Hold the finish a little longer.",
        "exercises": ["Hold the follow-through until the ball hits the rim: 3 x 10"],
        "basis": "Widely taught by coaches. No study found measures how long it should last.",
        "sources": ["breakthrough_form"],
    },
]
RULE_BY_ID = {r["id"]: r for r in RULES}
# The ids the first version of review.json used. The API keeps them in "id"; "rule" has the new name.
API_ID = {"knee_bend": "not_bending_knees", "arm_extension": "arm_not_extended", "elbow_flare": "elbow_out",
          "trunk_lean": "leaning", "follow_through": "follow_through"}
# This rule was dropped (hand points are too inaccurate for a limit). Clients may still look it up.
RETIRED = {"id": "no_wrist_flick", "rule": "wrist_flick", "title": "Wrist does not flick at release", "check": "wrist flick",
           "phase": "follow-through", "state": "not_assessed", "severity": "Medium", "target": "no limit", "experimental": True,
           "why": "", "fix": "", "short": "", "basis": "The wrist snap is measured in each shot but not judged.", "sources": [],
           "count": 0, "assessed_shots": 0, "assessed_frames": 0, "issue_shots": [], "ok_shots": [], "too_close_shots": [],
           "reason": "the wrist is measured but no longer judged", "frames": []}
STATES = ("issue", "no_issue", "too_close", "not_assessed", "not_applicable")


def target_text(rule_id):
    lim = RULE_LIMITS[rule_id]
    unit = {"elbow_flare": lambda x: f"{x * 100:.0f}% of shoulder width", "follow_through": lambda x: f"{x:.2f} s"}
    show = unit.get(rule_id, _deg)
    return f"{show(lim['min'])} or more" if "min" in lim else f"{show(lim['max'])} or less"


def judge(rule_id, value):
    """issue / no_issue / too_close, or not_assessed when the rule does not cover the value."""
    lim, v = RULE_LIMITS[rule_id], RULE_BY_ID[rule_id]["value"](value)
    if v < lim.get("judge_from", v):
        return "not_assessed"
    room = v - lim["min"] if "min" in lim else lim["max"] - v   # positive = inside the limit
    return "no_issue" if room >= lim["margin"] else "issue" if room <= -lim["margin"] else "too_close"


def profile_of(shot, requested="auto"):
    """Rule profile of a shot: the user's choice, or the detected type. None = type unknown."""
    if requested in PROFILES:
        return requested
    return TYPE_PROFILE.get(shot["type"])


def review_shot(shot, measurements, profile):
    """[{rule, state, value, text, reason, frame}] for one shot, one entry per rule."""
    out = []
    for rule in RULES:
        m = measurements[rule["metric"]]
        check = {"id": rule["id"], "check": rule["check"], "state": "not_assessed", "value": None, "text": "",
                 "reason": "", "frame": None}
        if shot["status"] != "detected":
            check["reason"] = "this shot is uncertain"
        elif profile is None:
            check["reason"] = "the kind of shot could not be determined"
        elif rule["id"] not in PROFILES[profile]["rules"]:
            check.update(state="not_applicable", reason=f"not used for a {PROFILES[profile]['label'].lower()}")
        elif m["value"] is None:
            check["reason"] = m["reason"]
        else:
            check.update(state=judge(rule["id"], m["value"]), value=m["value"], text=rule["measure"](rule["value"](m["value"])),
                         frame=m["frame"])
            if check["state"] == "not_assessed":
                check["reason"] = "the elbow is far across the body, which this rule does not cover"
            if check["state"] == "too_close":
                check["reason"] = "too close to the limit to tell from video"
        out.append(check)
    return out


def summarise_rules(reviews):
    """Combine per-shot checks into one entry per rule. reviews: [(shot number, checks)]."""
    issues = []
    for rule in RULES:
        rows = [(n, next(c for c in checks if c["id"] == rule["id"])) for n, checks in reviews]
        by = {s: [n for n, c in rows if c["state"] == s] for s in STATES}
        judged = len(by["issue"]) + len(by["no_issue"])
        if by["issue"]:
            # half or more of the judged shots: a pattern, otherwise it happened now and then
            state = "issue" if len(by["issue"]) * 2 >= judged else "occasional_issue"
        elif by["no_issue"]:
            state = "no_issue"
        elif by["too_close"]:
            state = "insufficient_evidence"
        elif rows and len(by["not_applicable"]) == len(rows):
            state = "not_applicable"
        else:
            state = "not_assessed"
        reasons = [c["reason"] for _, c in rows if c["state"] in ("not_assessed", "too_close", "not_applicable")]
        issues.append({
            "id": rule["id"], "title": rule["title"], "check": rule["check"], "phase": rule["phase"], "state": state,
            "severity": rule["severity"], "why": rule["why"], "fix": rule["fix"], "short": rule["short"],
            "target": target_text(rule["id"]), "experimental": True, "basis": rule["basis"],
            "sources": [SOURCES[s] for s in rule["sources"]],
            "count": len(by["issue"]), "assessed_shots": judged, "assessed_frames": judged,
            "issue_shots": by["issue"], "ok_shots": by["no_issue"], "too_close_shots": by["too_close"],
            "reason": max(set(reasons), key=reasons.count) if reasons and not judged else
                      ("no shot was found" if not rows else ""),
        })
    return issues


def conclude(shots, issues, status_reason=""):
    """Overall statement. It counts evidence; it never turns missing evidence into praise."""
    sure = [s for s in shots if s["status"] == "detected"]
    judged = [i for i in issues if i["assessed_shots"]]
    found = sorted((i for i in judged if i["count"]), key=lambda i: (-i["count"] / i["assessed_shots"], -i["count"]))
    not_assessed = [i["check"] for i in issues if not i["assessed_shots"] and i["state"] != "not_applicable"]
    base = {"problems": [], "exercises": [], "not_assessed": not_assessed, "checks_made": len(judged), "shots_judged": len(sure)}
    if not sure:
        return {**base, "rating": "Not enough data", "text": "Not assessed. " + (status_reason or "No clear shot was found.")}
    if all(i["state"] == "not_applicable" for i in issues):
        return {**base, "rating": "Measured only", "text": f"{len(sure)} shot(s) found. There are no form rules for this kind "
                "of shot, so it was measured but not judged."}
    if not judged:
        return {**base, "rating": "Not enough data", "text": f"{len(sure)} shot(s) found, but nothing could be judged reliably. "
                "See the reasons for each check and the filming advice."}
    names = ", ".join(i["check"] for i in judged)
    text = f"{len(sure)} shot(s) judged on: {names}. "
    if found:
        rating = "Something to work on"
        text += "Possible issue: " + "; ".join(f"{i['check']} in {i['count']} of {i['assessed_shots']} judged shot(s)"
                                               for i in found) + "."
    elif len(judged) < MIN_RULES_FOR_SUMMARY:
        rating = "Partly assessed"
        text += "No issue was found in these checks, but too few could be made for an overall statement."
    else:
        rating = "No issue found in the checks made"
        text += "No issue was found in these checks."
    if not_assessed:
        text += f" Not assessed: {', '.join(not_assessed)}."
    return {**base, "rating": rating, "text": text,
            "problems": [{"title": i["title"], "shots": i["count"], "frames": i["count"], "short": i["short"]} for i in found[:3]],
            "exercises": [{"for": i["title"], "drill": e} for i in found[:3] for e in RULE_BY_ID[i["id"]]["exercises"]]}
