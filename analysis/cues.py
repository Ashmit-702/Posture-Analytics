"""Posture fault cues: a few coaching rules of thumb applied to what was measured.

They are not validated on labelled footage, so they are worded as things to check in the video.
Angles are angles in the picture. A measurement without a value raises no cue.
"""

LOW_ELBOW = ("arm_to_trunk_release", "<", 80, "the throwing elbow is low at the release", "Lift the elbow to shoulder height or above.")
STIFF_LANDING = ("landing_knee_bend", "<", 30, "the legs stay fairly straight on landing", "Bend the knees to absorb the landing.")
FREE_LEG = ("free_knee_drive", "<", 45, "the free leg is not driven high at take-off", "Swing the free thigh up towards level.")

# (measurement, comparison, limit, what was seen, advice)
RULES = {
    "long_jump": [
        ("takeoff_knee_bend", ">", 40, "the take-off leg bends a lot", "Plant a firm, nearly straight take-off leg."),
        FREE_LEG,
        ("trunk_lean_takeoff", ">", 20, "the trunk leans forwards at take-off", "Stay tall off the board."),
        STIFF_LANDING,
    ],
    "high_jump": [
        ("takeoff_knee_bend", ">", 45, "the take-off leg bends a lot", "Keep the take-off leg firm."),
        FREE_LEG,
        ("trunk_lean_takeoff", ">", 15, "the trunk leans forwards at take-off", "Take off upright, leaning away from the bar."),
    ],
    "javelin": [
        ("lead_knee_bend", ">", 30, "the front leg gives way at the release", "Brace the front leg."),
        ("elbow_release", "<", 120, "the throwing arm is quite bent at the release", "Release with a longer arm."),
    ],
    "discus": [
        ("lead_knee_bend", ">", 50, "the front leg is deeply bent at the release", "Drive up through the front leg."),
        ("elbow_release", "<", 140, "the throwing arm is bent at the release", "Keep the throwing arm long."),
    ],
    "jump_shot": [LOW_ELBOW, STIFF_LANDING],
    "throw": [LOW_ELBOW],
    "stance": [
        ("knee_bend", "<", 35, "the stance is high", "Sit lower by bending hips and knees."),
        ("stance_width", "<", 0.8, "the feet are close together", "Set the feet wider than the shoulders."),
        ("trunk_lean", ">", 45, "the player bends at the waist", "Keep the chest up and lower the hips instead."),
    ],
    "save_attempt": [
        ("hand_height", "<", -0.8, "the hands are low at the release", "Hold the hands up, ready to block."),
        ("knee_bend", "<", 15, "the legs are straight at the release", "Set with the knees slightly bent."),
    ],
    "sprint_top": [
        ("trunk_lean", ">", 20, "a large forward lean at top speed", "Run tall once up to speed."),
        ("trunk_lean", "<", -5, "leaning backwards at top speed", "Keep the hips under the shoulders."),
        ("knee_drive_left", "<", 45, "a low left knee drive at top speed", "Bring the knee through higher."),
        ("knee_drive_right", "<", 45, "a low right knee drive at top speed", "Bring the knee through higher."),
    ],
}
UNITS = {"deg": " deg", "torso lengths": " torso lengths"}


def cues(kind, measurements):
    """[(what was seen, advice)] for one set of measurements."""
    out = []
    for key, how, limit, seen, advice in RULES.get(kind, []):
        item = measurements.get(key) or {}
        value = item.get("value")
        if value is None or not (value > limit if how == ">" else value < limit):
            continue
        out.append((f"{seen} ({item['name'].lower()}: {value}{UNITS.get(item.get('unit'), '')})", advice))
    return out


def finding(where, seen, advice):
    return {"level": "cue", "topic": "technique cue", "text": f"{where}: possibly {seen}.",
            "advice": f"{advice} Unvalidated rule of thumb: check the video."}
