"""Every tunable number of the basketball analysis, in one place.

STATUS OF THESE NUMBERS. None is a validated biomechanical norm.
  - Detection values (SHOT, ARM, SHOOTER, VIEW, QUALITY) were set from the hand-labelled
    sample clips in tests/data/basketball_labels.json. That set is small.
  - Form limits (RULE_LIMITS) are experimental coaching rules of thumb. Four of them are
    carried over unchanged from the first version of this project. The studies cited in
    form_review.py support the direction of a rule (for example "less lean"), not its limit.
Lengths are in torso lengths (mid-shoulder to mid-hip), angles in degrees, times in seconds.
"""

SHOT = {
    "raised": 0.35,             # a wrist this far above the shoulder counts as raised
    "min_height": 0.45,         # the shooting wrist must get at least this high
    "low": 0.05,                # hands must have been below this before the rise
    "max_rise_s": 1.8,          # from hands low to release; slower is not a shot
    "merge_gap_s": 0.25,        # shorter interruptions of "raised" are the same action
    "hands_together": 0.70,     # wrists closer than this can be holding a ball
    "min_together": 0.45,       # share of the rise during which the hands are together
    "min_extension": 25.0,      # the elbow must open at least this much
    "min_final_elbow": 125.0,   # ... and end at least this straight
    "elbow_fraction": 0.80,     # release: this share of the elbow extension is done ...
    "height_fraction": 0.90,    # ... and the wrist reached this share of its top height
    "release_uncertainty_s": 0.08,
    "min_confidence": 0.45,     # weaker candidates are dropped
    "sure_confidence": 0.75,    # weaker shots are reported as uncertain
    "min_dip": 8.0,             # knee bend change needed to call it a dip
    "one_leg": 30.0,            # knee-angle difference that indicates a one-leg take-off
    "one_hand": 0.90,           # hands this far apart at release: one-handed finish
    "airborne": 0.08,           # lift of ankles and toes that counts as off the floor
    "grounded": 0.04,           # ... below this the feet stayed down; in between it is left open
    "max_jump": 1.5,            # a larger "jump" is a tracking error
    "max_camera_drift": 0.60,   # more camera movement than this makes the jump unmeasurable
    "follow_max_s": 1.5,
}

ARM = {
    "extension_scale": 15.0,    # difference in final elbow angle worth one unit of evidence
    "range_scale": 90.0,        # difference in elbow opening worth one unit
    "one_hand_evidence": 2.0,   # only one arm is up: decisive
    "decide": 0.60,             # total evidence needed to name an arm
}

SHOOTER = {
    "min_confidence": 0.60,     # below this no person is analysed automatically
    "min_track_s": 0.5,
    "colour_match": 35.0,       # Lab distance to accept the same person after a scene cut
}

# shoulder width / torso length. Square to the camera it is about 0.6, so these mean very
# roughly "within 35 degrees of the front" and "within 40 degrees of the side".
VIEW = {"front": 0.50, "side": 0.38}

QUALITY = {
    "min_person_px": 150,       # height of the person's box in pixels
    "good_person_px": 250,
    "min_fps": 24,
    "good_fps": 50,
    "blur_low": 25.0,           # variance of the Laplacian on the shooter, 128 px high
    "dark": 45.0, "bright": 215.0,
    "min_visible": 0.70,        # share of shot frames in which a joint group is usable
}

METRIC_CONF = 0.5       # a reported measurement needs its joints at this confidence
MIN_WINDOW_COVER = 0.6  # ... on this share of the frames in the rule's time window
FORESHORTENED = 0.70    # limb shorter than this share of its usual length: points at the camera
MARGIN_DEG = 6.0        # typical error of 2D pose joint angles (4-7 deg in published tests)

RULE_LIMITS = {
    "knee_bend": {"min": 15.0, "margin": MARGIN_DEG},           # carried over (165 deg interior)
    "arm_extension": {"min": 150.0, "margin": MARGIN_DEG},      # carried over
    "elbow_flare": {"max": 0.45, "margin": 0.08, "judge_from": -0.30},  # carried over; the rule says
                                                                # nothing about an elbow across the body
    "trunk_lean": {"max": 20.0, "margin": MARGIN_DEG},          # carried over
    "follow_through": {"min": 0.25, "margin": 0.06},            # new, seconds
}
MIN_RULES_FOR_SUMMARY = 3   # fewer assessed rules than this gives no overall statement
