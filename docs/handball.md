# Handball analysis

Five modes, chosen by the user. **Nothing is judged** and **nothing here is validated**: there is no labelled
handball footage in this project. The rules are tested on synthetic keypoints only.

    python run_sample.py clip.mp4 out --sport handball [--mode goalkeeper] [--person 2] [--height 188]

The API takes `sport=handball&mode=...&height=...`. The report is under `report` (schema `handball-1`).

| mode | finds | main measurements |
|---|---|---|
| `auto` (jump shot) | one-handed overarm throws, airborne or not | jump height, flight time, release against jump peak, elbow and arm angles, arm-swing speed, ball speed |
| `goalkeeper` | the thrower's release and the keeper's response | reaction time, knee bend, stance width, hand height and spread, sideways movement |
| `fast_break` | fast runs across the picture | top and mean speed, acceleration, distance, step rate, lean |
| `defence` | crouched stance with the feet apart | knee bend, width, hands up, slides, direction changes, reaction time |
| `passing` | one-handed throwing motions | arm mechanics, ball speed, whether the ball reached another person |

## How the estimates work

- **Release**: the frame, at or up to 0.1 s after the fastest hand movement, in which the elbow has mostly
  opened. The ball is not used for this.
- **Jump**: both feet leave the level they stood on and the hips rise. Jump height, duration and the landing are
  only given when the landing is seen.
- **Status**: without the ball model, a jump shot, a throw and a reaction time are at best `estimated`: the pose
  alone does not show that a ball left the hand.
- **Passing and spacing**: with the ball model, the time from release to the receiver's hands is given. Spacing in
  `defence` is the distance across the picture to the nearest other person, not a court distance, and that person
  may be a team-mate, an opponent or an official.
- **Reaction time**: from another person's estimated release to the first clear movement of the keeper or
  defender. Both ends are estimates, so expect an error of several frames. It is left empty when the player was
  already moving, moved within 0.1 s, or no release is visible.
- **Ball speed and pass reception**: need the optional ball model (docs/basketball.md). Without it they are
  empty. A thrown handball is often blurred at 30 fps, so even with the model it can be missed.
- **Metres and m/s**: never reported. They need camera calibration; `--height` is only recorded with the result.
- **Throws**: the hand must move forwards rather than steeply upwards (a basketball-style shot is left out), and
  movements during a dribble are ignored. A pass is `uncertain` unless the ball model sees it reach another person. When the model
  looks and sees no ball in the hand, the event is labelled "Arm movement like a throw".
- **Choosing the athlete**: automatic when one person clearly makes the movement, otherwise pick a number from
  `frames/people.jpg`. The goalkeeper is the one person who does not make a throwing motion.

Elbow angles are included in `metrics.csv`. Posture cues for the jump shot, goalkeeper and stance are unvalidated
rules of thumb (docs/athletics.md, Posture cues). Shot success and passing accuracy need the goal and the intended
target, which are not detected.

## Not measured

Position relative to the goal, saves, shot direction or target, passing accuracy against an intended target,
two-handed and wrist passes, tactical positioning (needs court calibration and team identification), blocks
and contacts.

The mode is taken on trust: it is not checked that the clip really shows that action. In a defence or
goalkeeper clip, other people's arm movements can be taken for a throw.
