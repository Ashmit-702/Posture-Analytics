# Basketball analysis

What the basketball engine does, what its numbers mean, and where it stops.

## Steps

1. **Detect, track, pose** (`pipeline/tracker.py`, `pipeline/pose_rtmw.py`). Everybody relevant is followed through the clip, including short gaps and crossing players. Scene cuts are detected.
2. **Find the shooter** (`pipeline/shooter.py`). The shooter is whoever makes the shooting motion, not the largest or most central person.
3. **Find shots and phases** (`analysis/shots.py`). The hands rise together from below the shoulders, then the elbow opens overhead.
4. **Measure** (`analysis/measurements.py`). Each measurement states which camera views and joints it needs.
5. **Judge** (`pipeline/form_review.py`). Rules compare one measurement of one shot with an experimental limit.
6. **Report**: `review.json`, `metrics.csv`, `annotated.mp4`, `frames/`.

All tunable numbers are in `analysis/basketball_config.py`.

## Result states

| `status` in review.json | Meaning | Judged? |
|---|---|---|
| `identified` | One person clearly makes the shooting motion | yes |
| `manual` | You chose the person | yes |
| `only_person` | One person, but no shot found | no |
| `ambiguous` | Several people could be the shooter, or the motions are too unclear | no |
| `no_shot`, `no_person`, `not_found` | Nothing to analyse, or the chosen number does not exist | no |

| Result of a check | Meaning |
|---|---|
| `issue` / `occasional_issue` | Outside the limit by more than the measurement error, in at least half / fewer than half of the judged shots |
| `no_issue` | Inside the limit by more than the measurement error |
| `insufficient_evidence` | Measured, but too close to the limit to tell |
| `not_assessed` | Not measured; the reason is given |
| `not_applicable` | The rule does not fit this kind of shot |

A missing value is `null` in JSON and blank in the CSV, never 0. With fewer than three checks there is no overall statement.

## Choosing a person, arm or kind of shot

When the shooter is unclear, open `frames/people.jpg` (also shown in both web pages) and run again with that number.

    python run_sample.py clip.mp4 out --review --person 2 --arm L --profile free_throw

The API takes the same options: `person=2&arm=left&profile=free_throw`.

## How to film

- One unedited recording, camera on a tripod at chest height, 60 fps or more.
- The whole body in the picture, from the feet to the hands held overhead.
- From the **side** for knee bend, forward lean and wrist snap. From the **front** for elbow alignment. One clip cannot show both.
- At least 5 shots, starting before the dip and ending after the landing.

## Rules and their basis

**No limit below is validated.** The sources support the direction of a rule, not its number.

| Rule | View | Experimental limit | Basis |
|---|---|---|---|
| Knee bend | side, oblique | 15 deg or more | [Univ. of Kansas 2022](https://news.ku.edu/2022/05/26/study-photographically-identifies-characteristics-make-proficient-basketball-scorers) |
| Arm extension | any, arm not pointing at the camera | 150 deg or more | [Coaching advice](https://www.breakthroughbasketball.com/fundamentals/shooting-technique). Contested: [one study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8822900) links a smaller elbow angle to mid-range success |
| Elbow alignment | front | at most 45% of shoulder width outwards | Univ. of Kansas 2022. [Some coaches disagree](https://www.breakthroughbasketball.com/training/beef-shooting-formula) |
| Body lean | side, front | at most 20 deg | [Cabarkapa et al. 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10436204/) |
| Follow-through | any | 0.25 s or more | Coaching advice only |

Joint angles from 2D pose are typically off by [4 to 7 degrees](https://pmc.ncbi.nlm.nih.gov/articles/PMC8099131), so angle rules stay silent within 6 degrees of the limit. Layups are measured but not judged.

## Known limits

- Every release is an estimate from arm motion; for layups and dunks it is marked uncertain. With the optional ball
  model (below) the release is taken from the ball when it is watched leaving the hand
  (`confirmed_by_ball: true`). When the ball is still seen in the hand after the arm estimate, the release is moved
  to that frame (not marked confirmed). The detector often does not see the ball, and then nothing changes.
  A fitted flight that starts at the hand (see below) also confirms the release.
- Angles are angles in the picture, not 3D joint angles. "Side" and "front" are accepted up to roughly 40 and 35 degrees off, which makes lean and bend look smaller.
- A shot whose arm never opens beyond 125 degrees is not recognised as a shot.
- Shots mostly hidden behind another player or an object are missed.
- The knee-bend rule checks depth only. Timing and order, such as "knees lead" against "hips lead" or dipping too early, are not checked.
- The set point is reported up to 8 frames too early when the elbow stays bent for a while. It is not used by any rule.
- A landing can be reported just before a cut although the feet are still in the air.
- When the ball is held up long after the arm has stopped moving, the shot is reported where the arm moved, not where the ball leaves.
- After a scene cut the shooter is recognised by clothing colour only. People in similar clothes can be confused, also when you choose the person yourself.

## Optional ball model

Put an 80-class YOLOX ONNX file at `models/ball.onnx` (or set `POSTURE_BALL_MODEL`). Tried with
[`yolox_s.onnx`](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) (Apache-2.0, 34 MB,
SHA256 `C5C2D13E59AE883E6AF3B45DAEA64AF4833A4951C92D116EC270D9DDBE998063`). Check its licence terms for your use.
The file is not in the repository. Without it releases, dribbles and ball speed stay estimates or empty.

## Dribbling and defence (`mode=dribbling`, `mode=defence`)

Separate from the shooting review, which is unchanged. The report is under `report` (schema
`basketball-skill-1`), not `review`.

- **Dribbling**: downward hand pushes below chest height in which the elbow straightens. At least four in a row
  are needed, and movements made in the air are ignored, so a very short dribble is missed. Bounces, rate, rhythm,
  hand travel and speed, switches between hands, knee bend, lean, and head-down share (side view) as a proxy for
  court vision. It is `estimated` without the ball model; a pumping arm can still be counted. Alternating arm
  swings while walking or running are left out, as are short pumps while the feet keep trading places; this can
  also drop a moving dribble. With the model a dribble is `uncertain` when no ball is seen at the hand. Also with it,
  pushes and crossovers (front or angled view) are checked against the ball and each confirmed push gets the
  frame of the ball's lowest point.
- **Defence**: stance episodes (knee bend, width, hands up), slides and direction changes (front or angled view),
  and a reaction time after an opponent's one-handed release when one is seen. A stance needs both feet at about
  the same level and, seen from the front, hands held apart; from the side it is `uncertain`, because holding a
  ball cannot be ruled out. Hands down below the knees (a sprint start) are not a stance. Both knees must be bent
  when seen from the front or an angle, and someone walking or running is not in a stance.

Tactical analysis is **not** implemented: it needs court calibration and team identification. Neither mode is
validated on labelled footage.

## Validation

    python tools/validate_basketball.py

This compares the engine with the labels in `tests/data`. Those labels were read by eye by the developer assistant, and the detection settings were tuned on the same clips, so the result is optimistic. To make it meaningful:

1. Add new clips: `python tools/validate_basketball.py --add clip.mp4 --name my_clip`
2. Add their release frames to `tests/data/basketball_labels.json`.
3. Have a coach add `"coach": {"knee_bend": "issue"}` and similar to each shot. The tool then reports how often the rules agree.

Include left-handed shooters: the current set has none, only mirrored recordings.

## API compatibility

Endpoints, file names and all keys of the first `review.json` are unchanged. `arm` and `profile` are new and optional. In `issues` and `problems`, `id` keeps the first version's name and `rule` has the new one:

| `id` | `rule` |
|---|---|
| `not_bending_knees` | `knee_bend` |
| `arm_not_extended` | `arm_extension` |
| `elbow_out` | `elbow_flare` |
| `leaning` | `trunk_lean` |
| `no_wrist_flick` | `wrist_flick`: still listed, always `not_assessed`, count 0 |
| `follow_through` | `follow_through`: new |

`shots[].checks[].id` uses the new names; that list did not exist before.

What a client must know, because it could not be kept:

- `issues[].count` and `assessed_frames` count shots, not frames. Each shot is judged on one moment.
- `conclusion.rating` has new texts: "No issue found in the checks made", "Something to work on", "Partly assessed", "Measured only", "Not enough data". Do not compare with the old ones.
- `release`, its angles and `shooting_arm` can be `null`. The angles have their first meaning: that frame only, unsigned, 180 = straight wrist.
- In basketball, `person=N` numbers people over the whole clip. The numbers are in `frames/people.jpg`.
- A clip can finish without a verdict. Read `status`.
- `metrics.csv` has extra columns at the end.

Handball is described in docs/handball.md; football was archived (archive/football). Athletics running computes poses one person at a time. Basketball, handball and the athletics jumps and throws compute all people of a frame together, which is faster in crowds. On a GPU this changes raw scores by about 0.002 and can move a joint by a pixel, rarely more.

- **Fast break** (`mode=fast_break`): runs across the picture, with speed, acceleration, distance, step rate and
  lean. It cannot tell a fast break from another fast run. **Pick-and-roll pacing is not analysed**: teams and roles
  are not identified.
- **Release angle and arc** (shooting mode, only with the optional ball model). The whole frame and four parts of
  it are searched for the ball around the shot, and a gravity parabola that starts at the shooter's hand is fitted.
  - *Release angle*: direction of the ball as it leaves the hand, side view only (at an angle it reads too high).
  - *Arc height*: top of the flight above the release, in torso lengths (side or angled view).
  - *Entry angle* (the "shooting arc" for which coaches often cite 45-48 deg): **never measured**, the rim is not
    detected.
  - Not given for layups and dunks, or when the ball leaves the picture, is blurred too often or is seen from the
    front. Not validated against measured trajectories. A flight also supplies the release frame when the older
    check finds none. The extra search adds five ball-model passes per frame for about 1.4 s around each shot.

A dribble also reports the distance to the nearest person at a similar depth and the share of time they are within
1.5 torso lengths: proximity, not proof of defensive pressure. With the ball model it reports the bounce depth and
its spread, and a crossover count only when at least half the pushes were confirmed and the ball was followed from
one side of the body to the other. The ball is often not seen during a dribble, and these then have no value.

A fast run reports slowing down, and time to the fastest point and acceleration only when the run was seen starting.
A stance reports the speed (90th percentile) and distance of its slides; walking, running and upright movement are
not slides. All are distances in the picture, not court positions.

A detected figure that never changes pose or place (a painting, poster or statue) is ignored in auto mode when
someone else is moving. A real player crouching to catch a ball can still be reported as a stance.

**Pick-and-roll is not analysed.** It needs the ball handler, the screener and both teams. The ball is often lost
during dribbles, shirt colours do not reliably give teams, screen contact cannot be seen from one camera, and there
is no labelled pick-and-roll footage to test against.

## GPU

`review.json` contains `inference_device`, the device that was really used. When a GPU was requested but the CPU is used, the log says so. Set `POSTURE_REQUIRE_GPU=1` to make that an error.

The usual cause: `rtmlib` installs the CPU package `onnxruntime`, which hides `onnxruntime-gpu`. To fix it, in the project folder:

    venv\Scripts\python -m pip uninstall -y onnxruntime onnxruntime-gpu
    venv\Scripts\python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"
    venv\Scripts\python -c "from pipeline.pose_rtmw import *; print(inference_device(build_model()))"

The last line must print `cuda`. The download is about 2 GB and brings the CUDA 13 libraries, which need a recent NVIDIA driver. Installing `rtmlib` again brings the CPU package back.

The web server keeps the models loaded in one worker process, so GPU memory stays in use between jobs until the server stops.
