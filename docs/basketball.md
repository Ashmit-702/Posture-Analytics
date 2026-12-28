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
  model (see football.md) the release is taken from the ball when it is watched leaving the hand
  (`confirmed_by_ball: true`). The detector often does not see the ball, and then nothing changes.
- Angles are angles in the picture, not 3D joint angles. "Side" and "front" are accepted up to roughly 40 and 35 degrees off, which makes lean and bend look smaller.
- A shot whose arm never opens beyond 125 degrees is not recognised as a shot.
- Shots mostly hidden behind another player or an object are missed.
- The knee-bend rule checks depth only. Timing and order, such as "knees lead" against "hips lead" or dipping too early, are not checked.
- The set point is reported up to 8 frames too early when the elbow stays bent for a while. It is not used by any rule.
- A landing can be reported just before a cut although the feet are still in the air.
- When the ball is held up long after the arm has stopped moving, the shot is reported where the arm moved, not where the ball leaves.
- After a scene cut the shooter is recognised by clothing colour only. People in similar clothes can be confused, also when you choose the person yourself.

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

Football has its own analysis and report (docs/football.md). Athletics computes poses one person at a time. Basketball and football compute all people of a frame together, which is faster in crowds. On a GPU this changes raw scores by about 0.002 and can move a joint by a pixel, rarely more.

## GPU

`review.json` contains `inference_device`, the device that was really used. When a GPU was requested but the CPU is used, the log says so. Set `POSTURE_REQUIRE_GPU=1` to make that an error.

The usual cause: `rtmlib` installs the CPU package `onnxruntime`, which hides `onnxruntime-gpu`. To fix it, in the project folder:

    venv\Scripts\python -m pip uninstall -y onnxruntime onnxruntime-gpu
    venv\Scripts\python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"
    venv\Scripts\python -c "from pipeline.pose_rtmw import *; print(inference_device(build_model()))"

The last line must print `cuda`. The download is about 2 GB and brings the CUDA 13 libraries, which need a recent NVIDIA driver. Installing `rtmlib` again brings the CPU package back.

The web server keeps the models loaded in one worker process, so GPU memory stays in use between jobs until the server stops.
