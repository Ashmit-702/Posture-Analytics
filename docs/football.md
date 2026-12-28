# Football analysis

Kicks and running from body keypoints. **Nothing is judged**: there are no validated football limits here.

## Steps

1. Detect, track and pose everybody (the same tracker basketball uses).
2. `analysis/football.py` looks for kicks and running for every tracked person.
3. The person with the clearest kick is reported, else the one who runs longest. Two similar candidates, or nobody:
   no one is measured, and `frames/people.jpg` shows the numbers for `person=N`.
4. `review.json`, `metrics.csv`, `annotated.mp4`, `frames/`.

    python run_sample.py clip.mp4 out --sport football [--person 2]

## What counts as a kick

Two routes. Neither ever confirms ball contact (`contact_confirmed` stays `false`).

**Leg swing** (`kicks[].source = "pose"`), measured as distances in the picture:

- one foot fast (10 torso lengths per second or more) while the other is nearly still and low,
- after a backswing (feet apart, knee bent 60 deg or more) and with the knee opening again,
- the foot travelling at least 1.2 torso lengths through the strike (it does not have to pass the plant
  foot sideways, so a follow-through across the body counts),
- not inside a stretch of running, and not ankles jumping back and forth.

**Ball take-off** (`source = "ball"`, needs the ball model): a ball of a plausible size, at a player's legs,
suddenly flies off, also relative to the player. It works when the leg keypoints fail. Such a kick is
`uncertain`, has no leg measurements, and `kicking_leg` can be `unclear`.

These numbers were chosen on development clips. They are not independently validated.

## Optional ball model

Put an 80-class YOLOX ONNX file at `models/ball.onnx` (or set `POSTURE_BALL_MODEL`). Tried with
[`yolox_s.onnx`](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) (Apache-2.0, 34 MB,
SHA256 `C5C2D13E59AE883E6AF3B45DAEA64AF4833A4951C92D116EC270D9DDBE998063`). Check its licence terms for your use.
No new Python package is needed. It runs on crops around moving players and kicking feet, which adds run
time, mostly on CPU.

`kicks[].ball.status`:

| status | meaning | a leg-swing kick stays "detected" |
|---|---|---|
| `left_foot` | a ball was at the foot or legs and then left | yes |
| `stayed` | the ball did not move (practice swing, miss) | no |
| `not_at_foot`, `not_seen`, `unclear` | nothing shows a ball was kicked | no |

The detector misses small and blurred balls, so a real kick can stay "uncertain". The file is not in the
repository; each machine that should use it needs its own copy.
## Running

The two feet take turns being clearly higher, 143-300 times a minute, for at least four steps. This is
visible from the front, the side and at an angle. Reported: cadence, knee drive, swing knee bend, trunk lean, left/right differences
(differences only from a true side view). The same code (`analysis/gait.py`) serves athletics.

## Limits

- No ball speed or direction. Without the ball model, a practice swing without a ball counts as a kick.
- A leg swing straight towards or away from the camera is not seen (the ball route may still see it).
- Running angles (knee drive, lean) need a side or angled view; cadence does not.
- No ground contact time, flight phases, speed or distances.
- Angles are angles in the picture. From an angled view they can be off by much more than a few degrees.
- At 30 fps a kick swing lasts only a few frames, so the strike and the phase borders are rough.
- A track that is lost for more than a second, or cut by an edit, becomes another person.

## review.json

`schema: "football-1"`, `sport: "football"`, `result: "analysed" | "insufficient_data"`, `player`, `people`,
`kicks[]` (`kicking_leg`, `plant_leg`, `strike_frame`, `phases[]`, `measurements{}`, `image`), `running`,
`video_quality`, `conclusion`, `supported`, `unsupported`. A missing value is `null` with a `reason`.

In `GET /api/jobs/<id>` it is under `report`. `review` stays `null`, so older clients do not read it as basketball.

`metrics.csv`: `frame, seconds, sport, locked, valid, knee_L, knee_R, hip_L, hip_R, trunk_lean, event, phase`.
Knee and hip are the angle inside the joint (180 = straight); `review.json` gives bend (0 = straight).
