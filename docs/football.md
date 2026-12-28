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

The swinging foot passes the planted foot:

- fast (10 torso lengths per second or more) while the other foot is nearly still,
- low (a running stride passes high), with the knee opened again (65 deg of bend or less),
- after a backswing of 60 deg or more, ending well in front of the plant foot,
- moving one way (ankles that swap left/right between frames are rejected).

The **strike** is the frame of that pass. It is not confirmed ball contact.

These numbers were chosen while looking at the sample clips, including basketball clips used as
"no kick here" examples. They are not independently validated.

## Running

Legs pass each other at a regular 120-300 steps per minute, at least four steps, with one foot clearly
higher while passing. Reported: cadence, knee drive, swing knee bend, trunk lean, left/right differences
(differences only from a true side view). **No real running clip was available: tested on synthetic players only.**

## Limits

- No ball detection: no contact, ball speed or direction. A practice swing without a ball counts as a kick.
- Side or angled view only. A kick or run towards the camera is not seen.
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
