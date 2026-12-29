# Athletics analysis

One person is followed and their knee, hip and trunk angles are written to `metrics.csv` (jump and throw modes add elbow
angles). No scores or verdicts are given; see Posture cues.

- With `person=auto`, a person seen running is followed (the longest stretch wins). If nobody runs,
  the largest, most central person is followed, as before.
- With `person=N` the N-th most prominent person at first sight is followed.
- When the followed person runs, `review.json` (schema `athletics-1`, under `report` in the API) gives
  cadence, knee drive, swing knee bend, trunk lean and left/right differences.
- Otherwise there is no `review.json`; only the video and CSV.

Running is recognised from the feet taking turns being higher (`analysis/gait.py`), from the front, side or an
angle. Walking is slower (under 143 steps a minute) and is not counted. From the front only cadence is given;
the angles need a side or angled view. Cadence has not been checked against an independent measurement.

## Sprint (added to the running report as `sprint`)

Step and stride frequency; and, from a **true side view** only, stride length, speed, acceleration and phases
(drive, acceleration, top speed, deceleration, or steady speed) with trunk lean, knee drive, knee bend and hip
bounce in each. Lengths are torso lengths: no metres or m/s are reported: that needs camera calibration, and `--height` / `height=` is only recorded. "Top speed" is the
fastest stretch in the clip, not necessarily the athlete's maximum. A badly estimated camera movement or an
athlete running at an angle changes speed and stride length directly.

The same analysis serves 100, 200 and 400 m: it describes the part of the race that is filmed. The distance, split
times and race time cannot be read from the picture, and bends (200 and 400 m) spoil the side view. When a still,
folded set position is seen, `first_movement` gives its end as a time in the clip. **Starting reaction time is not
measured**: the start signal is not in the picture. With the signal's time in the same clip, subtract it (at 60 fps
one frame is 0.017 s; official timing is far finer).

## Posture cues

A few coaching rules of thumb (`analysis/cues.py`) are applied to the measurements, for athletics, Handball and the
Basketball defensive stance. They appear as `technique cue` findings and on each event as `cues`. **They are not
validated**: each says "possibly" and asks you to check the video. A measurement without a value raises no cue.

## Jumps and throws

Chosen with `--mode` / `mode=`: `long_jump`, `high_jump`, `javelin`, `discus`. Report under `report`, schema
`athletics-event-1`.

| mode | measured | not measured |
|---|---|---|
| long jump | approach speed, take-off knee and trunk angles, free-leg drive, hip direction, hip travel, flight time, landing knee | official distance, board, fouls |
| high jump | the same take-off values, hip rise, body shape at the highest point | bar height and clearance |
| javelin | estimated release, elbow and arm angles, trunk lean, lead-leg bend, run-up speed | the javelin: speed, angle, distance |
| discus | estimated release, arm and trunk angles, lead-leg bend, stance width | the discus, number of turns |

Requirements, so that other movements are not counted:

- **Jumps** need a run-up across the picture and a take-off: a burst of upward hip speed followed by a fast climb
  (at least 3.8 torso lengths a second over a quarter of a second).
  This keeps most running strides out, and can also miss a flat or weak jump. It is a speed, so **slow-motion
  footage is missed**. Running towards the camera can still pass as a jump. A landing that is seen must follow a free fall. Unless the athlete is followed
  through to the landing, the jump is `uncertain` and no flight measurement is given.
- **Javelin** needs a run-up and a hand released above the shoulder, moving forwards and upwards. A standing throw
  is not counted.
- **Discus** needs a long arm and shoulders that swap sides and back again. A standing throw is not counted.
- Javelin and discus are always `estimated`: the implement is not detected. One throw per athlete is reported.

**None of the sprint, jump or throw analyses is validated.** The chosen mode is taken on trust. On unseen footage
(2026-12-29) one of three long jumps and the one discus throw were found, and barrier clearances in a steeplechase
were still reported as jumps. High jump take-offs have been found, but never with a complete flight.
