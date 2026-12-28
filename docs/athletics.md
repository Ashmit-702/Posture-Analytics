# Athletics analysis

One person is followed and their knee, hip and trunk angles are written to `metrics.csv`. **Nothing is judged.**

- With `person=auto`, a person seen running is followed (the longest stretch wins). If nobody runs,
  the largest, most central person is followed, as before.
- With `person=N` the N-th most prominent person at first sight is followed.
- When the followed person runs, `review.json` (schema `athletics-1`, under `report` in the API) gives
  cadence, knee drive, swing knee bend, trunk lean and left/right differences.
- Otherwise there is no `review.json`; only the video and CSV.

Running is recognised from the feet taking turns being higher (`analysis/gait.py`), from the front, side or an
angle. Walking is slower (under 143 steps a minute) and is not counted. From the front only cadence is given;
the angles need a side or angled view. Cadence has not been checked against an independent measurement.
Jumps, throws, ground contact, flight time, stride length and speed are **not** measured.