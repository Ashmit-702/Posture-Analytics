# Archived: Football

Football was replaced by Handball as the third sport. Nothing in this folder is used, imported or
tested by the application. The files are copies of the implementation as it was at commit `72745a5`.

## Evaluation evidence (2026-12-28)

The detector at `72745a5` was scored on unseen clips:

- **0 of 4 labelled football kicks were found.**
- Without the optional ball model, many running or walking players were reported as "detected" kicks.
- With the ball model, no false "detected" kick appeared, but recall stayed 0/4.

So football kick detection was **not** validated. The clips of that evaluation have been inspected
and are no longer held out: any later work needs new unseen footage.

The labels are in `tests/data/heldout_labels.json` (copy of the file in `tests/data`). The evaluation
videos were openly licensed Wikimedia Commons files, listed there under `sources`, and were never
stored in this repository.

## To restore

Copy `analysis/` and `pipeline/` back, restore the `football` entries in `app/runner.py` and
`pipeline/analyse.py` and the result views of both web pages (all visible in git at `72745a5`).
