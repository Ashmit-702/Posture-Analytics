"""Analyse one clip: lock one person, track, annotate, and optionally review form.

Usage:
  python run_sample.py <src> <out_dir> [--device cuda] [--person auto|N] [--review]

  --person auto  lock the largest, most central person on first sight (default)
  --person N     lock the Nth person in that ranking (1 = top)
  --review       write review.json and correction frames (basketball form rules)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pipeline.analyse import analyse  # noqa: E402


def _person(value):
    return "auto" if value == "auto" else int(value)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out_dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--person", type=_person, default="auto")
    ap.add_argument("--review", action="store_true")
    a = ap.parse_args()
    res = analyse(a.src, a.out_dir, device=a.device, person=a.person, review=a.review, log=lambda m: print(m, flush=True))
    if res["review"]:
        r = res["review"]
        print(f"usable: {r['usable_frames']}/{r['total_frames']}  flagged: {r['flagged_frames']}")
        for it in r["issues"]:
            print(f"{it['title']}: {it['count']} frames")
    print("ALLDONE", flush=True)
