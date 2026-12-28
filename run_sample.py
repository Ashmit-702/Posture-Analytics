"""Analyse one clip.

Usage:
  python run_sample.py <src> <out_dir> [--device cuda] [--person auto|N] [--review]
                       [--arm auto|L|R] [--profile auto|jump_shot|free_throw|layup]

  --review       basketball: find the shooter and the shots, review the form, write review.json
                 --person auto  whoever clearly makes the shooting motion, otherwise nobody
                 --person N     person N as numbered in <out_dir>/frames/people.jpg
  --sport        basketball (same as --review), football (kicks and running) or athletics
  without both   athletics: follow one person and record joint angles
                 --person auto  the largest, most central person on first sight
                 --person N     the Nth person in that ranking (1 = top)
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
    ap.add_argument("--sport", choices=["basketball", "football", "athletics"])
    ap.add_argument("--arm", choices=["auto", "L", "R"], default="auto")
    ap.add_argument("--profile", choices=["auto", "jump_shot", "free_throw", "layup"], default="auto")
    a = ap.parse_args()
    res = analyse(a.src, a.out_dir, device=a.device, person=a.person, review=a.review, arm=a.arm, profile=a.profile,
                  sport=a.sport, log=lambda m: print(m, flush=True))
    if res["review"] and res["review"]["sport"] == "football":
        c = res["review"]["conclusion"]
        print(f"{c['rating']}: {c['text']}")
    elif res["review"]:
        r = res["review"]
        for it in r["issues"]:
            result = (f"possible issue in {it['count']} of {it['assessed_shots']} judged shots" if it["count"] else
                      f"no issue in {it['assessed_shots']} judged shots" if it["assessed_shots"] else
                      f"not assessed ({it['reason']})")
            print(f"{it['check']}: {result}")
        print(f"{r['conclusion']['rating']}: {r['conclusion']['text']}")
    print("ALLDONE", flush=True)
