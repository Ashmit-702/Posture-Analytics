"""Basketball shooting and running results on the recorded clips must not change by accident."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    sys.path.insert(0, str(p))

import pytest

from snapshot_regression import SNAPSHOT, basketball, running
from validate_basketball import DATA, load_clip

EXPECTED = json.loads(SNAPSHOT.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_results_are_unchanged(name):
    clip = load_clip(DATA / f"{name}.npz")
    assert json.loads(json.dumps(basketball(clip))) == EXPECTED[name]["basketball"]
    assert json.loads(json.dumps(running(clip))) == EXPECTED[name]["running"]
