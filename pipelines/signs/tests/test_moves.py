"""The placement of a model on the aligned mosaic: one meaning in align_models.py and in the sign scripts."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PIPE), str(PIPE / "signs")]
from common.moves import ModelMove  # noqa: E402
from v2 import crossmodel as xm  # noqa: E402
from v2.poses import Model  # noqa: E402

XY = np.array([[10.0, 5.0], [80.0, -20.0], [-30.0, 60.0]])
ENTRY = {"name": "m1", "shift": [0.4, -0.2], "transform": {"centre": [20.0, 10.0], "shift": [0.4, -0.2], "rotation_deg": 1.5, "scale": 1.02}}


def test_shift_only_is_exact_and_inverse_undoes():
    m = ModelMove.from_entry({"shift": [0.4, -0.2]})
    assert m.rigid and np.array_equal(m(XY), XY + [0.4, -0.2])
    t = ModelMove.from_entry(ENTRY)
    assert not t.rigid and np.allclose(t.inverse(t(XY)), XY)
    assert ModelMove.from_entry({}).rigid


def test_same_placement_as_align_models():
    spec = importlib.util.spec_from_file_location("align_models", PIPE / "5-export/align_models.py")
    am = importlib.util.module_from_spec(spec); spec.loader.exec_module(am)
    move = am.Move((20.0, 10.0), (0.4, -0.2), r=0.026, s=0.02)
    t = ModelMove.from_entry(json.loads(json.dumps({"transform": move.report()})))
    assert np.abs(t(XY) - move(XY)).max() < 1e-3


def test_adjustment_counts_a_placement_that_is_already_in_the_positions():
    """A scale that is already applied is pulled back towards the GPS fit like a new one, not taken as given."""
    raw = np.column_stack([np.arange(12) * 5.0, np.zeros(12), np.zeros(12)])
    move = ModelMove((0.0, 0.0), raw[:, :2].mean(0), 0.0, 1.03)
    cen = raw.copy(); cen[:, :2] = move(raw[:, :2])
    m = Model("S", "m0", [f"f{i}" for i in range(12)], cen, np.repeat(np.eye(3)[None], 12, 0), np.zeros(2), 0, 1.0,
              gps=raw[:, :2], times=np.arange(12.0), move0=move)
    adj, _ = xm.solve_shifts([m], [], np.zeros(2))
    assert np.abs(adj.move(0, cen) - raw[:, :2]).max() < 0.05
