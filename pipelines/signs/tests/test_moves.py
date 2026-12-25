"""The placement of a model on the aligned mosaic: one meaning in align_models.py and in the sign scripts."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PIPE), str(PIPE / "signs")]
from common.moves import Field, ModelMove  # noqa: E402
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


def field():
    xx, yy = np.meshgrid(np.arange(6) * 20.0, np.arange(7) * 20.0)
    return {"origin": [-40.0, -40.0], "step": 20.0, "dx": (0.008 * xx).tolist(), "dy": (1.0 - 0.006 * xx + 0.003 * yy).tolist()}


def test_field_comes_after_the_transform_and_inverse_undoes():
    t, f = ModelMove.from_entry(ENTRY), ModelMove.from_entry({**ENTRY, "field": {**field(), "good": [[1]]}})
    y = t(XY)
    want = y + np.column_stack([0.008 * (y[:, 0] + 40), 1.0 - 0.006 * (y[:, 0] + 40) + 0.003 * (y[:, 1] + 40)])
    inside = ((y > -40) & (y < [60, 80])).all(1)
    assert inside.any() and np.allclose(f(XY)[inside], want[inside]) and not f.rigid
    many = np.random.default_rng(0).uniform(-150, 150, (500, 2))   # also outside the grid
    assert np.abs(f.inverse(f(many)) - many).max() < 1e-4
    assert np.allclose(f(XY[0]), f(XY)[0]) and np.allclose(f.inverse(XY[0]), f.inverse(XY)[0])   # one point like many


def test_field_turns_directions():
    f = ModelMove.from_entry({**ENTRY, "field": field()})
    at = np.array([5.0, 3.0])
    a, b = f(at + [0.5, 0]) - f(at - [0.5, 0]), f(at + [0, 0.5]) - f(at - [0, 0.5])
    mean = (np.arctan2(a[1], a[0]) + np.arctan2(-b[0], b[1])) / 2
    turn = f.turn(at)
    assert abs(np.arctan2(turn[1, 0], turn[0, 0]) - mean) < 2e-4 and f.turn(XY).shape == (3, 2, 2)
    assert ModelMove.from_entry(ENTRY).turn(XY) is not None and ModelMove.from_entry(ENTRY).turn(XY).shape == (2, 2)


def test_zero_field_changes_nothing():
    z = {**field(), "dx": [[0.0] * 6] * 7, "dy": [[0.0] * 6] * 7}
    assert np.array_equal(ModelMove.from_entry({**ENTRY, "field": z})(XY), ModelMove.from_entry(ENTRY)(XY))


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
