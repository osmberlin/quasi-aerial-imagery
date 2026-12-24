"""render_ground_ortho.py: models whose Z axis is known to be vertical (marker file z_up.json or --level model)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_ground_ortho as rg
from test_patches import scene


def test_slopes_follow_the_street_and_stay_level_across_it():
    s = np.arange(0, 100, 4.0)
    a = rg.camera_slopes(np.c_[s, 0 * s], 0.1 * s)
    assert np.allclose(a[:, 0], 0.1, atol=0.012) and np.allclose(a[:, 1], 0)
    noise = np.random.default_rng(0).normal(0, 0.05, len(s))  # two passes 2 m apart with different heights
    xy, z = np.r_[np.c_[s, 0 * s], np.c_[s, 0 * s + 2]], np.r_[0.1 * s, 0.1 * s + 0.1 + noise]
    assert np.abs(rg.camera_slopes(xy, z)[:, 1]).max() < 0.05
    assert np.allclose(rg.camera_slopes(np.zeros((4, 2)), np.arange(4.0)), 0)  # a stop: all cameras in one place


def test_marker_and_option_keep_the_axis(tmp_path):
    images = {f"{i}": (np.eye(3), None, np.array([4.0 * i, 0, 0.4 * i]), None) for i in range(5)}
    assert not np.allclose(rg.level_rotation(images)[0], np.eye(3))
    assert np.array_equal(rg.level_rotation(images, known_up=True)[0], np.eye(3))
    base, model = scene(tmp_path), tmp_path / "model"
    assert not rg.has_known_up(model)
    out = {}
    for name, extra in (("auto", []), ("option", ["--level", "model"]), ("marker", [])):
        if name == "marker":
            (model / rg.Z_UP_MARKER).write_text("{}")
        assert rg.render([*base, *extra, "--no-disagreement", "--output", str(tmp_path / f"{name}.tif")]) == 0
        out[name] = json.loads((tmp_path / f"{name}.json").read_text())["levelling"]["method"]
    assert out["option"] == out["marker"] == "Z axis of the model" != out["auto"]
    a, b = (rasterio.open(tmp_path / f"{n}.tif").read() for n in ("option", "marker"))
    assert a.any() and np.array_equal(a, b)


@pytest.mark.parametrize("grade", [0.0, 0.1])
def test_ground_height_between_cameras_on_a_hill(grade):
    s = np.arange(0, 60, 4.0)
    xy, z = np.c_[s, 0 * s], grade * s
    cells = np.c_[np.linspace(8, 50, 300), np.full(300, 3.0)]
    d, k = rg.cKDTree(xy).query(cells, k=3)
    w = 1 / np.maximum(d, 0.05)
    rel = cells[:, None] - xy[k]
    h = z[k] + (rg.camera_slopes(xy, z)[k] * rel).sum(-1)
    assert np.abs((h * w).sum(1) / w.sum(1) - grade * cells[:, 0]).max() < 0.02
