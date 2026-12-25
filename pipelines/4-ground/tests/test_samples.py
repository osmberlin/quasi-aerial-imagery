"""render_ground_ortho.py --samples: mean of several points per cell, without mixing masked pixels or vehicles."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_ground_ortho as rg
from test_patches import H, W, scene


def test_mean_equals_projected_points_and_crosses_the_image_border():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (400, 800, 3), np.uint8), (0, 0), 1.5)
    img = np.roll(img, 7, 1)
    yy, xx = np.mgrid[:40, :60].astype(np.float32)
    at = lambda x, y: (780 + 2.0 * x + 0.5 * y, 100 + 3.0 * y - 0.25 * x)  # source pixel of ground position x, y (cells)
    mu, mv = at(xx, yy)
    centre = cv2.remap(img, mu % 800, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    got = rg.cell_mean(img, centre, (mu % 800).astype(np.float32), mv, 3, lambda u, v: np.ones(u.shape, bool))
    want = np.mean([cv2.remap(img, (at(xx + a, yy + b)[0] % 800).astype(np.float32), at(xx + a, yy + b)[1].astype(np.float32), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_WRAP).astype(float) for a in (-1 / 3, 0, 1 / 3) for b in (-1 / 3, 0, 1 / 3)], 0)
    assert np.abs(got - want).max() <= 1 and np.abs(got.astype(int) - centre).max() > 10


def test_points_that_are_not_usable_are_left_out():
    img = np.full((100, 200, 3), 50, np.uint8)
    img[:, 100:] = 250  # e.g. the rig
    mv, mu = np.mgrid[10:20, 90:110].astype(np.float32)
    centre = cv2.remap(img, mu, mv, cv2.INTER_LINEAR)
    left = lambda u, v: u < 99
    got = rg.cell_mean(img, centre, mu, mv, 4, left)
    assert (got[:, :9] == 50).all() and np.array_equal(got[:, 11:], centre[:, 11:])


def test_option_keeps_ok_and_labels_and_is_checked_with_patches(tmp_path):
    base = scene(tmp_path)
    load = lambda d: np.load(tmp_path / d / "f3.npz")
    for d, extra in (("none", []), ("one", ["--samples", "1"]), ("three", ["--samples", "3"])):
        assert rg.render([*base, *extra, "--export-patches", str(tmp_path / d), "--output", str(tmp_path / "u.tif")]) == 0
    a, b, c = load("none"), load("one"), load("three")
    assert all(np.array_equal(a[k], b[k]) for k in a) and (tmp_path / "none/index.json").read_text() == (tmp_path / "one/index.json").read_text()
    assert all(np.array_equal(a[k], c[k]) for k in ("ok", "ok_all", "raw", "d")) and not np.array_equal(a["patch"], c["patch"])
    with pytest.raises(SystemExit, match="--samples"):
        rg.render([*base, "--patches", str(tmp_path / "three"), "--output", str(tmp_path / "x.tif")])


def test_vehicle_pixels_do_not_leak_into_the_ground(tmp_path):
    base = scene(tmp_path)
    for i in range(8):  # vehicle columns 80-119 of the photo (label columns 40-59) are white, the rest black
        img = np.zeros((H, W, 3), np.uint8)
        img[:, 79:121] = 255  # one pixel more on each side: linear interpolation at the label border
        cv2.imwrite(str(tmp_path / "frames" / f"f{i}.png"), img)
        (tmp_path / "frames" / f"f{i}.png").rename(tmp_path / "frames" / f"f{i}.jpg")  # lossless
    out = {}
    for n in (1, 3):
        rg.render([*base, "--samples", str(n), "--export-patches", str(tmp_path / f"s{n}"), "--output", str(tmp_path / "u.tif")])
        with np.load(tmp_path / f"s{n}/f3.npz") as z:
            car = z["raw"] == 55
            out[n] = z["patch"][z["ok_all"] & car].min(), (z["patch"][z["ok_all"] & ~car] > 128).mean()
    assert out[3][0] >= 200 and out[3][1] <= out[1][1] + 0.005
