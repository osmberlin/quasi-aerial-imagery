"""reference_field.py and --reference-field: a synthetic street whose raster was bent by a known smooth displacement."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import align_models as am  # noqa: E402
import reference_field as rf  # noqa: E402
from common.moves import ModelMove  # noqa: E402

X0, Y0, GSD, CRS = 400000.0, 5275000.0, 0.05, "EPSG:25832"
LENGTH, WIDTH = 330, 30


def truth(xy):
    """Displacement that the raster needs: 0.2 m at one end, 1.6 m at the other."""
    s = (np.asarray(xy, float)[..., 0] - X0) / LENGTH
    return np.stack([-0.2 - 1.1 * s, 0.1 + 0.8 * s ** 2], -1)


def write(path, a, t):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0], dtype="uint8",
                       crs=CRS, transform=t, tiled=True, compress="deflate") as d:
        d.write(a)


@pytest.fixture(scope="module")
def section(tmp_path_factory):
    sec, rng = tmp_path_factory.mktemp("S1"), np.random.default_rng(3)
    # the true ground at 5 cm: slabs and patches of different tone, no road markings
    w, h, pad = int(LENGTH / GSD), int(WIDTH / GSD), int(20 / GSD)
    img = np.full((3, h + 2 * pad, w + 2 * pad), 120, np.float32)
    for _ in range(1500):
        c, r, a, b = rng.integers(0, w + 2 * pad), rng.integers(0, h + 2 * pad), *rng.integers(20, 90, 2)
        img[:, r:r + b, c:c + a] = 120 + rng.normal(0, 14) + rng.normal(0, 4, (3, 1, 1))
    t = Affine(GSD, 0, X0 - 20, 0, -GSD, Y0 + WIDTH + 20)
    ref = np.stack([cv2.resize(v, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for v in img])
    ref = 255 * (ref / 255) ** 0.8 + rng.normal(0, 3, ref.shape)  # another light
    write(sec / "ref/dop20.tif", np.clip(ref, 1, 255).astype(np.uint8), t * Affine.scale(4))
    # the raster shows at x what lies at x + truth(x)
    tm = Affine(GSD, 0, X0, 0, -GSD, Y0 + WIDTH)
    cc, rr = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x, y = tm * (cc, rr)
    d = truth(np.stack([x, y], -1))
    u, v = ~t * (x + d[..., 0], y + d[..., 1])
    a = np.stack([cv2.remap(b, (u - 0.5).astype(np.float32), (v - 0.5).astype(np.float32), cv2.INTER_LINEAR) for b in img])
    a = np.clip(a + rng.normal(0, 3, a.shape), 0, 255).astype(np.uint8)
    dot = Affine.translation(*(~tm * (X0 + 200.0, Y0 + 12.0)))  # one black square to find again
    c, r = round(dot.c), round(dot.f)
    a[:, r - 6:r + 6, c - 6:c + 6] = 0
    g = sec / "models/m0/ground"
    write(g / "ground_twoband.tif", np.concatenate([a, np.full((1, h, w), 255, np.uint8)]), tm)
    write(g / "ground_nearest.labels.tif", np.ones((1, h, w), np.uint8), tm)
    ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    ring = [list(ll.transform(X0 + 200 + i, Y0 + 12 + j)) for i, j in ((0, 0), (4, 0), (4, 2), (0, 0))]
    (g / "cars.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    return sec


def run(sec, out, *extra):
    subprocess.run([sys.executable, str(Path(am.__file__)), "--models", str(sec / "models/m0"), "--reference",
                    str(sec / "ref/dop20.tif"), "--out", str(out), *extra], check=True, capture_output=True, text=True)
    return json.loads((out / "shifts.json").read_text())


@pytest.mark.parametrize("method", ["shift", "similarity"])
def test_field_is_recovered_and_applied_alike(section, tmp_path, method):
    rep = run(section, tmp_path, "--reference-field", "--method", method)
    m, g = rep["models"][0], rep["reference_field"][0]
    assert g["source"] == "reference" and g["good_share"] > 0.9 and g["max_gradient"] <= 0.01 and m["field_good"] > 0.9
    move = ModelMove.from_entry(m)
    p = np.array([(X0 + x, Y0 + y) for x in range(10, LENGTH - 9, 20) for y in (6, 15, 24)])
    e = np.linalg.norm(move(p) - p - truth(p), axis=1)
    assert np.median(e) < 0.08 and e.max() < 0.2
    # raster: the black square lies where the placement puts its centre
    want = move((X0 + 200.0, Y0 + 12.0))
    with rasterio.open(tmp_path / "m0.tif") as d:
        a = d.read()
        black = np.argwhere((a[:3].max(0) < 40) & (a[3] > 0)).mean(0) + 0.5
        assert np.linalg.norm(np.array(d.transform * black[::-1]) - want) < 0.02
        assert abs(d.transform.c / GSD - round(d.transform.c / GSD)) < 1e-4
    # cars
    q = json.loads((tmp_path / "cars.geojson").read_text())["features"][0]["geometry"]["coordinates"][0][0]
    assert np.linalg.norm(np.array(Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(*q)) - want) < 0.005


def test_without_the_option_nothing_changes(section, tmp_path):
    rep = run(section, tmp_path, "--no-apply")
    assert "reference_field" not in rep and not any("field" in k for k in rep["models"][0])


def test_wrong_reference_is_not_trusted(section):
    """The reference 15 m off: no place may count as good."""
    class Off:
        def __init__(self, r):
            self.r, self.transform = r, Affine.translation(15, 12) * r.transform

        def read(self, *a, **k):
            return self.r.read(*a, **k)
    g = section / "models/m0/ground"
    with rasterio.open(g / "ground_twoband.tif") as s, rasterio.open(g / "ground_nearest.labels.tif") as l, \
            rasterio.open(section / "ref/dop20.tif") as r:
        tiles, maps = rf.tile_maps(s, l, Off(r), Affine.identity())
    out, = rf.estimate([{"places": rf.Places(tiles, maps), "moved": np.zeros(2), "anchored": False}])
    assert out["source"] == "none" and out["field"] is None


def test_gradient_is_limited():
    """Two places that contradict each other by 3 m over 60 m do not bend the image by more than 1 %."""
    xy = np.array([[x, 0.0] for x in range(0, 200, 24)])
    d = np.where(xy[:, :1] < 100, 0.0, 3.0) * [1.0, 0.0]
    assert rf.gradient(rf.limited(xy, d, np.full(len(xy), 0.1)), xy) <= rf.MAX_GRADIENT
