"""render_ground_ortho.py --camera-heights: two cameras at different heights above one flat ground."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_ground_ortho as rg

W, H, N, TALL, LOW = 1024, 512, 10, 2.0, 1.6
CONV = next(k for k in rg.ERP_CONVENTIONS if k.startswith("x-right_y-down"))
ROT = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # x right = east, y down = -up, z forward = north


def street(tmp_path, ground=lambda x: 0 * x):
    """Photos of a random ground z = ground(x); camera 77 rides at TALL, camera 88 at LOW, in turn and 3 m apart."""
    rng = np.random.default_rng(5)
    txt, frames = tmp_path / "model/txt", tmp_path / "frames"
    txt.mkdir(parents=True), frames.mkdir()
    tex = cv2.GaussianBlur(rng.integers(0, 255, (600, 1200), np.uint8), (0, 0), 3)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
    # ray of every pixel, by inverting rg.project numerically: project a dense sphere and take the nearest direction
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 2 * W, endpoint=False), np.linspace(-np.pi / 2, 0, H))
    rays = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).reshape(-1, 3)
    u, v = rg.project(CONV, rays @ ROT.T, W, H)
    pix = (np.clip(v.round().astype(int), 0, H - 1), u.round().astype(int) % W)
    ray = np.zeros((H, W, 3)); ray[pix] = rays
    pts = np.c_[rng.uniform(-3, 30, 800), rng.uniform(-3, 3, 800)]
    pts = np.c_[pts, ground(pts[:, 0])]
    lines = []
    for i in range(N):
        x = 3.0 * i
        c = np.array([x, 0.2 * (i % 3), ground(np.array(x)) + (TALL if i % 2 else LOW)])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -c[2] / ray[..., 2]
            for _ in range(20):  # ray meets the ground; converges for gentle slopes
                t = (ground(c[0] + t * ray[..., 0]) - c[2]) / ray[..., 2]
        gx, gy = c[0] + t * ray[..., 0], c[1] + t * ray[..., 1]
        hit = np.isfinite(t) & (t > 0) & (t < 25)
        img = cv2.remap(tex, np.where(hit, (gx + 12) / 0.045, -1).astype(np.float32), np.where(hit, (gy + 12) / 0.045, -1).astype(np.float32),
                        cv2.INTER_LINEAR)
        name = f"{77 if i % 2 else 88}_{i:02d}.jpg"
        cv2.imwrite(str(frames / name), cv2.merge([img] * 3), [cv2.IMWRITE_JPEG_QUALITY, 98])
        tr = -ROT @ c
        u, v = rg.project(CONV, pts @ ROT.T + tr, W, H)
        lines += [f"{i + 1} 0.7071067811865476 0.7071067811865476 0 0 {tr[0]} {tr[1]} {tr[2]} 1 {name}",
                  " ".join(f"{a} {b} {k + 1}" for k, (a, b) in enumerate(zip(u, v)))]
    (txt / "images.txt").write_text("\n".join(lines) + "\n")
    (txt / "cameras.txt").write_text(f"1 EQUIRECTANGULAR {W} {H} {W} {H}\n")
    (txt / "points3D.txt").write_text("".join(f"{k + 1} {p[0]} {p[1]} {p[2]} 0 0 0 0\n" for k, p in enumerate(pts)))
    return ["--model", str(tmp_path / "model"), "--images", str(frames), "--no-gps", "--level", "model", "--camera-height", str(TALL),
            "--gsd", "0.05", "--strip", "5", "--max-range", "5"]


def export(base, folder, *extra):
    assert rg.render([*base, *extra, "--export-patches", str(folder), "--output", str(folder.parent / "u.tif")]) == 0
    index = rg.read_patch_index(folder)
    return index, {n: np.load(folder / f"{Path(n).stem}.npz") for n in index["frames"]}


def agreement(index, data):
    """Median correlation of neighbouring photos on the cells both show."""
    out, names = [], sorted(index["frames"], key=lambda n: n[3:])  # along the street: 88, 77, 88 ...
    for a, b in zip(names, names[1:]):
        full = []
        for n in (a, b):
            e, z = index["frames"][n], data[n]
            g, ok = np.zeros((index["h"], index["w"])), np.zeros((index["h"], index["w"]), bool)
            sl = (slice(e["y0"], e["y0"] + e["h"]), slice(e["x0"], e["x0"] + e["w"]))
            g[sl], ok[sl] = z["patch"][..., 0], z["ok"]
            full.append((g, ok))
        m = full[0][1] & full[1][1]
        out.append(np.corrcoef(full[0][0][m], full[1][0][m])[0, 1])
    return float(np.median(out))


@pytest.mark.parametrize("slope", [0.0, 0.08])
def test_photos_of_both_cameras_agree_with_their_own_heights(tmp_path, monkeypatch, slope):
    if slope:  # without GPS the scale comes from the points, which only works on level ground
        monkeypatch.setattr(rg, "camera_height_in_model_units", lambda *a: (TALL, {"median_frame_step_model": 3.0}))
    base = street(tmp_path, lambda x: slope * x)
    with_heights = agreement(*export(base, tmp_path / "own", "--camera-heights", f"88={LOW}"))
    without = agreement(*export(base, tmp_path / "one"))
    assert with_heights > 0.85 and without < 0.5


def test_heights_are_recorded_checked_and_neutral_when_equal(tmp_path):
    base = street(tmp_path)
    index, data = export(base, tmp_path / "own", "--camera-heights", f"88={LOW}")
    assert index["camera_heights"] == {"default": TALL, "88": LOW}
    plain, one = export(base, tmp_path / "one")
    _, same = export(base, tmp_path / "same", "--camera-heights", f"77={TALL},88={TALL}")
    assert "camera_heights" not in plain
    assert all(np.array_equal(one[n][k], same[n][k]) for n in one for k in one[n].files)
    ok = ["--patches", str(tmp_path / "own"), "--camera-heights", f"88={LOW}", "--output", str(tmp_path / "x.tif")]
    assert rg.render([*base, *ok]) == 0
    assert json.loads((tmp_path / "x.json").read_text())["camera_heights_m"] == {"default": TALL, "88": LOW}
    for bad in ([], ["--camera-heights", "88=1.7"]):
        with pytest.raises(SystemExit, match="--camera-heights"):
            rg.render([*base, "--patches", str(tmp_path / "own"), *bad, "--output", str(tmp_path / "y.tif")])


def test_tile_from_patches_equals_direct_render(tmp_path):
    import rasterio
    base = [*street(tmp_path, lambda x: 0.05 * x), "--camera-heights", f"88={LOW}"]
    export(base, tmp_path / "p")
    out = []
    for name, extra in (("direct", []), ("patches", ["--patches", str(tmp_path / "p")])):
        f = tmp_path / f"{name}.tif"
        assert rg.render([*base, *extra, "--no-disagreement", "--output", str(f)]) == 0
        out.append(rasterio.open(f).read())
    assert out[0].any() and np.array_equal(*out)


def test_dem_functions_take_one_height_per_camera():
    dem_h = lambda xy: 100 + 0.1 * xy[..., 0] + 2 * np.sin(xy[..., 1] / 9)
    east, north = np.arange(0, 121.0), np.arange(0, 121.0)
    ee, nn = np.meshgrid(east, north)
    xy = np.random.default_rng(0).uniform(20, 100, (60, 2))
    heights = np.random.default_rng(1).uniform(1.4, 2.6, 60)
    dem = rg.Dem(dem_h(np.stack([ee, nn], -1))[::-1], -0.5, 120.5, 1.0, 1.0)
    centres = np.c_[xy, dem_h(xy) + heights - 100]
    lev = rg.level_to_dem(centres, xy, dem, heights, fit_tilt=False)
    assert np.nanmax(np.abs(lev["residual"])) < 0.02 and abs(lev["offset"] - 100) < 0.02
    spread = lambda h: rg.dem_spread(dem, xy, centres[:, 2], h, np.zeros((1, 2)), np.arange(60) > 4, False)[0]
    assert spread(heights) < 0.01 < 0.1 < spread(TALL)


@pytest.mark.parametrize("text", ["8979", "8979=x", "=2", "8979=-1", "8979=1,8979=2", "8979=nan"])
def test_bad_values_are_refused(text):
    with pytest.raises(Exception, match="CAMERA=METRES"):
        rg.parse_camera_heights(text)
    assert rg.parse_camera_heights("8979=1.805, 6340=1.95") == {"8979": 1.805, "6340": 1.95} and rg.parse_camera_heights("") == {}
    assert rg.camera_of("8979_GS_1.jpg") == "8979" and rg.camera_of("f1.jpg") == ""
