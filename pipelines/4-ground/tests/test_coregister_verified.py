"""coregister_frames.py --method verified: known errors of synthetic cameras are found, unrelated photos stay."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coregister_frames
import coregister_verified as cv_
import render_ground_ortho as rg
from test_patches import scene

GSD, N = 0.05, 8


def patches(folder, params, unrelated=(), names=None, far=()):
    """Patches of photos 5 m apart over one random ground; photo i shows cell p where the ground is at p - s_i(p).
    far: photos moved away from the others, so they have no pairs."""
    n = len(params)
    names = names or [f"f{i}.jpg" for i in range(n)]
    rng = np.random.default_rng(0)
    size = (400, 300 + 100 * n)
    ground = lambda: cv2.GaussianBlur(rng.normal(0, 1, size).astype(np.float32), (0, 0), 2) * 300 + 120
    world, cams = ground(), np.array([[10 + 5.0 * i, 10 + 0.4 * (i % 2)] for i in range(n)])
    folder.mkdir()
    index = {"gsd": GSD, "e0": 0.0, "n1": 20.0, "w": size[1], "h": size[0], "frames": {}, "offsets": {}}
    for i, c in enumerate(cams):
        x0, y0, side = int(c[0] / GSD) - 160, int((20 - c[1]) / GSD) - 160, 321
        ee, nn = np.meshgrid((np.arange(x0, x0 + side) + 0.5) * GSD, 20 - (np.arange(y0, y0 + side) + 0.5) * GSD)
        rel = np.stack([ee.ravel(), nn.ravel()], 1) - c
        s = cv_.basis(rel) @ params[i]
        src = world if i not in unrelated else ground()
        mx, my = (ee.ravel() - s[:, 0]) / GSD - 0.5, (20 - nn.ravel() + s[:, 1]) / GSD - 0.5
        im = cv2.remap(src, mx.reshape(side, side).astype(np.float32), my.reshape(side, side).astype(np.float32), cv2.INTER_LINEAR)
        im = im + rng.normal(0, 4, im.shape)
        d = np.hypot(*rel.T).reshape(side, side)
        np.savez(folder / f"{Path(names[i]).stem}.npz", patch=np.repeat(np.clip(im, 0, 255).astype(np.uint8)[..., None], 3, 2),
                 ok=(d > 1.2) & (d < 8), d=np.clip(d * 10, 0, 255).astype(np.uint8))
        away = 2000 if i in far else 0
        index["frames"][names[i]] = {"y0": y0 + away, "x0": x0, "h": side, "w": side, "cam": [float(c[0]), float(c[1]) - away * GSD],
                                     "mask": "none"}
    (folder / "index.json").write_text(json.dumps(index))
    return cams


def solve(tmp_path, monkeypatch, *extra):
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["x", "--method", "verified", *extra, str(tmp_path / "p"), str(out)])
    assert coregister_frames.main() == 0
    return json.loads(out.read_text()), json.loads(out.with_suffix(".info.json").read_text())


def move(offset, rel):
    """What the renderer adds to a cell at rel from the camera."""
    o = np.r_[offset, np.zeros(6 - len(offset))]
    return o[:2] + o[2] * np.array([-rel[1], rel[0]]) + o[3] * rel + rel * (rel @ o[4:])


def test_known_errors_are_found_and_unrelated_photo_stays(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    params = rng.normal(0, 1, (N, 6)) * [0.08, 0.08, 0.004, 0.015, 0.003, 0.003]
    cams = patches(tmp_path / "p", params, unrelated=(7,))
    off, info = solve(tmp_path, monkeypatch)
    assert off["f7.jpg"] == [0, 0] and info["photos_corrected"] == N - 1
    before, after = [], []
    for i in range(N - 2):  # step between neighbours in the middle between them
        rel = [(cams[i] + cams[i + 1]) / 2 - cams[j] for j in (i, i + 1)]
        true = [cv_.basis(r[None])[0] @ params[j] for r, j in zip(rel, (i, i + 1))]
        got = [move(off[f"f{j}.jpg"], r) for r, j in zip(rel, (i, i + 1))]
        before.append(np.hypot(*(true[1] - true[0])))
        after.append(np.hypot(*((true[1] - got[1]) - (true[0] - got[0]))))
    assert np.median(before) > 0.08 and max(after) < 0.03, (before, after)


def test_wrong_pairs_change_nothing(tmp_path, monkeypatch):
    patches(tmp_path / "p", np.zeros((N, 6)))
    off, info = solve(tmp_path, monkeypatch, "--control")
    assert info["photos_corrected"] <= 1 and info["photos_with_pairs"] == N


def test_photos_without_neighbour_stay(tmp_path, monkeypatch):
    patches(tmp_path / "p", np.zeros((N, 6)))
    f = tmp_path / "p/index.json"
    ix = json.loads(f.read_text())
    ix["frames"] = {"f0.jpg": ix["frames"]["f0.jpg"]}
    f.write_text(json.dumps(ix))
    off, info = solve(tmp_path, monkeypatch)
    assert off == {"f0.jpg": [0, 0]} and info["photos_corrected"] == 0


def test_common_scale_of_a_camera_reaches_all_its_photos(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    n = 27
    params = rng.normal(0, 1, (n, 6)) * [0.03, 0.03, 0.002, 0.004, 0.001, 0.001]
    params[:, 3] += 0.08
    names = [f"77_{i:02d}.jpg" for i in range(n)]
    patches(tmp_path / "p", params, names=names, unrelated=(5,), far=(26,))
    off, info = solve(tmp_path, monkeypatch, "--camera-height", "2.0")
    cam = info["cameras"]["77"]
    assert abs(cam["common_scale"] - 0.08) < 0.01 and abs(cam["height_m"] - 2.0 / 1.08) < 0.02
    assert off["77_26.jpg"] == off["77_05.jpg"] == [0, 0, 0, pytest.approx(cam["common_scale"], abs=1e-4), 0, 0]
    assert abs(np.median([v[3] for v in off.values()]) - 0.08) < 0.01
    off, info = solve(tmp_path, monkeypatch, "--no-camera-scale")
    assert info["cameras"]["77"]["common_scale"] == 0 and off["77_26.jpg"] == [0, 0]


def test_no_common_scale_without_a_height_error(tmp_path, monkeypatch):
    params = np.random.default_rng(4).normal(0, 1, (24, 6)) * [0.05, 0.05, 0.003, 0.01, 0.002, 0.002]
    patches(tmp_path / "p", params, names=[f"77_{i:02d}.jpg" for i in range(24)])
    off, info = solve(tmp_path, monkeypatch)
    assert abs(info["cameras"]["77"]["common_scale"]) < 0.01 and info["photos_corrected"] >= 22


def test_renderer_offsets_with_2_3_and_6_values(tmp_path):
    base = scene(tmp_path)

    def patch(name, offset):
        (tmp_path / f"{name}.json").write_text(json.dumps({"f3.jpg": offset}))
        assert rg.render([*base, "--export-patches", str(tmp_path / name), "--frame-offsets", str(tmp_path / f"{name}.json"),
                          "--output", str(tmp_path / "u.tif")]) == 0
        return np.load(tmp_path / name / "f3.npz")["patch"].astype(int)
    two, three, six0 = patch("a", [0.1, 0.05]), patch("b", [0.1, 0.05, 0.01]), patch("c", [0.1, 0.05, 0.01, 0, 0, 0])
    assert np.array_equal(three, six0) and not np.array_equal(two, three)
    assert np.array_equal(two, patch("d", [0.1, 0.05, 0, 0, 0, 0]))
    assert not np.array_equal(three, patch("e", [0.1, 0.05, 0.01, 0.02, 0, 0])) and not np.array_equal(three, patch("f", [0.1, 0.05, 0.01, 0, 0.002, 0]))
    with pytest.raises(SystemExit, match="2, 3 or 6"):
        patch("g", [0.1, 0.05, 0, 0])
