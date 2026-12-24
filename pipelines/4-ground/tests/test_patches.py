"""render_ground_ortho.py: tiles rendered from exported patches equal a direct render (synthetic street, no photos)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_ground_ortho as rg

W, H, N = 512, 256, 8


def scene(tmp_path):
    """N level cameras 4 m apart in local metres, random texture, labels road with one vehicle column."""
    rng = np.random.default_rng(1)
    txt, frames, labels = tmp_path / "model/txt", tmp_path / "frames", tmp_path / "labels"
    for d in (txt, frames, labels):
        d.mkdir(parents=True)
    pts = np.c_[rng.uniform(-6, 34, 400), rng.uniform(-6, 6, 400), np.zeros(400)]
    # camera: x right = east, y down = -up, z forward = north
    rot = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    lines = []
    for i in range(N):
        c = np.array([4.0 * i, 0.3 * (i % 3), 2.0])
        t = -rot @ c
        u, v = rg.project(next(iter(k for k in rg.ERP_CONVENTIONS if k.startswith("x-right_y-down"))), pts @ rot.T + t, W, H)
        lines += [f"{i + 1} 0.7071067811865476 0.7071067811865476 0 0 {t[0]} {t[1]} {t[2]} 1 f{i}.jpg",
                  " ".join(f"{a} {b} {k + 1}" for k, (a, b) in enumerate(zip(u, v)))]
        cv2.imwrite(str(frames / f"f{i}.jpg"), cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), np.uint8), (0, 0), 2))
        lab = np.full((H // 2, W // 2), 13, np.uint8)
        lab[:, 40:60] = 55
        cv2.imwrite(str(labels / f"f{i}.png"), lab)
    (labels / "labels.json").write_text(json.dumps({"13": "Road", "55": "Car"}))
    (txt / "images.txt").write_text("\n".join(lines) + "\n")
    (txt / "cameras.txt").write_text(f"1 EQUIRECTANGULAR {W} {H} {W} {H}\n")
    (txt / "points3D.txt").write_text("".join(f"{k + 1} {p[0]} {p[1]} {p[2]} 0 0 0 0\n" for k, p in enumerate(pts)))
    return ["--model", str(tmp_path / "model"), "--images", str(frames), "--labels", str(labels), "--no-gps", "--camera-height", "2",
            "--gsd", "0.05", "--strip", "5", "--max-range", "8", "--wall-range", "6", "--max-reproj", "50"]


def test_tile_from_patches_equals_direct_render(tmp_path):
    base = scene(tmp_path)
    for k in (1, 2, 3):
        assert rg.render([*base, "--exclude-groups", "vehicle", "person", "--export-patches", str(tmp_path / "p"),
                          "--export-part", f"{k}/3", "--output", str(tmp_path / "u.tif")]) == 0
    assert list(rg.read_patch_index(tmp_path / "p")["frames"]) == [f"f{i}.jpg" for i in range(N)]
    for rules in ([], ["--exclude-groups", "vehicle", "person"]):  # the export excluded vehicles; other rules must work too
        out = []
        for name, extra in (("direct", []), ("patches", ["--patches", str(tmp_path / "p")])):
            f = tmp_path / f"{name}{len(rules)}.tif"
            assert rg.render([*base, *rules, *extra, "--gain-compensation", "local", "--median-k", "5", "--write-source",
                              "--no-disagreement", "--output", str(f)]) == 0
            out.append([rasterio.open(g).read() for g in (f, f.with_suffix(".source.tif"), f.with_suffix(".labels.tif"))])
        for a, b in zip(*out):
            assert a.any() and np.array_equal(a, b)


def test_patches_with_other_offsets_are_refused(tmp_path):
    import pytest
    base = scene(tmp_path)
    rg.render([*base, "--export-patches", str(tmp_path / "p"), "--output", str(tmp_path / "u.tif")])
    (tmp_path / "o.json").write_text('{"f0.jpg": [0.1, 0.0]}')
    with pytest.raises(SystemExit, match="frame-offsets"):
        rg.render([*base, "--patches", str(tmp_path / "p"), "--frame-offsets", str(tmp_path / "o.json"), "--output", str(tmp_path / "x.tif")])
