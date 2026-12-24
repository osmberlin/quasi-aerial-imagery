"""segment_frames.py without the network: views and mapping, frame selection, resume and settings check."""

import json
import sys

import cv2
import numpy as np
import pytest

import segment_frames as sf

ELEV = (0.5 - (np.arange(512) + 0.5) / 512) * 180


def lookup(preset, erp_width=1024):
    p = sf.PRESETS[preset]
    views = sf.build_views(1024, 512, p["yaws"], p["pitch"], p["fov"], p["view"])
    return views, sf.erp_lookup(views, p["view"], erp_width)


@pytest.mark.parametrize("preset", list(sf.PRESETS))
def test_views_cover_the_render_region(preset):
    # the renderer uses the ground from about -9 deg down; all presets leave the nadir open
    _, (best, _, _) = lookup(preset)
    assert (best[(ELEV < 5) & (ELEV > -71)] >= 0).all()


@pytest.mark.parametrize("label_size", [768, 384])
def test_labels_return_to_where_they_came_from(label_size):
    # paint a label pattern on the ERP, cut the views, map them back
    p = sf.PRESETS["baseline"]
    views, look = lookup("baseline")
    erp = np.zeros((512, 1024), np.uint8)
    erp[300:340, 200:260] = 7
    erp[256:400, 1000:] = 9  # touches the seam
    crops = np.stack([cv2.remap(erp, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) for mx, my, _, _ in views])
    step = p["view"] // label_size
    back = sf.to_erp(crops[:, ::step, ::step], look, p["view"])
    covered = look[0] >= 0
    assert (back[~covered] == 255).all()
    assert (back[covered] == erp[covered]).mean() > 0.99
    assert (back[305:335, 205:255] == 7).all() and (back[262:395, 1005:1018] == 9).all()


def test_prefetch_keeps_order_and_reports_errors():
    assert list(sf.prefetch(range(5), lambda k: k * k)) == [(k, k * k) for k in range(5)]
    assert list(sf.prefetch([], lambda k: k)) == []
    with pytest.raises(ZeroDivisionError):
        list(sf.prefetch([1, 0], lambda k: 1 / k))


def make_frames(folder, n=4):
    folder.mkdir()
    for k in range(n):
        cv2.imwrite(str(folder / f"f{k}.jpg"), np.full((128, 256, 3), 40 * k, np.uint8))
    return folder


def test_names_file(tmp_path):
    frames = make_frames(tmp_path / "frames")
    names = tmp_path / "names.txt"
    names.write_text("f2.jpg\n\nf0.jpg\n")
    assert [p.name for p in sf.select_frames(frames, None, names, 0)] == ["f0.jpg", "f2.jpg"]
    assert [p.name for p in sf.select_frames(frames, None, names, 1)] == ["f0.jpg"]
    names.write_text("")
    assert sf.select_frames(frames, None, names, 0) == []
    names.write_text("f9.jpg\n")
    with pytest.raises(SystemExit, match="f9.jpg"):
        sf.select_frames(frames, None, names, 0)


class FakeSegmenter:
    """Labels every view with 13 (road) and counts the frames it was asked for."""

    calls = 0
    names = {13: "Road"}

    def __init__(self, *args):
        self.size = args[4]

    def __call__(self, crops):
        type(self).calls += 1
        return np.full((len(crops), self.size, self.size), 13, np.uint8)


def run(monkeypatch, *argv):
    monkeypatch.setattr(sf, "Segmenter", FakeSegmenter)
    monkeypatch.setattr(sys, "argv", ["segment_frames.py", *map(str, argv), "--erp-width", "256"])
    FakeSegmenter.calls = 0
    assert sf.main() == 0
    return FakeSegmenter.calls


def test_resume_and_settings(tmp_path, monkeypatch):
    frames, out = make_frames(tmp_path / "frames"), tmp_path / "labels"
    assert run(monkeypatch, frames, out, "--limit", 2) == 2
    assert run(monkeypatch, frames, out) == 2  # only the two missing frames
    assert run(monkeypatch, frames, out) == 0
    assert run(monkeypatch, frames, out, "--batch", 1) == 0  # the batch size does not change the result
    assert sorted(p.name for p in out.glob("*.png")) == [f"f{k}.png" for k in range(4)]
    assert json.loads((out / "labels.json").read_text()) == {"13": "Road"}
    with pytest.raises(SystemExit, match="pitch: .* -> 70.0"):
        run(monkeypatch, frames, out, "--pitch", 70)


def test_folder_from_before_segment_json(tmp_path, monkeypatch):
    frames, out = make_frames(tmp_path / "frames"), tmp_path / "labels"
    out.mkdir()
    cv2.imwrite(str(out / "f0.png"), np.zeros((128, 256), np.uint8))
    with pytest.raises(SystemExit, match="--preset baseline"):
        run(monkeypatch, frames, out)
    assert run(monkeypatch, frames, out, "--preset", "baseline") == 3
    assert json.loads((out / "segment.json").read_text())["dtype"] == "fp32"
