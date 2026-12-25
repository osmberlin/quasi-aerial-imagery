"""plate_masks.py and check_ortho_plates.py without the detector: what a continued run keeps, and what counts as one place."""
import argparse
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_ortho_plates as check  # noqa: E402
import plate_masks as pm  # noqa: E402

SETTINGS = {"threshold": 0.15, "pad": 0.35}


def test_a_folder_made_with_other_settings_is_refused(tmp_path):
    pm.claim_folder(tmp_path, SETTINGS)
    pm.claim_folder(tmp_path, SETTINGS)
    with pytest.raises(SystemExit, match="threshold: 0.15 -> 0.3"):
        pm.claim_folder(tmp_path, SETTINGS | {"threshold": 0.3})


def test_masks_of_unknown_settings_are_refused(tmp_path):
    (tmp_path / "a.jpg.png").touch()
    with pytest.raises(SystemExit, match="without settings.json"):
        pm.claim_folder(tmp_path, SETTINGS)


def test_a_newer_base_mask_makes_the_plate_mask_stale(tmp_path):
    args = argparse.Namespace(out=tmp_path / "out", base_masks=tmp_path / "rig", static_mask=None)
    for folder in (args.out, args.base_masks):
        folder.mkdir()
        (folder / "a.jpg.png").touch()
    base, out = args.base_masks / "a.jpg.png", args.out / "a.jpg.png"
    os.utime(base, (100, 100))
    os.utime(out, (200, 200))
    assert pm.up_to_date(args, "a.jpg")
    os.utime(base, (300, 300))
    assert not pm.up_to_date(args, "a.jpg")
    assert not pm.up_to_date(args, "b.jpg")


@pytest.mark.parametrize("width, height, plate", [(120, 30, True), (90, 80, True), (900, 200, False), (5, 4, False), (300, 20, False)])
def test_boxes_of_impossible_shape_are_dropped(width, height, plate):
    assert pm.keep_box(width, height, 700) == plate


def test_the_windows_cover_the_whole_image():
    for size in (100, 360, 1000, 3415):
        starts = check.windows(size)
        assert starts[0] == 0 and starts[-1] + check.WINDOW >= size
        assert all(b - a <= check.WINDOW for a, b in zip(starts, starts[1:]))


def test_known_plates_are_painted_into_a_new_base_mask_without_a_search(tmp_path, monkeypatch):
    args = argparse.Namespace(out=tmp_path, base_masks=None, static_mask=None, pad=0.35, pitch=30.0)
    # segment_frames.py changes these in the shared module when its tests run in the same process
    monkeypatch.setattr(sys.modules["anonymise_frames"], "VIEW", pm.VIEW)
    monkeypatch.setattr(sys.modules["anonymise_frames"], "FOV", 90.0)
    size, rows = (400, 800), slice(160, 400)
    _, _, rot, f = pm.view_maps(800, 400, 0.0, 30.0)
    monkeypatch.setattr(pm, "S", {"args": args, "rows": rows, "size": size, "back": pm.erp_to_view_maps(800, 400, rot, f, rows)})
    middle = pm.VIEW // 2
    pm.one(("a.jpg", [{"yaw": 90, "box": [middle - 60, middle - 20, middle + 60, middle + 20], "score": 0.9}]))
    mask = pm.cv2.imread(str(tmp_path / "a.jpg.png"), 0)
    ys, xs = (mask == 0).nonzero()
    assert mask.shape == size and 0 < len(ys) < 5000
    assert abs(xs.mean() - (400 + 200)) < 5 and abs(ys.mean() - (200 + 30 / 180 * 400)) < 5
