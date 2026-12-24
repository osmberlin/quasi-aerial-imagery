"""Tests for ingest_360_photos.py with small synthetic photos (needs exiftool on PATH)."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ingest_360_photos as ingest  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool not on PATH")


def make_source(folder, n=5):
    folder.mkdir()
    rng = np.random.default_rng(1)
    for i in range(n):
        path = folder / f"GSAA{i:04d}.36P"
        Image.fromarray(rng.integers(0, 255, (64, 128, 3), dtype=np.uint8)).save(path, "JPEG")
        subprocess.run(["exiftool", "-q", "-overwrite_original", f"-GPSLatitude={47.6 + i * 1e-4}",
                        "-GPSLatitudeRef=N", "-GPSLongitude=7.66", "-GPSLongitudeRef=E",
                        f"-DateTimeOriginal=2026:01:01 10:00:{i:02d}", "-ExifImageWidth=128",
                        "-ExifImageHeight=64", str(path)], check=True)
    return folder


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return make_source(tmp_path_factory.mktemp("s") / "src")


def run(src, out, *extra):
    ingest.main([str(src), str(out), "--width", "64", *extra])


def frames(out):
    return {p.name: p.read_bytes() for p in (out / "frames").iterdir()}


def test_parallel_equals_serial(source, tmp_path):
    run(source, tmp_path / "a")
    run(source, tmp_path / "b", "--jobs", "2")
    assert frames(tmp_path / "a") == frames(tmp_path / "b")
    assert len(frames(tmp_path / "a")) == 5
    assert (tmp_path / "a/photos.csv").read_bytes() == (tmp_path / "b/photos.csv").read_bytes()
    rec = ingest.read_exif([str(tmp_path / "b/frames/GSAA0000.jpg")]).popitem()[1]
    assert (rec["ImageWidth"], rec["ExifImageWidth"]) == (64, 64)


def test_resume(source, tmp_path):
    out = tmp_path / "o"
    run(source, out)
    want, csv = frames(out), (out / "photos.csv").read_bytes()
    (out / "photos.csv").unlink()
    (out / "frames/GSAA0001.jpg").unlink()
    (out / "frames/GSAA0002.jpg").write_bytes(want["GSAA0002.jpg"][:-100])  # cut off
    (out / "frames/.ingest-tmp.GSAA0001.jpg").write_bytes(b"partial")
    (out / "frames/.ingest-tmp.GSAA0001.jpg_exiftool_tmp").write_bytes(b"partial")
    (out / "frames/.other").write_bytes(b"keep")
    run(source, out)
    got = frames(out)
    assert got.pop(".other") == b"keep"
    assert got == want
    assert (out / "photos.csv").read_bytes() == csv


def test_finished_run_returns_without_reading_the_source(source, tmp_path, monkeypatch):
    out = tmp_path / "o"
    run(source, out)
    monkeypatch.setattr(ingest, "read_exif", lambda paths: pytest.fail("read again"))
    run(source, out)


def test_foreign_frames_are_refused(source, tmp_path, capsys):
    (tmp_path / "o/frames").mkdir(parents=True)
    (tmp_path / "o/frames/other.jpg").write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        run(source, tmp_path / "o")
    assert e.value.code == 1
    assert "do not belong" in capsys.readouterr().err


def test_other_width_is_refused(source, tmp_path):
    run(source, tmp_path / "o")
    with pytest.raises(SystemExit):
        ingest.main([str(source), str(tmp_path / "o"), "--width", "32"])


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_broken_photo(tmp_path, jobs):
    src = make_source(tmp_path / "src", 3)
    path = src / "GSAA0001.36P"
    path.write_bytes(path.read_bytes()[:-2000])  # header and EXIF stay, pixels are cut off
    with pytest.raises(SystemExit) as e:  # 1 of 3 is more than 2 %
        run(src, tmp_path / "o", "--jobs", jobs)
    assert e.value.code == 1
    assert sorted(frames(tmp_path / "o")) == ["GSAA0000.jpg", "GSAA0002.jpg"]
    skipped = json.loads((tmp_path / "o/ingest.json").read_text())["skipped"]
    assert skipped[0]["file"] == "GSAA0001.36P"
    assert skipped[0]["reason"].startswith("failed: ")
