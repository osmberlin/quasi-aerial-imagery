"""drop_sky_matches.py on a small database with two frames."""
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "drop_sky_matches.py"
sys.path.insert(0, str(SCRIPT.parent))
import drop_sky_matches as d  # noqa: E402


def make(tmp_path):
    db = sqlite3.connect(tmp_path / "in.db")
    db.executescript("create table cameras(camera_id, width, height); create table images(image_id, name, camera_id);"
                     "create table keypoints(image_id, rows, cols, data); create table matches(pair_id, rows, cols, data);"
                     "create table two_view_geometries(pair_id, rows); insert into cameras values (1, 200, 100);")
    # sky, above the labelled rows over sky, building, above the labelled rows over a building
    points = np.array([[50, 40], [50, 5], [150, 40], [150, 5]], np.float32)
    for i in (1, 2):
        db.execute("insert into images values (?, ?, 1)", (i, f"f{i}.jpg"))
        db.execute("insert into keypoints values (?, 4, 2, ?)", (i, points.tobytes()))
    pair = 1 * d.MAX_ID + 2
    db.execute("insert into matches values (?, 4, 2, ?)", (pair, np.array([[k, k] for k in range(4)], np.uint32).tobytes()))
    db.execute("insert into two_view_geometries values (?, 4)", (pair,))
    db.commit()
    labels = np.full((50, 100), d.UNLABELLED, np.uint8)
    labels[10:, :50], labels[10:, 50:] = d.SKY, 17
    (tmp_path / "labels").mkdir()
    return labels


def run(tmp_path):
    return subprocess.run([sys.executable, SCRIPT, tmp_path / "in.db", tmp_path / "labels", tmp_path / "out.db"], capture_output=True, text=True)


def test_only_matches_outside_the_sky_remain(tmp_path):
    labels = make(tmp_path)
    for i in (1, 2):
        cv2.imwrite(str(tmp_path / f"labels/f{i}.png"), labels)
    assert run(tmp_path).returncode == 0
    db = sqlite3.connect(tmp_path / "out.db")
    rows, data = db.execute("select rows, data from matches").fetchone()
    assert np.frombuffer(data, np.uint32).reshape(rows, 2).tolist() == [[2, 2], [3, 3]]
    assert db.execute("select count(*) from two_view_geometries").fetchone() == (0,)
    assert sqlite3.connect(tmp_path / "in.db").execute("select rows from matches").fetchone() == (4,)


def test_a_frame_without_labels_is_an_error(tmp_path):
    labels = make(tmp_path)
    cv2.imwrite(str(tmp_path / "labels/f1.png"), labels)
    done = run(tmp_path)
    assert done.returncode != 0 and "1 frames have no labels" in done.stderr and not (tmp_path / "out.db").exists()
