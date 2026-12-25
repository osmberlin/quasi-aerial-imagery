#!/usr/bin/env python3
"""Copy a COLMAP database without the matches that lie in the sky.

Clouds are far away and move, but they have texture: between video frames taken seconds apart they give more matches than
the street. The feature mask of the poses step cuts at a fixed angle above the horizon of the camera, so sky stays
below that line, and more of it when the camera sits askew. This uses the semantic labels of the frames instead.

    pipelines/.venv/bin/python pipelines/3-poses/drop_sky_matches.py <database.db> <labels dir> <output.db>

Labels: <frame stem>.png of segment_frames.py (Vistas, 255 = not labelled). Above the labelled rows the topmost label of the
column counts. The features stay, the verified pairs are removed: run `colmap geometric_verifier` on the output next.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

SKY, UNLABELLED = 27, 255
MAX_ID = 2147483647  # COLMAP: pair_id = image_id1 * MAX_ID + image_id2


def sky_image(labels: np.ndarray) -> np.ndarray:
    """Bool image: sky, also above the labelled rows of a column that ends in sky."""
    known = labels != UNLABELLED
    first = known.argmax(axis=0)
    top = labels[first, np.arange(labels.shape[1])]
    above = np.arange(labels.shape[0])[:, None] < first[None, :]
    return (labels == SKY) | (above & (top == SKY)[None, :])


def in_sky(points: np.ndarray, size: tuple[int, int], sky: np.ndarray) -> np.ndarray:
    """For x, y in pixels of a frame of size (width, height): whether the point lies in the sky."""
    rows, cols = sky.shape
    x = np.clip((points[:, 0] * cols / size[0]).astype(int), 0, cols - 1)
    y = np.clip((points[:, 1] * rows / size[1]).astype(int), 0, rows - 1)
    return sky[y, x]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("database", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if not args.database.exists():
        raise SystemExit(f"no database {args.database}")
    args.output.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{args.database}?mode=ro", uri=True)
    db = sqlite3.connect(args.output)
    source.backup(db)
    source.close()

    sky, missing = {}, 0
    for image, name, width, height, rows, cols, data in db.execute(
            "select i.image_id, i.name, c.width, c.height, k.rows, k.cols, k.data from images i join cameras c using (camera_id) "
            "join keypoints k using (image_id) where k.rows > 0").fetchall():
        labels = cv2.imread(str(args.labels / f"{Path(name).stem}.png"), cv2.IMREAD_GRAYSCALE)
        if labels is None:
            missing += 1
            sky[image] = np.zeros(rows, bool)
            continue
        points = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2]
        sky[image] = in_sky(points, (width, height), sky_image(labels))
    if missing:
        args.output.unlink()
        raise SystemExit(f"{missing} frames have no labels in {args.labels}")

    before = after = 0
    for pair, rows, cols, data in db.execute("select pair_id, rows, cols, data from matches where rows > 0").fetchall():
        a, b = divmod(pair, MAX_ID)
        matches = np.frombuffer(data, np.uint32).reshape(rows, cols)
        kept = matches[~(sky[a][matches[:, 0]] | sky[b][matches[:, 1]])]
        before, after = before + rows, after + len(kept)
        db.execute("update matches set rows = ?, data = ? where pair_id = ?", (len(kept), kept.tobytes(), pair))
    db.execute("delete from two_view_geometries")
    db.commit()
    db.close()
    print(json.dumps({"frames": len(sky), "matches": before, "without_sky": after}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
