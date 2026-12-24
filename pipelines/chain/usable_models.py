"""The COLMAP models of a section that are worth rendering. Usage: usable_models.py <section dir> [--min-images 20] [--limit 4].

Usable: at least --min-images images and a median distance of at most --limit metres between the camera centres
(after a similarity fit) and their GPS positions; a collapsed or falsely joined model has a larger one (R-194, R-267).
Prints "<model id> <images>" per usable model. Writes txt/ into every model of that size,
<section>/models/gps_residual.json and <section>/posed-frames.txt (the frame names of the usable models).
"""
import argparse
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pyproj import Transformer


def centres(images_txt: Path) -> dict:
    """{image name: camera centre} from a COLMAP images.txt."""
    out = {}
    lines = [l for l in images_txt.read_text().splitlines() if not l.startswith("#")]
    for line in lines[::2]:
        p = line.split()
        w, x, y, z, *t = map(float, p[1:8])
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        out[" ".join(p[9:])] = -rot.T @ np.array(t)
    return out


def residuals(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Horizontal distances after the best 3D similarity src -> dst."""
    ms, md = src.mean(0), dst.mean(0)
    x, y = src - ms, dst - md
    u, sv, vt = np.linalg.svd(y.T @ x)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = (sv * np.diag(d)).sum() / (x ** 2).sum() * x @ (u @ d @ vt).T - y
    return np.hypot(r[:, 0], r[:, 1])


def gps_priors(database: Path) -> dict:
    """{image name: east, north, height} of the GPS priors in the COLMAP database, in the UTM zone of the median."""
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    names = dict(db.execute("select image_id, name from images"))
    rows = [(names[i], np.frombuffer(p, "f8")) for i, p in db.execute("select corr_data_id, position from pose_priors") if i in names]
    if not rows:
        return {}
    zone = int((np.median([p[1] for _, p in rows]) + 180) // 6) + 1
    to = Transformer.from_crs(4326, 25800 + zone, always_xy=True)
    return {n: np.array([*to.transform(p[1], p[0]), p[2]]) for n, p in rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("section", type=Path)
    ap.add_argument("--min-images", type=int, default=20)
    ap.add_argument("--limit", type=float, default=4.0)
    args = ap.parse_args()
    run = args.section / "scene/colmap/run"
    prior = gps_priors(run / "database.db")
    median, usable, frames = {}, [], set()
    for m in sorted((p for p in (run / "sparse").iterdir() if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else 0):
        txt = m / "txt"
        if not (txt / "images.txt").exists():
            with tempfile.TemporaryDirectory(dir=m) as tmp:
                subprocess.run(["colmap", "model_converter", "--input_path", str(m), "--output_path", tmp, "--output_type", "TXT"],
                               check=True, capture_output=True)
                if len(centres(Path(tmp) / "images.txt")) < args.min_images:
                    continue
                Path(tmp).rename(txt)
                Path(tmp).mkdir()  # for the context manager to remove
        cam = centres(txt / "images.txt")
        if len(cam) < args.min_images:
            continue
        both = [n for n in cam if n in prior]
        if len(both) >= 3:
            median[m.name] = round(float(np.median(residuals(np.array([cam[n] for n in both]), np.array([prior[n] for n in both])))), 2)
            if median[m.name] > args.limit:
                continue
        usable.append((m.name, len(cam)))
        frames |= set(cam)
    (args.section / "models").mkdir(exist_ok=True)
    (args.section / "models/gps_residual.json").write_text(json.dumps(
        {"limit_m": args.limit, "median_m": median, "collapsed": sorted(k for k, v in median.items() if v > args.limit)}, indent=1))
    (args.section / "posed-frames.txt").write_text("".join(f"{n}\n" for n in sorted(frames)))
    for name, n in usable:
        print(name, n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
