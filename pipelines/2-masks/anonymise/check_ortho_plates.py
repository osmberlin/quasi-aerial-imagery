#!/usr/bin/env python3
"""Look for licence plates in a finished ground image. It can stop a publication, it cannot clear one.

The detector is trained on photos. In the ground image a plate is stretched and turned, so many are missed (at two
fenced car parks only some of the partly legible plates were found) and markings can look like one: on the one image tried it raised
41 false alarms, mostly on zebra crossings, and missed the one real rest (R-292). A person has to look at the image in any case.

    pipelines/2-masks/anonymise/.venv/bin/python pipelines/2-masks/anonymise/check_ortho_plates.py GROUND.tif --out plates-check.json

Reads the raster with GDAL's command line tools, in windows of 360 pixels, enlarged twice and turned in steps of 45 degrees. The JSON lists every suspicion with its place (in the raster's CRS, which the JSON names; stdout has no places), its score and in
how many of the views it was seen. Exit code: 0 nothing found, 3 at least one suspicion, anything else: the check failed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

WINDOW, STEP, VIEW, HALF = 640, 600, 640, 320


def windows(size: int) -> list[int]:
    return [0] if size <= WINDOW else sorted({*range(0, size - WINDOW, STEP), size - WINDOW})


def merge(hits: list[dict], distance: float) -> list[dict]:
    """One entry per place: the best score, and in how many views it was seen."""
    out: list[dict] = []
    for h in sorted(hits, key=lambda h: -h["score"]):
        near = next((o for o in out if np.hypot(o["x"] - h["x"], o["y"] - h["y"]) < distance), None)
        if near:
            near["views"] += 1
        else:
            out.append({**h, "views": 1})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raster", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.3, help="lowest score (default 0.3)")
    ap.add_argument("--turn", type=int, default=45, help="degrees between two views of a window (default 45)")
    args = ap.parse_args()
    from open_image_models import create_detector

    info = json.loads(subprocess.run(["gdalinfo", "-json", str(args.raster)], check=True, capture_output=True).stdout)
    (w, h), gt = info["size"], info["geoTransform"]
    det = create_detector("yolo-v9-t-640-license-plate-end2end", conf_thresh=args.threshold, providers=["CPUExecutionProvider"])
    hits, looked = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for y in range(0, h, 4096):  # strips keep the memory small
            strip = Path(tmp) / "strip.tif"
            rows = min(4096 + WINDOW, h - y)
            subprocess.run(["gdal_translate", "-q", "-b", "1", "-b", "2", "-b", "3", "-co", "COMPRESS=NONE", "-srcwin", "0", str(y), str(w), str(rows),
                            str(args.raster), str(strip)], check=True)
            im = cv2.imread(str(strip), cv2.IMREAD_COLOR)
            if im is None:
                raise SystemExit(f"cannot read {args.raster}")
            for top in windows(rows):
                for left in windows(w):
                    tile = im[top:top + WINDOW, left:left + WINDOW]
                    if (tile.max(2) > 0).mean() < 0.02:
                        continue
                    looked += 1
                    for a, b in ((a, b) for a in (0, HALF - 40) for b in (0, HALF - 40)):
                        part = tile[b:b + HALF + 40, a:a + HALF + 40]
                        if (part.max(2) > 0).mean() < 0.02:
                            continue
                        ph, pw = part.shape[:2]
                        for turn in range(0, 360, args.turn):
                            m = cv2.getRotationMatrix2D((pw / 2, ph / 2), turn, 2)
                            m[:, 2] += [VIEW / 2 - pw / 2, VIEW / 2 - ph / 2]
                            back = cv2.invertAffineTransform(m)
                            for d in det.predict(cv2.warpAffine(part, m, (VIEW, VIEW), flags=cv2.INTER_CUBIC)):
                                box = d.bounding_box
                                c, r = back @ [(box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2, 1]
                                c, r = c + a + left, r + b + top + y
                                hits.append({"x": round(gt[0] + c * gt[1] + r * gt[2], 2), "y": round(gt[3] + c * gt[4] + r * gt[5], 2),
                                             "score": round(float(d.confidence), 2)})
            if y + rows >= h:
                break
    found = merge(hits, 0.7)
    args.out.write_text(json.dumps({"raster": args.raster.name, "crs": info.get("coordinateSystem", {}).get("wkt", ""), "windows": looked, "threshold": args.threshold, "suspicions": found,
                                    "note": "no suspicion is not a clearance: a person must look at the image"}, indent=1))
    print(json.dumps({"windows": looked, "suspicions": len(found)}))
    return 3 if found else 0


if __name__ == "__main__":
    sys.exit(main())
