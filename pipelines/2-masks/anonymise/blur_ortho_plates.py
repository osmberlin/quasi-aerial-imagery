#!/usr/bin/env python3
"""Blur licence plates in the mosaic of one section, after the fact, without a person looking (D-179).

    pipelines/2-masks/anonymise/.venv/bin/python pipelines/2-masks/anonymise/blur_ortho_plates.py \
        SECTION/aligned/mosaic_5cm.tif --cars SECTION/aligned/cars.geojson [--scan scan.json] --out OUT/mosaic_5cm.tif

In the mosaic the cars of cars.geojson are already cut out (black). Plates survive where a rest of a car stays at the edge
of such a hole, or on a car the segmentation missed. So this script
1. blurs a ring of --ring metres around every car hole (rests at the edge),
2. runs the plate detector of plate_masks.py at every car place: a crop of the car plus 2 m, enlarged twice, turned in
   steps of 45 degrees, with the low threshold --car-threshold; every hit is blurred over a box of --box metres,
3. blurs the hits of check_ortho_plates.py (--scan) that lie within 3 m of a car hole, and anywhere else those with at
   least --far-threshold (zebra crossings and markings raise most of the weak far hits, R-292).
It cannot clear an image: plates on cars that neither the segmentation nor the detector saw stay. Writes the mosaic with
the same profile and mask, and <out>.json with every blurred place.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform

NEAR = 3.0  # m, a scan hit this close to a car hole counts as at a car


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mosaic", type=Path)
    ap.add_argument("--cars", type=Path, required=True)
    ap.add_argument("--scan", type=Path, help="JSON of check_ortho_plates.py for this mosaic")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ring", type=float, default=0.6, help="m around a car hole that is blurred (default 0.6)")
    ap.add_argument("--box", type=float, default=2.0, help="side in m of the square blurred at a hit (default 2.0)")
    ap.add_argument("--car-threshold", type=float, default=0.2)
    ap.add_argument("--far-threshold", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=8, help="Gaussian sigma in pixels (default 8)")
    args = ap.parse_args()
    from open_image_models import create_detector

    src = rasterio.open(args.mosaic)
    px = src.res[0]
    img = src.read([1, 2, 3]).transpose(1, 2, 0).copy()
    valid = src.read_masks(1) > 0
    h, w = valid.shape
    inv = ~src.transform
    cars = []
    for f in json.loads(args.cars.read_text())["features"]:
        geom = f["geometry"]
        rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        for ring in rings:
            c = np.array(ring)
            xs, ys = transform("EPSG:4326", src.crs, c[:, 0], c[:, 1])
            col, row = inv * (np.array(xs), np.array(ys))
            cars.append(np.stack([col, row], 1).astype(np.float32))

    det = create_detector("yolo-v9-t-640-license-plate-end2end", conf_thresh=args.car_threshold, providers=["CPUExecutionProvider"])
    pad, ring_px, half = int(2 / px), max(1, int(args.ring / px)), int(args.box / px / 2)
    blur = np.zeros((h, w), bool)
    places: list[dict] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))

    def mark(c: float, r: float, score: float, source: str) -> None:
        c, r = int(round(c)), int(round(r))
        if -half <= c < w + half and -half <= r < h + half:
            blur[max(0, r - half):max(0, r + half + 1), max(0, c - half):max(0, c + half + 1)] = True
            x, y = src.transform * (c, r)
            places.append({"x": round(x, 2), "y": round(y, 2), "score": round(score, 2), "source": source})

    for poly in cars:
        c0, r0 = np.floor(poly.min(0)).astype(int) - pad
        c1, r1 = np.ceil(poly.max(0)).astype(int) + pad
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, w), min(r1, h)
        if c1 <= c0 or r1 <= r0:
            continue
        hole = np.zeros((r1 - r0, c1 - c0), np.uint8)
        cv2.fillPoly(hole, [np.round(poly - [c0, r0]).astype(np.int32)], 1)
        blur[r0:r1, c0:c1] |= cv2.dilate(hole, kernel) > 0
        crop = img[r0:r1, c0:c1, ::-1]
        if (crop.max(2) > 0).mean() < 0.02:
            continue
        ph, pw = crop.shape[:2]
        scale = min(2.0, 600 / max(ph, pw))
        view = int(np.ceil(np.hypot(ph, pw) * scale)) + 2
        for turn in range(0, 360, 45):
            m = cv2.getRotationMatrix2D((pw / 2, ph / 2), turn, scale)
            m[:, 2] += [view / 2 - pw / 2, view / 2 - ph / 2]
            back = cv2.invertAffineTransform(m)
            for d in det.predict(cv2.warpAffine(crop, m, (view, view), flags=cv2.INTER_CUBIC)):
                b = d.bounding_box
                c, r = back @ [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, 1]
                mark(c + c0, r + r0, float(d.confidence), "car")

    scan_seen = 0
    if args.scan:
        for s in json.loads(args.scan.read_text())["suspicions"]:
            scan_seen += 1
            c, r = inv * (s["x"], s["y"])
            near = any(cv2.pointPolygonTest(p, (float(c), float(r)), True) > -NEAR / px for p in cars
                       if p[:, 0].min() - NEAR / px < c < p[:, 0].max() + NEAR / px and p[:, 1].min() - NEAR / px < r < p[:, 1].max() + NEAR / px)
            if near or s["score"] >= args.far_threshold:
                mark(c, r, s["score"], "scan-near-car" if near else "scan-far")

    blur &= valid
    rows, cols = np.nonzero(blur.any(1))[0], np.nonzero(blur.any(0))[0]
    if len(rows):
        k = int(6 * args.sigma) | 1
        n, lab, stats, _ = cv2.connectedComponentsWithStats(blur.astype(np.uint8))
        for i in range(1, n):
            x, y, bw, bh, _ = stats[i]
            x0, y0, x1, y1 = max(x - k, 0), max(y - k, 0), min(x + bw + k, w), min(y + bh + k, h)
            part = img[y0:y1, x0:x1]
            soft = cv2.GaussianBlur(part, (k, k), args.sigma)
            sel = lab[y0:y1, x0:x1] == i
            part[sel] = soft[sel]

    prof = src.profile.copy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(args.out, "w", **prof) as dst:
            dst.write(img.transpose(2, 0, 1))
            dst.write_mask(valid.astype(np.uint8) * 255)
    summary = {"mosaic": str(args.mosaic.name), "cars": len(cars), "scan_suspicions": scan_seen, "blurred_hits": len(places),
               "by_source": {k: sum(p["source"] == k for p in places) for k in ("car", "scan-near-car", "scan-far")},
               "blurred_px": int(blur.sum())}
    args.out.with_suffix(".json").write_text(json.dumps({**summary, "places": places}, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
