#!/usr/bin/env python3
"""Baseline only, not good enough (D-183, R-311). Exploration: one oriented rectangle per car from the projected labels (no new model).

`car_layer.py` keeps cells where at least 80 % of the vote is "vehicle" and writes blobs: a row of parked cars becomes
one polygon, and a car seen from one side only often falls below the threshold. This prototype

1. takes cells whose distance-weighted vote is "vehicle" with at least `--min-share` percent (default 50),
2. cleans them and keeps components of at least `--min-area` m2,
3. fits a minimum-area rectangle to each component; a component longer than `--split-length` m is cut along its long
   axis into round(length / `--car-length`) pieces (bumper-to-bumper rows),
4. writes per piece an oriented rectangle of car size: width clamped to 1.6-2.2 m, length to 3.6-5.6 m, on the
   centre and axis of the piece.

The same car seen in many photos is merged implicitly, because every photo votes into the same ground cells.
Instances are guessed from geometry, not detected. See docs/research/2026-12-31-car-footprints.md.

    car_instances.py LABELS.tif --output OUT.geojson [--shift DX DY] [--min-share 50]

Output: GeoJSON (EPSG:4326) with `kind` = "car" (rectangle) or "blob" (outline of the cleaned component); cars carry
`car_id`, `length_m`, `width_m`, `heading_deg`, `vote_share`, `from_blob`, `split_of`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from pyproj import Transformer


def rect_pieces(pts: np.ndarray, split_length: float, car_length: float):
    """pts: N x 2 metric points of one component. Yields (centre, axis, length, width, pieces) per piece."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    if w < h:
        w, h, ang = h, w, ang + 90.0
    u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    v = np.array([-u[1], u[0]])
    n = max(1, int(round(w / car_length))) if w > split_length else 1
    c0 = np.array([cx, cy])
    t = (pts - c0) @ u
    edges = np.linspace(t.min(), t.max(), n + 1)
    for i in range(n):
        p = pts[(t >= edges[i]) & (t <= edges[i + 1])]
        if len(p) < 10:
            continue
        tu, tv = (p - c0) @ u, (p - c0) @ v
        centre = c0 + u * (tu.min() + tu.max()) / 2 + v * (tv.min() + tv.max()) / 2
        yield centre, u, float(tu.max() - tu.min()), float(tv.max() - tv.min()), n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--shift", type=float, nargs=2, default=(0.0, 0.0), help="rigid shift of the model in metres (shifts.json)")
    ap.add_argument("--min-share", type=int, default=50)
    ap.add_argument("--min-area", type=float, default=2.0, help="m2")
    ap.add_argument("--split-length", type=float, default=6.5, help="m")
    ap.add_argument("--car-length", type=float, default=4.8, help="m")
    args = ap.parse_args()

    with rasterio.open(args.labels) as src:
        vote, share = src.read(2), src.read(3)
        groups = {int(k): v for k, v in json.loads(src.tags()["groups"]).items()}
        gsd, crs, tf = src.res[0], src.crs, src.transform
    veh = [k for k, v in groups.items() if v == "vehicle"][0]
    mask = ((vote == veh) & (share >= args.min_share)).astype(np.uint8)
    k = max(int(round(0.15 / gsd)), 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * k + 1,) * 2))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    dx, dy = args.shift

    def ll(x, y):
        return list(to_ll.transform(x + dx, y + dy))

    feats, cid = [], 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * gsd * gsd < args.min_area:
            continue
        x0, y0, w0, h0 = stats[i, :4]
        sub = lab[y0:y0 + h0, x0:x0 + w0] == i
        rr, cc = np.nonzero(sub)
        pts = np.column_stack([tf.c + (cc + x0 + 0.5) * tf.a, tf.f + (rr + y0 + 0.5) * tf.e])
        cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ring = [ll(tf.c + (px + x0) * tf.a, tf.f + (py + y0) * tf.e) for px, py in max(cnts, key=cv2.contourArea)[:, 0, :]]
        ring.append(ring[0])
        feats.append({"type": "Feature", "properties": {"kind": "blob", "blob": i,
                      "area_m2": round(float(stats[i, cv2.CC_STAT_AREA] * gsd * gsd), 2)},
                      "geometry": {"type": "Polygon", "coordinates": [ring]}})
        sh = float(share[y0:y0 + h0, x0:x0 + w0][sub].mean())
        for centre, u, L, W, npieces in rect_pieces(pts, args.split_length, args.car_length):
            if L < 1.5:
                continue
            cid += 1
            L, W = float(np.clip(L, 3.6, 5.6)), float(np.clip(W, 1.6, 2.2))
            v = np.array([-u[1], u[0]])
            corners = [centre + a * u * L / 2 + b * v * W / 2 for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))]
            feats.append({"type": "Feature", "properties": {
                "kind": "car", "car_id": cid, "length_m": round(L, 2), "width_m": round(W, 2),
                "heading_deg": round(float(np.degrees(np.arctan2(u[0], u[1]))) % 180, 1),
                "vote_share": round(sh, 1), "from_blob": i, "split_of": npieces},
                "geometry": {"type": "Polygon", "coordinates": [[ll(*p) for p in corners]]}})
    args.output.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(json.dumps({"blobs": sum(f["properties"]["kind"] == "blob" for f in feats), "cars": cid}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
