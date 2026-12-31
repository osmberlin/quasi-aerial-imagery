#!/usr/bin/env python3
"""Baseline only, not good enough (D-183, R-311). Exploration: parked cars as oriented rectangles from the per-photo labels, via ground contact points.

For every posed photo of a section, the Vistas labels (`scene/labels/<frame>.png`) give the car pixels; the rig mask
(`scene/masks-rig`) removes the camera's own vehicle and passenger. Per car region the lowest pixel of each column is
where wheels and sill meet the road. Its ray, turned into map directions with the poses that the sign layer uses
(`signs/v2/poses.load_section`, already aligned), is cut with the ground plane one camera height below the camera.
Points of all photos are clustered (single linkage, `--eps` m); a cluster seen in at least `--min-frames` photos is
one car, or a row of cars,
unless its per-photo centres move with time faster than `--max-speed` (a moving car); otherwise it is that is cut into car lengths. The rectangle gets the long axis and extent of the points;
because a pass sees mostly the near side of a car, a cluster narrower than 1.6 m is widened to 1.8 m away from the
camera.

Unlike `car_layer.py`, this needs no rendered ground: it finds cars beyond the rendered strip.
See docs/research/2026-12-31-car-footprints.md.

    car_from_photos.py SECTION_DIR --output OUT.geojson [--camera-height 1.9 | --camera-heights 8979=1.805,6340=1.95]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "signs"))
from v2.poses import erp_dirs, load_section  # noqa: E402

CAR_CLASSES = ("Car", "Truck", "Caravan", "Trailer", "Other Vehicle")


def cluster_speed(q, f, t, gap_s=60.0):
    """Speed (m/s) of the per-photo centres of one cluster over time, within its longest pass.

    A parked car lands in the same place in every photo (the centres wander by the side that is seen, but not with
    time); a moving car lands further on in each photo."""
    fr = np.unique(f)
    if len(fr) < 3:
        return 0.0
    c = np.array([q[f == x].mean(0) for x in fr])
    tt = np.array([t[f == x][0] for x in fr])
    o = np.argsort(tt); c, tt = c[o], tt[o]
    cut = np.flatnonzero(np.diff(tt) > gap_s) + 1
    runs = np.split(np.arange(len(tt)), cut)
    r = max(runs, key=len)
    if len(r) < 3 or np.ptp(tt[r]) <= 0:
        return 0.0
    A = np.column_stack([tt[r] - tt[r].mean(), np.ones(len(r))])
    v = np.linalg.lstsq(A, c[r], rcond=None)[0][0]
    return float(np.linalg.norm(v))


def heights(args):
    if args.camera_heights:
        return {k: float(v) for k, v in (p.split("=") for p in args.camera_heights.split(","))}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--camera-height", type=float, default=1.9)
    ap.add_argument("--camera-heights", help="per camera prefix of the frame name, as CAMERA_HEIGHTS of the chain")
    ap.add_argument("--max-range", type=float, default=15.0, help="m from the camera")
    ap.add_argument("--min-px", type=int, default=150, help="smallest car region in label pixels")
    ap.add_argument("--col-step", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.35, help="m, linkage distance of contact points")
    ap.add_argument("--min-frames", type=int, default=3)
    ap.add_argument("--car-length", type=float, default=4.8)
    ap.add_argument("--split-length", type=float, default=6.5)
    ap.add_argument("--max-speed", type=float, default=1.0, help="m/s; faster clusters are moving cars and dropped")
    ap.add_argument("--days", help="use only photos of these UTC days, comma separated YYYY-MM-DD: a car parks on one day, not on all")
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (test)")
    args = ap.parse_args()
    t0 = time.time()

    sec = args.section
    models, crs, conv_of = load_section(sec, sec.name, "sparse", None, None)
    lab_dir, mask_dir = sec / "scene/labels", sec / "scene/masks-rig"
    names = json.loads((lab_dir / "labels.json").read_text())
    car_ids = np.array([int(k) for k, v in names.items() if v in CAR_CLASSES])
    hmap = heights(args)
    days = set(args.days.split(",")) if args.days else None

    pts, frm, tim = [], [], []
    nframes = 0
    for m in models:
        conv = conv_of[m.name]
        for k, f in enumerate(m.frames):
            if args.limit and nframes >= args.limit:
                break
            if days and time.strftime("%Y-%m-%d", time.gmtime(float(m.times[k]))) not in days:
                continue
            lp = lab_dir / f"{f}.png"
            if not lp.exists():
                continue
            nframes += 1
            lab = np.array(Image.open(lp))
            h, w = lab.shape
            car = np.isin(lab, car_ids)
            mp = mask_dir / f"{f}.jpg.png"
            keep = np.array(Image.open(mp).convert("L").resize((w, h), Image.NEAREST)) > 0 if mp.exists() else np.ones_like(car)
            car &= keep
            n, cc, st, _ = cv2.connectedComponentsWithStats(car.astype(np.uint8), connectivity=8)
            H = hmap.get(f.split("_")[0], args.camera_height)
            c = m.centres[k]
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] < args.min_px:
                    continue
                x0, y0, ww, hh = st[i, :4]
                sub = cc[y0:y0 + hh, x0:x0 + ww] == i
                cols = np.arange(0, ww, args.col_step)
                cols = cols[sub[:, cols].any(0)]
                low = hh - 1 - np.argmax(sub[::-1, cols], axis=0)
                u, v = cols + x0, low + y0
                below = np.minimum(v + 2, h - 1)
                ok = keep[below, u]          # a bottom on the rig mask is an occlusion, not a contact
                if ok.sum() < 3:
                    continue
                uv = np.column_stack([u[ok] + 0.5, v[ok] + 1.0])
                d = erp_dirs(conv, uv, w, h) @ m.rots[k].T
                down = d[:, 2] < -0.03
                t = H / -d[down, 2]
                p = c[:2] + t[:, None] * d[down, :2]
                near = np.linalg.norm(p - c[:2], axis=1) <= args.max_range
                pts.append(p[near]); frm.append(np.full(near.sum(), nframes))
                tim.append(np.full(near.sum(), float(m.times[k]) if m.times is not None else float(nframes)))
    P = np.concatenate(pts) if pts else np.zeros((0, 2))
    F = np.concatenate(frm) if frm else np.zeros(0, int)
    T = np.concatenate(tim) if tim else np.zeros(0)
    if len(P) < 2:
        args.output.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
        print(json.dumps({"frames": nframes, "points": int(len(P)), "cars": 0}))
        return 0
    pairs = cKDTree(P).query_pairs(args.eps, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    ncl, cl = connected_components(g, directed=False)

    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    cams = np.concatenate([m.centres[:, :2] for m in models])
    ctree = cKDTree(cams)
    feats, cid, moving = [], 0, 0
    order = np.argsort(cl)
    bounds = np.searchsorted(cl[order], np.arange(ncl + 1))
    for j in range(ncl):
        idx = order[bounds[j]:bounds[j + 1]]
        nf = len(np.unique(F[idx]))
        if nf < args.min_frames or len(idx) < 15:
            continue
        q = P[idx]
        speed = cluster_speed(q, F[idx], T[idx])
        if speed > args.max_speed:
            moving += 1
            continue
        (cx, cy), (a, b), ang = cv2.minAreaRect(q.astype(np.float32))
        if a < b:
            a, b, ang = b, a, ang + 90
        if a < 1.2:
            continue
        uax = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        vax = np.array([-uax[1], uax[0]])
        c0 = np.array([cx, cy])
        npc = max(1, int(round(a / args.car_length))) if a > args.split_length else 1
        tt = (q - c0) @ uax
        edges = np.linspace(tt.min(), tt.max(), npc + 1)
        for s in range(npc):
            sel = (tt >= edges[s]) & (tt <= edges[s + 1])
            if sel.sum() < 5:
                continue
            r = q[sel]
            tu, tv = (r - c0) @ uax, (r - c0) @ vax
            centre = c0 + uax * (tu.min() + tu.max()) / 2 + vax * (tv.min() + tv.max()) / 2
            L, Wd = float(tu.max() - tu.min()), float(tv.max() - tv.min())
            widened = Wd < 1.6
            if widened:  # only the near side was seen: grow away from the nearest camera
                _, ci = ctree.query(centre)
                sgn = np.sign((centre - cams[ci]) @ vax) or 1.0
                centre = centre + vax * sgn * (1.8 - Wd) / 2
            L, Wd = float(np.clip(L, 3.6, 5.6)), float(np.clip(Wd, 1.6, 2.2))
            cid += 1
            corners = [centre + x * uax * L / 2 + y * vax * Wd / 2 for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))]
            feats.append({"type": "Feature", "properties": {
                "kind": "car", "car_id": cid, "photos": int(len(np.unique(F[idx][sel]))), "speed_mps": round(float(speed), 2), "points": int(sel.sum()),
                "length_m": round(L, 2), "width_m": round(Wd, 2), "widened": bool(widened), "split_of": npc,
                "heading_deg": round(float(np.degrees(np.arctan2(uax[0], uax[1]))) % 180, 1)},
                "geometry": {"type": "Polygon", "coordinates": [[list(to_ll.transform(*p)) for p in corners]]}})
    args.output.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    # contact points for a look at the raw evidence (thinned)
    th = P[:: max(1, len(P) // 50000)]
    args.output.with_suffix(".points.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "MultiPoint", "coordinates": [list(to_ll.transform(*p)) for p in th]}}]}))
    print(json.dumps({"frames": nframes, "points": int(len(P)), "clusters": int(ncl), "cars": cid, "moving_dropped": moving,
                      "seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
