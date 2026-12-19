#!/usr/bin/env python3
"""Measure and correct the placement of our ground image against an official orthophoto (e.g. LGL-BW DOP20).

Both rasters are compared on the reference grid as gradient images (edges of kerbs, markings, kerb stones,
paving), which is robust to the different light and to parked cars that moved. The image is cut into
blocks of `--block` metres; for each block with enough of our pixels the shift to the reference is found by
normalised cross-correlation within `--search` metres (sub-pixel by a parabola). Blocks with a weak or
ambiguous peak are dropped. The block shifts give

- the offset before correction: median and p90 length of the block shifts,
- one 2D similarity (scale, rotation, shift) fitted to all good blocks with trimming,
- leave-one-block-out: the similarity fitted without a block, applied to it, and the remaining offset of that
  block. This is the offset a user would see in parts the fit did not use.

Writes `<prefix>.json` (numbers), `<prefix>.blocks.geojson` (one arrow per block in the raster CRS, for QGIS)
and, with `--apply`, registered copies `<name>.reg.tif` of the given rasters (only the geotransform changes).

    register_to_ortho.py OURS.tif REF.tif --output PREFIX [--block 40] [--search 8] [--apply a.tif ...]

Internal agreement is not accuracy; the reference is. Its own accuracy (DOP20: about 0.4 m) limits what can be
measured here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject


def similarity_fit(a: np.ndarray, b: np.ndarray, scale: bool = True):
    """Least-squares s, R, t with b ~ s R a + t (Umeyama). Same as register_to_reference.py."""
    ca, cb = a.mean(0), b.mean(0)
    A, B = a - ca, b - cb
    u, sv, vt = np.linalg.svd(B.T @ A / len(a))
    d = np.sign(np.linalg.det(u @ vt))
    D = np.diag([1, d])
    r = u @ D @ vt
    s = (sv * np.diag(D)).sum() / (A ** 2).sum(1).mean() if scale else 1.0
    return s, r, cb - s * r @ ca


def trimmed_fit(a, b, scale, keep=0.8, rounds=3):
    idx = np.arange(len(a))
    for _ in range(rounds):
        s, r, t = similarity_fit(a[idx], b[idx], scale)
        res = np.linalg.norm((s * (r @ a.T)).T + t - b, axis=1)
        if len(a) < 6:
            break
        idx = np.argsort(res)[: max(4, int(keep * len(a)))]
    return s, r, t, idx


def features(gray: np.ndarray, valid: np.ndarray, mode: str) -> np.ndarray:
    """Comparable structure image: 'highpass' (difference of Gaussians, divided by the local contrast,
    keeps bright markings bright) or 'gradient' (edge magnitude)."""
    g = gray.astype(np.float32)
    if mode == "gradient":
        g = cv2.GaussianBlur(g, (0, 0), 0.7)
        out = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    else:
        fill = g.copy(); fill[~valid] = g[valid].mean() if valid.any() else 0
        dog = cv2.GaussianBlur(fill, (0, 0), 0.6) - cv2.GaussianBlur(fill, (0, 0), 4.0)
        loc = np.sqrt(cv2.GaussianBlur(dog * dog, (0, 0), 8.0)) + 1.0
        out = dog / loc
    out[~valid] = 0
    return out


def parabola(v_m, v0, v_p):
    den = v_m - 2 * v0 + v_p
    return 0.0 if abs(den) < 1e-9 else 0.5 * (v_m - v_p) / den


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ours", type=Path, help="our ground image (RGB; alpha band or black = no data)")
    ap.add_argument("ref", type=Path, help="reference orthophoto covering ours (any CRS; compared on its grid)")
    ap.add_argument("--output", type=Path, required=True, help="output prefix")
    ap.add_argument("--block", type=float, default=40.0, help="block size in metres")
    ap.add_argument("--search", type=float, default=8.0, help="largest shift searched, metres")
    ap.add_argument("--stride", type=float, default=None, help="distance between block origins, metres (default: --block)")
    ap.add_argument("--min-valid", type=float, default=0.25, help="least share of our pixels in a block")
    ap.add_argument("--min-score", type=float, default=0.25, help="least correlation peak")
    ap.add_argument("--min-ratio", type=float, default=1.15, help="least ratio of the peak to the second peak")
    ap.add_argument("--no-scale", action="store_true", help="fit rotation and shift only")
    ap.add_argument("--mode", choices=["highpass", "gradient"], default="highpass", help="structure image compared")
    ap.add_argument("--labels", type=Path, help="label-group raster of the render (band 1, e.g. ground_nearest.labels.tif): "
                    "compare only road, sidewalk, curb and marking pixels")
    ap.add_argument("--apply", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    with rasterio.open(args.ref) as r:
        ref = r.read([1, 2, 3]).astype(np.float32)
        rt, rcrs, (h, w), res = r.transform, r.crs, (r.height, r.width), r.res[0]
    with rasterio.open(args.ours) as o:
        bands = o.count
        src = o.read().astype(np.float32)
        ot, ocrs = o.transform, o.crs
        alpha = src[3] if bands >= 4 else (src[:3].sum(0) > 0).astype(np.float32) * 255
    ours = np.zeros((3, h, w), np.float32)
    a_ref = np.zeros((h, w), np.float32)
    for k in range(3):
        reproject(src[k], ours[k], src_transform=ot, src_crs=ocrs, dst_transform=rt, dst_crs=rcrs,
                  resampling=Resampling.average)
    reproject(alpha, a_ref, src_transform=ot, src_crs=ocrs, dst_transform=rt, dst_crs=rcrs,
              resampling=Resampling.average)
    valid = a_ref > 200
    if args.labels:
        GROUND = {1, 2, 3, 4}  # label groups of render_ground_ortho.py: road, sidewalk, curb, marking
        with rasterio.open(args.labels) as lf:
            lab = np.zeros((h, w), np.uint8)
            reproject(lf.read(1), lab, src_transform=lf.transform, src_crs=lf.crs, dst_transform=rt, dst_crs=rcrs,
                      resampling=Resampling.mode)
        valid &= np.isin(lab, list(GROUND))
    gray_o = ours.mean(0)
    gray_r = ref.mean(0)
    go = features(gray_o, cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, args.mode)
    gr = features(gray_r, np.ones_like(valid), args.mode)

    bpx, spx = int(round(args.block / res)), int(round(args.search / res))
    stp = int(round((args.stride or args.block) / res))
    rows = []
    for y0 in range(spx, h - bpx - spx, stp):
        for x0 in range(spx, w - bpx - spx, stp):
            vb = valid[y0:y0 + bpx, x0:x0 + bpx]
            if vb.mean() < args.min_valid:
                continue
            tpl = go[y0:y0 + bpx, x0:x0 + bpx]
            if tpl.std() < 1e-3:
                continue
            win = gr[y0 - spx:y0 + bpx + spx, x0 - spx:x0 + bpx + spx]
            cc = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED, mask=vb.astype(np.float32))
            cc = np.nan_to_num(cc, nan=-1, posinf=-1, neginf=-1)
            py, px = np.unravel_index(np.argmax(cc), cc.shape)
            peak = cc[py, px]
            c2 = cc.copy()
            rad = max(3, int(round(1.5 / res)))
            c2[max(0, py - rad):py + rad + 1, max(0, px - rad):px + rad + 1] = -1
            second = c2.max()
            ok = peak >= args.min_score and (second <= 0 or peak / second >= args.min_ratio) \
                and 0 < py < cc.shape[0] - 1 and 0 < px < cc.shape[1] - 1
            dy = py + (parabola(cc[py - 1, px], peak, cc[py + 1, px]) if 0 < py < cc.shape[0] - 1 else 0) - spx
            dx = px + (parabola(cc[py, px - 1], peak, cc[py, px + 1]) if 0 < px < cc.shape[1] - 1 else 0) - spx
            cx, cy = rt * (x0 + bpx / 2, y0 + bpx / 2)
            # our content at (cx, cy) appears in the reference at (cx + dx*res, cy - dy*res)
            rows.append(dict(x=cx, y=cy, dx=float(dx * res), dy=float(-dy * res), score=float(peak),
                             ratio=float(peak / second) if second > 0 else 99.0, valid=float(vb.mean()), ok=bool(ok)))
    good = [r for r in rows if r["ok"]]
    out = dict(ours=str(args.ours), ref=str(args.ref), grid_m=res, block_m=args.block, search_m=args.search,
               blocks_tested=len(rows), blocks_good=len(good))
    if len(good) >= 4:
        a = np.array([[r["x"], r["y"]] for r in good])
        b = a + np.array([[r["dx"], r["dy"]] for r in good])
        before = np.linalg.norm(b - a, axis=1)
        s, rot, t, used = trimmed_fit(a, b, not args.no_scale)
        after = np.linalg.norm((s * (rot @ a.T)).T + t - b, axis=1)
        loo = []
        for i in range(len(a)):
            m = np.ones(len(a), bool); m[i] = False
            si, ri, ti, _ = trimmed_fit(a[m], b[m], not args.no_scale)
            loo.append(float(np.linalg.norm(si * ri @ a[i] + ti - b[i])))
        loo = np.array(loo)
        mean_shift = (b - a).mean(0)
        q = lambda v: dict(median=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3),
                           max=round(float(v.max()), 3))
        out.update(before=q(before), mean_shift_m=[round(float(v), 3) for v in mean_shift],
                   similarity=dict(scale=float(s), rotation_deg=float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))),
                                   t=[float(t[0]), float(t[1])], blocks_used=int(len(used))),
                   after_fit=q(after), leave_one_out=q(loo))
        for r, l in zip(good, loo):
            r["loo"] = l
        M = Affine(s * rot[0, 0], s * rot[0, 1], t[0], s * rot[1, 0], s * rot[1, 1], t[1])
        for path in args.apply:
            with rasterio.open(path) as srcf:
                prof, data = srcf.profile, srcf.read()
            prof.update(transform=M * prof["transform"])
            dst = path.with_suffix(".reg.tif")
            with rasterio.open(dst, "w", **prof) as d:
                d.write(data)
            out.setdefault("applied", []).append(str(dst))
    feats = [dict(type="Feature", properties={k: v for k, v in r.items() if k not in ("x", "y")},
                  geometry=dict(type="LineString", coordinates=[[r["x"], r["y"]], [r["x"] + r["dx"], r["y"] + r["dy"]]]))
             for r in rows]
    gj = dict(type="FeatureCollection", crs=dict(type="name", properties=dict(name=rcrs.to_string())), features=feats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.blocks.geojson").write_text(json.dumps(gj))
    Path(f"{args.output}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("ours", "ref")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
