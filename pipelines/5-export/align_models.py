#!/usr/bin/env python3
"""Shift several ground images of one area (one per COLMAP model) so they agree with each other and with a
reference orthophoto, then mosaic them (D-134).

Each COLMAP model is georeferenced by its own GPS fit, so neighbouring models are off by a metre or two.
This script finds one 2D shift per model:

- against the reference: 8 m patches around road markings (label group "marking" of the render) matched
  in high-pass grey images (R-242); a model is anchored only by at least --min-patches patches that agree
  within --patch-tolerance;
- between models: each overlap of two models matched the same way (R-245).

All shifts are solved together by weighted least squares (anchor rows, pair rows, and a weak pull
towards zero so that a model without any link stays where GPS put it). Afterwards the models agree with
each other, so a single offset applied to the whole mosaic in an editor moves everything alike.

Outputs in --out: shifts.json, <name>.tif (copy of each model raster with only the geotransform moved),
cars.geojson (car layers moved and merged, with the model name per feature), mosaic_5cm.tif (COG,
larger models on top).

Usage: align_models.py --models DIR [DIR ...] --reference dop20.tif --out DIR
Each model DIR holds ground_twoband.tif, ground_nearest.labels.tif and, optionally, cars.geojson.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

RES = 0.1          # matching grid, metres
MARKING = 4        # label group index of render_ground_ortho.py: road 1, sidewalk 2, curb 3, marking 4


def highpass(g: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 6.0)


def match(tpl: np.ndarray, tmask: np.ndarray, win: np.ndarray, search_px: int):
    """Template (with mask) inside a window that is search_px larger on each side.
    Returns (dx_m, dy_m, score, peak_ratio); positive dx: the feature lies further east in the window image."""
    r = cv2.matchTemplate(win.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED,
                          mask=tmask.astype(np.float32))
    r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
    py, px = np.unravel_index(int(r.argmax()), r.shape)
    peak = float(r[py, px])
    r2 = r.copy()
    r2[max(0, py - 10):py + 11, max(0, px - 10):px + 11] = -1
    return (px - search_px) * RES, -(py - search_px) * RES, peak, peak / max(float(r2.max()), 1e-3)


class Model:
    def __init__(self, d: Path):
        self.dir, self.name = d, d.parent.name if d.name == "ground" else d.name
        self.src = rasterio.open(d / "ground_twoband.tif")
        b = self.src.bounds
        self.crs = self.src.crs
        self.x0, self.y1 = np.floor(b.left / RES) * RES, np.ceil(b.top / RES) * RES
        self.w, self.h = int(np.ceil((b.right - self.x0) / RES)), int(np.ceil((self.y1 - b.bottom) / RES))
        self.t = Affine(RES, 0, self.x0, 0, -RES, self.y1)
        a = np.zeros((4, self.h, self.w), np.float32)
        for i in range(4):
            reproject(self.src.read(i + 1), a[i], src_transform=self.src.transform, src_crs=self.crs,
                      dst_transform=self.t, dst_crs=self.crs, resampling=Resampling.average)
        self.grey, self.valid = a[:3].mean(0), a[3] > 200
        self.hp = highpass(self.grey) * self.valid
        lab = np.zeros((self.h, self.w), np.uint8)
        with rasterio.open(d / "ground_nearest.labels.tif") as lf:
            reproject(lf.read(1), lab, src_transform=lf.transform, src_crs=lf.crs, dst_transform=self.t,
                      dst_crs=self.crs, resampling=Resampling.mode)
        self.marking = (lab == MARKING) & self.valid
        self.n_px = int(self.valid.sum())

    def hp_pad(self, s: int) -> np.ndarray:
        """High-pass image padded by s pixels of zeros on every side (cached per s)."""
        if getattr(self, "_pad", (None,))[0] != s:
            self._pad = (s, np.pad(self.hp, s))
        return self._pad[1]

    def rowcol(self, x, y):
        return int(round((self.y1 - y) / RES)), int(round((x - self.x0) / RES))


def anchor_to_reference(m: Model, ref, args) -> list[dict]:
    half, S = int(args.patch / 2 / RES), int(args.search / RES)
    n, _, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(m.marking.astype(np.uint8), np.ones((15, 15), np.uint8)))
    out = []
    for i in range(1, n):
        if st[i, 4] < 300:
            continue
        cx, cy = map(int, cen[i])
        if cy - half < 0 or cx - half < 0 or cy + half > m.h or cx + half > m.w:
            continue
        tmask = m.valid[cy - half:cy + half, cx - half:cx + half]
        if tmask.mean() < 0.5:
            continue
        x, y = m.t * (cx, cy)
        bb = (x - half * RES - S * RES, y - half * RES - S * RES, x + half * RES + S * RES, y + half * RES + S * RES)
        size = 2 * (half + S)
        win = np.zeros((3, size, size), np.float32)
        ref_win = from_bounds(*bb, transform=ref.transform)
        win = ref.read(window=ref_win, out_shape=(3, size, size), resampling=Resampling.cubic, boundless=True,
                       fill_value=0).astype(np.float32)
        if (win.sum(0) == 0).mean() > 0.2:
            continue
        dx, dy, score, ratio = match(m.hp[cy - half:cy + half, cx - half:cx + half], tmask, highpass(win.mean(0)), S)
        if score > args.min_score and ratio > args.min_ratio:
            out.append({"x": x, "y": y, "dx": dx, "dy": dy, "score": score, "ratio": ratio})
    return out


def pair_links(a: Model, b: Model, args) -> list[dict]:
    """Overlap areas of a and b, matched: d = position in b minus position in a, so s_a - s_b = d."""
    x0, x1 = max(a.x0, b.x0), min(a.x0 + a.w * RES, b.x0 + b.w * RES)
    y0, y1 = max(a.y1 - a.h * RES, b.y1 - b.h * RES), min(a.y1, b.y1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return []
    ra, ca = a.rowcol(x0, y1)
    rb, cb = b.rowcol(x0, y1)
    h, w = int(round((y1 - y0) / RES)), int(round((x1 - x0) / RES))
    h, w = min(h, a.h - ra, b.h - rb), min(w, a.w - ca, b.w - cb)
    ov = a.valid[ra:ra + h, ca:ca + w] & b.valid[rb:rb + h, cb:cb + w]
    n, cc, st, _ = cv2.connectedComponentsWithStats(ov.astype(np.uint8))
    S, out = int(args.search / RES), []
    for i in range(1, n):
        if st[i, 4] * RES * RES < args.min_overlap:
            continue
        x, y, ww, hh = st[i, :4]
        tmask = cc[y:y + hh, x:x + ww] == i
        tpl = a.hp[ra + y:ra + y + hh, ca + x:ca + x + ww]
        win = b.hp_pad(S)[rb + y:rb + y + hh + 2 * S, cb + x:cb + x + ww + 2 * S]
        dx, dy, score, ratio = match(tpl, tmask, win, S)
        if score > args.min_score_pair and ratio > args.min_ratio:
            out.append({"area_m2": float(st[i, 4] * RES * RES), "dx": dx, "dy": dy, "score": score, "ratio": ratio})
    return out


def anchor_patches(a: list[dict], args) -> np.ndarray:
    """Patches that anchor a model: only with at least --min-patches of them, and only those within
    --patch-tolerance of their median (single matches proved wrong by up to 3 m in the pilot, R-248)."""
    d = np.array([[p["dx"], p["dy"]] for p in a]).reshape(-1, 2)
    if len(d) < args.min_patches:
        return d[:0]
    d = d[np.hypot(*(d - np.median(d, 0)).T) < args.patch_tolerance]
    return d if len(d) >= args.min_patches else d[:0]


def solve(models, anchors, links, args):
    k = {m.name: i for i, m in enumerate(models)}
    rows, rhs, wts = [], [], []
    for m in models:
        e = np.zeros(len(models)); e[k[m.name]] = 1
        rows.append(e); rhs.append((0.0, 0.0)); wts.append(args.prior_weight)
        a = anchors[m.name]
        d = anchor_patches(a, args)
        for v in d:  # one row per kept patch
            rows.append(e); rhs.append(tuple(v)); wts.append(1.0)
    for (na, nb), ls in links.items():
        for l in ls:
            e = np.zeros(len(models)); e[k[na]] = 1; e[k[nb]] = -1
            rows.append(e); rhs.append((l["dx"], l["dy"])); wts.append(args.pair_weight * l["score"])
    A, B, W = np.array(rows), np.array(rhs), np.sqrt(np.array(wts))[:, None]
    s, *_ = np.linalg.lstsq(A * W, B * W, rcond=None)
    resid = (A @ s - B)
    return {m.name: s[k[m.name]] for m in models}, resid, wts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patch", type=float, default=8.0, help="marking patch size, metres")
    ap.add_argument("--search", type=float, default=5.0, help="largest shift searched, metres")
    ap.add_argument("--min-score", type=float, default=0.45)
    ap.add_argument("--min-score-pair", type=float, default=0.40)
    ap.add_argument("--min-ratio", type=float, default=1.2)
    ap.add_argument("--min-patches", type=int, default=3, help="agreeing marking patches needed to anchor a model")
    ap.add_argument("--patch-tolerance", type=float, default=0.8, help="largest distance of a kept patch from the median, m")
    ap.add_argument("--min-overlap", type=float, default=20.0, help="smallest overlap area matched, m2")
    ap.add_argument("--pair-weight", type=float, default=4.0)
    ap.add_argument("--prior-weight", type=float, default=0.05, help="pull of every shift towards zero")
    ap.add_argument("--no-apply", action="store_true", help="only write shifts.json")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = [Model(d / "ground" if (d / "ground" / "ground_twoband.tif").exists() else d) for d in args.models]
    models.sort(key=lambda m: -m.n_px)
    ref = rasterio.open(args.reference)
    anchors = {m.name: anchor_to_reference(m, ref, args) for m in models}
    links = {}
    for a, b in itertools.combinations(models, 2):
        ls = pair_links(a, b, args)
        if ls:
            links[(a.name, b.name)] = ls
    shifts, resid, wts = solve(models, anchors, links, args)

    report = {"reference": args.reference.name, "models": [], "links": []}
    for m in models:
        a = anchors[m.name]
        report["models"].append({
            "name": m.name, "ground_m2": round(m.n_px * RES * RES), "marking_patches": len(a),
            "anchored_by": len(anchor_patches(a, args)),
            "patch_shift_median": [round(float(v), 2) for v in np.median([[p["dx"], p["dy"]] for p in a], 0)] if a else None,
            "shift": [round(float(v), 2) for v in shifts[m.name]]})
    for (na, nb), ls in links.items():
        for l in ls:
            d = shifts[na] - shifts[nb]
            report["links"].append({"a": na, "b": nb, **{k: round(v, 2) for k, v in l.items()},
                                    "residual_m": round(float(np.hypot(d[0] - l["dx"], d[1] - l["dy"])), 2)})
    (args.out / "shifts.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"models": [(r["name"], r["marking_patches"], r["shift"]) for r in report["models"]],
                      "pair_residuals_m": [l["residual_m"] for l in report["links"]]}))
    if args.no_apply:
        return

    files, feats = [], []
    to_m = Transformer.from_crs("EPSG:4326", models[0].crs, always_xy=True)
    to_ll = Transformer.from_crs(models[0].crs, "EPSG:4326", always_xy=True)
    for m in reversed(models):  # smallest first: gdalbuildvrt puts later files on top
        dx, dy = (float(v) for v in shifts[m.name])
        b = m.src.bounds
        f = args.out / f"{m.name}.tif"
        subprocess.run(["gdal_translate", "-q", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-a_ullr",
                        str(b.left + dx), str(b.top + dy), str(b.right + dx), str(b.bottom + dy),
                        str(m.dir / "ground_twoband.tif"), str(f)], check=True)
        files.append(str(f))
        cg = m.dir / "cars.geojson"
        if cg.exists():
            for ft in json.loads(cg.read_text())["features"]:
                def mv(c):
                    x, y = to_m.transform(c[0], c[1])
                    return list(to_ll.transform(x + dx, y + dy))
                g = ft["geometry"]
                polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
                polys = [[[mv(c) for c in ring] for ring in p] for p in polys]
                g = {"type": "MultiPolygon", "coordinates": polys} if g["type"] == "MultiPolygon" else {"type": "Polygon", "coordinates": polys[0]}
                feats.append({"type": "Feature", "geometry": g, "properties": {**ft.get("properties", {}), "model": m.name}})
    (args.out / "cars.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    subprocess.run(["gdalbuildvrt", "-q", str(args.out / "mosaic.vrt"), *files], check=True)
    subprocess.run(["gdal_translate", "-q", "-of", "COG", "-co", "COMPRESS=JPEG", "-co", "QUALITY=88", "-b", "1",
                    "-b", "2", "-b", "3", "-mask", "4", str(args.out / "mosaic.vrt"), str(args.out / "mosaic_5cm.tif")],
                   check=True)
    print(f"wrote {args.out / 'mosaic_5cm.tif'}, {len(feats)} cars")


if __name__ == "__main__":
    main()
