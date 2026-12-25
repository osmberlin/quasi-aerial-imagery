#!/usr/bin/env python3
"""Move the ground images of one area (one per COLMAP model) so that they agree with each other and with a
reference orthophoto, then mosaic them (D-134).

Each COLMAP model is georeferenced by its own GPS fit. Neighbouring models are therefore off by a metre or two, and
photos that lie in two models show that their scales differ by up to 3 %.

Without --reference the models are only placed relative to each other and to GPS (1 to 3 m).

--method similarity: every model that shares photos (or --tie-points) with another one gets a shift, a small rotation
and a small scale, solved together and robustly from
- photos placed in two models: camera centres, georeferenced as render_ground_ortho.py does it;
- marking patches against the reference (see below), each at its own place. The patches of all models joined by
  photos are judged together, so models with one or two patches each can anchor their group;
- tie points between models, e.g. signs (--tie-points, written by ../signs/locate_v2.py);
- overlaps of the rasters where a pair has fewer than --min-photos common photos;
- GPS as a weak prior on all four values.
Models without shared photos and tie points, and all models with --method shift, get one 2D shift:
- against the reference: 8 m patches around road markings (label group "marking" of the render) matched
  in high-pass grey images (R-242); a model is anchored only by at least --min-patches patches that agree
  within --patch-tolerance;
- between models: each overlap of two models matched the same way (R-245);
- a weak pull towards zero, so that a model without any link stays where GPS put it.

--reference-field adds a smooth displacement on top of either method, measured against the reference from all visible
texture (reference_field.py): one shift cannot follow the GPS drift along a model of a kilometre.

Outputs in --out: shifts.json, <name>.tif (each model raster at its new place: resampled once onto a grid common to
all models if it is rotated, scaled or has a field, otherwise a copy with only the geotransform moved), cars.geojson (car layers
moved and merged, with the model name per feature), mosaic.vrt, mosaic_5cm.tif (COG, larger models on top).
shifts.json is described in README.md.

Usage: align_models.py --models DIR [DIR ...] --reference dop20.tif --out DIR [--method shift|similarity]
Each model DIR holds ground_twoband.tif, ground_nearest.labels.tif and, optionally, cars.geojson, or is the parent of
such a folder "ground". Similarity also reads the camera poses, <DIR>/colmap/run/sparse/0/txt/images.txt or
<section>/scene/colmap/run/sparse/<k>/txt/images.txt, and the GPS positions, <section>/ingest/photos.csv, where
<section> is two levels above DIR. Without them it says so and shifts.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds

RES = 0.1          # matching grid, metres
SIGMA_PATCH = 0.4  # std of a marking patch against the reference (m); the unit of the weights in solve()
SIGMA_PHOTO = 0.15 # std of one shared photo in two models: they agree to 0.02 to 0.1 m after a similarity, but models bend,
                   # and a smaller value lets a short overlap turn or scale a long model away from GPS
SIGMA_FEW = 0.4    # the same where fewer than --min-photos agree, so that nothing confirms them
SIGMA_GPS = 1.2    # GPS of the photos in one 40 m cell around the GPS offset that all models of a group share (m, per
                   # axis). A fit over n cells is good to SIGMA_GPS / sqrt(n), also in rotation and scale, as the
                   # displacement at the RMS radius of the model, but never better than
SIGMA_GPS_MIN = 0.3
PHOTO_TIES = 10    # at most this many shared photos per pair of models, spread evenly
MAX_SCALE, MAX_TURN = 0.06, math.radians(3)  # a model beyond this is shifted only
MARKING = 4        # label group index of render_ground_ortho.py: road 1, sidewalk 2, curb 3, marking 4


def highpass(g: np.ndarray) -> np.ndarray:
    fine = cv2.GaussianBlur(g, (0, 0), 1.0)
    fine -= cv2.GaussianBlur(g, (0, 0), 6.0)
    return fine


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

        def band(i: int) -> np.ndarray:
            a = np.zeros((self.h, self.w), np.float32)
            reproject(self.src.read(i), a, src_transform=self.src.transform, src_crs=self.crs,
                      dst_transform=self.t, dst_crs=self.crs, resampling=Resampling.average)
            return a

        # band by band and in place: a model of 1.5 x 1.5 km has 220 million pixels here, 0.9 GB per float image
        self.valid = band(4) > 200
        grey = band(1)
        for i in (2, 3):
            grey += band(i)
        grey /= 3
        self.hp = highpass(grey)
        self.hp *= self.valid
        del grey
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
            mx, my = a.t * (ca + x + float(np.nonzero(tmask)[1].mean()), ra + y + float(np.nonzero(tmask)[0].mean()))
            out.append({"area_m2": float(st[i, 4] * RES * RES), "dx": dx, "dy": dy, "score": score, "ratio": ratio,
                        "x": mx, "y": my})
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


# ---- similarity ---------------------------------------------------------------------------------

class Move:
    """x -> centre + shift + [[1 + s, -r], [r, 1 + s]] (x - centre): r and s are small, the matrix is a similarity."""
    def __init__(self, centre, shift=(0.0, 0.0), r=0.0, s=0.0):
        self.c, self.d, self.r, self.s = np.asarray(centre, float), np.asarray(shift, float), float(r), float(s)

    @property
    def rigid(self):
        return self.r == 0 and self.s == 0

    @property
    def matrix(self):
        return np.array([[1 + self.s, -self.r], [self.r, 1 + self.s]])

    def __call__(self, xy):
        return self.c + self.d + (np.asarray(xy, float) - self.c) @ self.matrix.T

    def affine(self) -> Affine:
        m, o = self.matrix, self.c + self.d - self.matrix @ self.c
        return Affine(m[0, 0], m[0, 1], o[0], m[1, 0], m[1, 1], o[1])

    def report(self) -> dict:
        return {"centre": [round(float(v), 3) for v in self.c], "shift": [round(float(v), 4) for v in self.d],
                "rotation_deg": round(math.degrees(math.atan2(self.r, 1 + self.s)), 5),
                "scale": round(math.hypot(1 + self.s, self.r), 7)}


def read_gps(photos_csv: Path, crs) -> dict:
    """{file name in lower case without suffix: (x, y)} of ingest/photos.csv (name, lat, lon, ...)."""
    to_m, out = Transformer.from_crs("EPSG:4326", crs, always_xy=True), {}
    for line in photos_csv.read_text().splitlines()[1:]:
        p = line.split(",")
        if len(p) > 2 and p[1] and p[2]:
            out[Path(p[0]).stem.lower()] = to_m.transform(float(p[2]), float(p[1]))
    return out


def read_cameras(images_txt: Path, gps: dict) -> dict:
    """{photo: (x, y)}: camera centres levelled and fitted to GPS as render_ground_ortho.py does it."""
    sys.path[:0] = [p for p in [str(Path(__file__).resolve().parents[1] / "4-ground")] if p not in sys.path]
    import render_ground_ortho as rgo
    images = {}
    with open(images_txt) as fh:  # only the pose lines: the lines with the observations make up nearly all of the file
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split(None, 10)
            fh.readline()
            if len(p) >= 10:
                rot, t = rgo.quat_to_rot(*map(float, p[1:5])), np.array(list(map(float, p[5:8])))
                images[p[9].strip()] = (rot, t, -rot.T @ t, None)
    level, _ = rgo.level_rotation(images, rgo.has_known_up(images_txt.parent.parent))
    names = [n for n in images if Path(n).stem.lower() in gps]
    if len(names) < 3:
        raise ValueError(f"only {len(names)} photos with GPS")
    c = np.array([level @ images[n][2] for n in names])[:, :2]
    s, rot, t = rgo.fit_similarity_2d(c, np.array([gps[Path(n).stem.lower()] for n in names]))
    return dict(zip(names, s * c @ rot.T + t))


def on_raster(m: Model, xy: np.ndarray) -> float:
    """Share of the cameras with ground of the raster within 3 m: tells whether both have the same georeference."""
    near = cv2.dilate(m.valid.astype(np.uint8), np.ones((61, 61), np.uint8))
    c, r = np.round((xy[:, 0] - m.x0) / RES).astype(int), np.round((m.y1 - xy[:, 1]) / RES).astype(int)
    ok = (c >= 0) & (c < m.w) & (r >= 0) & (r < m.h)
    return float(near[r[ok], c[ok]].sum() / len(xy))


def load_cameras(m: Model, notes: list) -> dict:
    top = m.dir.parent if m.dir.name == "ground" else m.dir
    section = top.parent.parent
    try:
        txt = next((p for p in (top / "colmap/run/sparse/0/txt/images.txt",
                                section / "scene/colmap/run/sparse" / m.name.lstrip("m") / "txt/images.txt") if p.exists()), None)
        if txt is None:
            raise ValueError("no images.txt")
        cams = read_cameras(txt, read_gps(section / "ingest/photos.csv", m.crs))
        share = on_raster(m, np.array(list(cams.values())))
        if share < 0.7:
            raise ValueError(f"only {share:.0%} of the cameras lie on the raster")
        return cams
    except Exception as e:  # whatever is wrong with the poses, the model can still be shifted
        notes.append(f"{m.name}: camera poses not used ({type(e).__name__}: {e})")
        print("warning:", notes[-1], file=sys.stderr)
        return {}


def fit_similarity(p, q):
    """Move about the mean of p with q ~ move(p), least squares."""
    c = p.mean(0)
    a, b = p - c, q - q.mean(0)
    n = (a ** 2).sum()
    return Move(c, q.mean(0) - c, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / n, (a * b).sum() / n - 1)


def agreeing(pa, pb):
    """Photos on which two models agree up to a small similarity; the others were put on a wrong spot by COLMAP."""
    za, zb = pa @ [1, 1j], pb @ [1, 1j]
    i, j = (v.ravel() for v in np.meshgrid(np.arange(len(pa)), np.arange(len(pa))))
    far = (i < j) & (np.abs(za[i] - za[j]) > 8.0)
    i, j = i[far][:: max(1, far.sum() // 2000)], j[far][:: max(1, far.sum() // 2000)]
    f = (zb[i] - zb[j]) / (za[i] - za[j])  # similarity through two photos: zb = f za + const
    ok = (np.abs(np.abs(f) - 1) < 2 * MAX_SCALE) & (np.abs(np.angle(f)) < 2 * MAX_TURN)
    if len(pa) < 4 or not ok.any():  # few photos, or all on one spot: compare the shift only
        off = np.linalg.norm(pb - pa - np.median(pb - pa, 0), axis=1)
        return off < (1.0 if len(pa) > 2 else 0.5)
    f, i = f[ok], i[ok]
    r = np.abs(f[:, None] * (za - za[i][:, None]) + zb[i][:, None] - zb)
    ok = r[np.argmin(np.minimum(r, 0.5).sum(1))] < 0.5  # the pair that most photos agree with
    for _ in range(5):
        if ok.sum() < 3:
            return np.zeros(len(pa), bool)
        r = np.linalg.norm(fit_similarity(pa[ok], pb[ok])(pa) - pb, axis=1)
        ok = r < max(0.25, 3 * float(np.median(r[ok])))
    return ok


def photo_ties(models, min_photos: int) -> list[dict]:
    """Shared photos of every pair of models that agree. All are returned; "use" marks those for the adjustment."""
    out = []
    for a, b in itertools.combinations(models, 2):
        names = [n for n in a.cams if n in b.cams]
        if not names:
            continue
        pa, pb = np.array([a.cams[n] for n in names]), np.array([b.cams[n] for n in names])
        k = np.flatnonzero(agreeing(pa, pb))
        use = set(k[np.unique(np.linspace(0, len(k) - 1, min(len(k), PHOTO_TIES)).astype(int))]) if len(k) else ()
        out += [{"kind": "photo", "a": a.name, "b": b.name, "pa": pa[i], "pb": pb[i], "n": len(k), "photo": names[i],
                 "sd": SIGMA_PHOTO if len(k) >= min_photos else SIGMA_FEW, "use": i in use and len(k) > 1} for i in k]  # nothing confirms a single photo
    return out


def read_tie_points(path: Path, section: str, models, have_photos: bool) -> list[dict]:
    """Ties of locate_v2.py between two models of this section. Photos and overlaps are measured here already."""
    names, out = {m.name for m in models}, []
    for t in json.loads(path.read_text())["ties"]:
        (sa, a), (sb, b) = t["model_a"].split("/"), t["model_b"].split("/")
        if sa == sb == section and {a, b} <= names and t["kind"] != "overlap" and not (have_photos and t["kind"] == "photo"):
            out.append({"kind": t["kind"], "a": a, "b": b, "pa": np.array(t["a"], float), "pb": np.array(t["b"], float),
                        "sd": max(t["sigma_m"], 1 / math.sqrt(max(t["weight"], 1e-3))), "n": 0, "use": True})
    return out


def components(names, pairs) -> list[list[str]]:
    group = {n: {n} for n in names}
    for a, b in pairs:
        if group[a] is not group[b]:
            group[a] |= group[b]
            for n in group[b]:
                group[n] = group[a]
    return [[n for n in names if n in g] for g in {id(g): g for g in group.values()}.values()]


def solve_group(ms, ties, links, patches, args, locked=frozenset()) -> dict:
    """{name: Move} of models tied to each other. patches: {name: [(x, y, dx, dy)]}. Every row of the system is one
    observed point in units of its standard deviation; ties and patches that disagree lose weight (Cauchy)."""
    k = {m.name: i for i, m in enumerate(ms)}
    gps = {m.name: max(SIGMA_GPS_MIN, SIGMA_GPS / math.sqrt(m.cells)) for m in ms}
    A, B, robust, n = [], [], [], 4 * len(ms) + 2  # the last two: GPS offset common to the group

    def at(m, p):  # displacement at p by (shift, rotation, scale), the last two as metres at the RMS radius
        x, y = (np.asarray(p) - m.centre) / m.radius
        return np.array([[1, 0, -y, x], [0, 1, x, y]])

    def add(blocks, rhs, sd, rob):
        row = np.zeros((2, n))
        for i, first, blk in blocks:
            row[:, 4 * i + first:4 * i + first + blk.shape[1]] += blk
        A.append(row / sd); B.append(np.asarray(rhs, float) / sd); robust.append(rob)

    by, I = {m.name: m for m in ms}, np.eye(2)
    for t in ties:
        a, b = by[t["a"]], by[t["b"]]
        add([(k[a.name], 0, at(a, t["pa"])), (k[b.name], 0, -at(b, t["pb"]))], t["pb"] - t["pa"], t["sd"], True)
    for (na, nb), ls in links.items():
        for l in ls:
            p, d = np.array([l["x"], l["y"]]), np.array([l["dx"], l["dy"]])
            add([(k[na], 0, at(by[na], p)), (k[nb], 0, -at(by[nb], p + d))], d,
                SIGMA_PATCH / math.sqrt(args.pair_weight * l["score"]), True)
    for m in ms:
        for x, y, dx, dy in patches.get(m.name, []):
            add([(k[m.name], 0, at(m, (x, y)))], (dx, dy), SIGMA_PATCH, True)
        add([(k[m.name], 0, I), (len(ms), 0, -I)], (0, 0), gps[m.name], True)
        add([(k[m.name], 2, I)], (0, 0), 1e-5 if m.name in locked else gps[m.name], False)
    # one weak pull to zero for the whole group: more models must not pull harder against the same patches
    add([(len(ms), 0, I)], (0, 0), SIGMA_PATCH / math.sqrt(args.prior_weight), False)
    A, B, robust = np.array(A), np.array(B), np.array(robust)
    w = np.ones(len(A))
    for _ in range(15):
        W = np.sqrt(w)[:, None, None]
        q, *_ = np.linalg.lstsq((A * W).reshape(-1, n), (B * W[:, 0]).reshape(-1), rcond=None)
        r = np.linalg.norm((A @ q) - B, axis=1)
        w = np.where(robust, 1 / (1 + (r / 3) ** 2), 1.0)
    out = {}
    for m in ms:
        d = q[4 * k[m.name]:4 * k[m.name] + 4]
        r, s = (0.0, 0.0) if m.name in locked else (d[2] / m.radius, d[3] / m.radius)
        out[m.name] = Move(m.centre, d[:2], r, s)
    bad = {n for n, mv in out.items() if abs(mv.s) > MAX_SCALE or abs(mv.r) > MAX_TURN}
    return solve_group(ms, ties, links, patches, args, locked | bad) if bad else out


def group_patches(ms, moves, anchors, args) -> dict:
    """Marking patches that anchor a group of models which already agree with each other (moves): the rule of
    anchor_patches() for all patches of the group together. A marking seen by two models counts once."""
    rows = []
    for m in ms:  # larger models first, as in the mosaic
        for p in anchors[m.name]:
            at = moves[m.name]((p["x"], p["y"]))
            if all(math.dist(at, r[1]) > args.patch / 2 for r in rows if r[0] != m.name):
                rows.append((m.name, at, np.array([p["x"] + p["dx"], p["y"] + p["dy"]]) - at, p))
    keep = np.zeros(len(rows), bool)
    if len(rows) >= args.min_patches:
        d = np.array([r[2] for r in rows])
        keep = np.hypot(*(d - np.median(d, 0)).T) < args.patch_tolerance
        # patches of several models: also ask for a majority, single matches are often wrong (R-248)
        if keep.sum() < args.min_patches or 2 * keep.sum() < len(rows):
            keep[:] = False
    out = {m.name: [] for m in ms}
    for r, ok in zip(rows, keep):
        if ok:
            out[r[0]].append((r[3]["x"], r[3]["y"], r[3]["dx"], r[3]["dy"]))
    return out


def solve_similarity(models, anchors, links, shifts, ties, args):
    """(moves, used patches, groups). Groups of models without shared photos or tie points keep `shifts`."""
    by, used = {m.name: m for m in models}, [t for t in ties if t["use"]]
    moves = {m.name: Move(m.centre, shifts[m.name]) for m in models}
    patches = {m.name: None for m in models}
    groups = []
    for names in components([m.name for m in models], [(t["a"], t["b"]) for t in used] + list(links)):
        tt = [t for t in used if t["a"] in names]
        if not tt:
            continue
        ms = [by[n] for n in names]
        # an overlap is matched as one shift; where photos tie the pair they say more, and the overlap is a check
        tied = {frozenset((t["a"], t["b"])) for t in tt if t["n"] >= args.min_photos}
        ll = {p: l for p, l in links.items() if p[0] in names and frozenset(p) not in tied}
        first = solve_group(ms, tt, ll, {}, args)
        own = {}
        for part in components(names, [tuple(p) for p in tied]):
            own |= group_patches([by[n] for n in part], first, anchors, args)
        moves |= solve_group(ms, tt, ll, own, args)
        patches |= own
        groups.append(names)
    return moves, patches, groups


def reference_field(models, moves, anchors, anchored, linked, ref) -> list[dict]:
    """Displacements that follow the reference (reference_field.py), one per group of models that are tied to each other
    (`linked`: pairs of names). moves: {name: Move}; anchored: {name: marking patches used}. Returns reports with
    "models", "source", shares, and "fields": {name: grid for shifts.json, or None}."""
    import reference_field as rf
    by, groups = {m.name: m for m in models}, []
    for names in components(list(by), linked):
        tiles, maps, patches, moved = [], [], [], []
        for n in names:
            with rasterio.open(by[n].dir / "ground_nearest.labels.tif") as labels:
                t, k = rf.tile_maps(by[n].src, labels, ref, moves[n].affine())
            tiles.append(t); maps.append(k); moved.append(moves[n].d)
            for p in anchors[n]:
                at = moves[n]((p["x"], p["y"]))
                patches.append((*at, *(np.array([p["x"] + p["dx"], p["y"] + p["dy"]]) - at)))
        if sum(len(t) for t in tiles):
            groups.append({"names": names, "tiles": tiles, "places": rf.Places(np.vstack(tiles), np.vstack(maps), patches),
                           "moved": np.mean(moved, 0), "anchored": sum(anchored[n] for n in names) >= 3})
    out = []
    for g in rf.estimate(groups):
        p, fields = g["places"], {}
        for n in g["names"]:
            b = by[n].src.bounds
            q = moves[n]([(b.left, b.top), (b.right, b.top), (b.right, b.bottom), (b.left, b.bottom)])
            fields[n] = g["field"] and rf.to_grid(g["field"], (*(q.min(0) - 40), *(q.max(0) + 40)), p)
        share = lambda k: round(float(p.area[k].sum() / p.area.sum()), 3)
        d = g["field"](p.xy) if g["field"] else np.zeros((1, 2))
        ok = p.matched
        out.append({"models": g["names"], "source": g["source"], "ground_m2": round(float(p.area.sum())), "good_share": share(p.good),
                    "halves_differ_m": [round(float(v), 2) for v in np.percentile(p.halves[ok], [50, 90])] if ok.any() else None,
                    "move_m": [round(float(v), 2) for v in np.percentile(np.linalg.norm(d, axis=1), [50, 100])],
                    "max_gradient": round(rf.gradient(g["field"], p.xy), 4) if g["source"] == "reference" else 0.0,
                    "good_of": {n: round(float(t[p.good[i], 2].sum() / max(t[:, 2].sum(), 1)), 3) for n, t, i in
                                zip(g["names"], g["tiles"], np.split(p.of, np.cumsum([len(t) for t in g["tiles"]])[:-1]))},
                    "fields": fields})
    return out


def lattice_map(f, w: int, h: int, every: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """f(columns, rows) -> (n, 2) for all pixels of a w x h block, computed on every 40th pixel and linear in between."""
    def weights(n):
        k = np.arange(0, n + every, every)
        i = np.arange(n) // every
        a = np.zeros((n, len(k)), np.float64)
        u = (np.arange(n) - k[i]) / every
        a[np.arange(n), i], a[np.arange(n), i + 1] = 1 - u, u
        return k, a
    (kx, ax), (ky, ay) = weights(w), weights(h)
    cc, rr = np.meshgrid(kx, ky)
    v = f(cc.ravel(), rr.ravel())
    return tuple((ay @ v[:, i].reshape(cc.shape) @ ax.T).astype(np.float32) for i in (0, 1))


def resample(m: Model, mv, out: Path, block: int = 2048):
    """Write the raster of m moved by mv (Move, or ModelMove with a field) on the grid of whole multiples of its pixel
    size, block by block."""
    src = m.src
    g = src.transform.a
    b = src.bounds
    q = mv([(b.left, b.top), (b.right, b.top), (b.right, b.bottom), (b.left, b.bottom)])
    bent = not isinstance(mv, Move)
    if bent:
        q = mv([(x, y) for x in np.arange(b.left, b.right + 20, 20) for y in np.arange(b.bottom, b.top + 20, 20)])
    c0, r0 = math.floor(q[:, 0].min() / g), math.floor(-q[:, 1].max() / g)
    w, h = math.ceil(q[:, 0].max() / g) - c0, math.ceil(-q[:, 1].min() / g) - r0
    dst_t = Affine(g, 0, c0 * g, 0, -g, -r0 * g)
    back = None if bent else ~src.transform * ~mv.affine() * dst_t  # destination pixel edges -> source pixel edges

    def bent_back(cols, rows):  # destination pixels -> source pixels, both with centres at whole numbers
        x, y = mv.inverse(np.column_stack(dst_t * (cols + 0.5, rows + 0.5))).T
        return np.column_stack(~src.transform * (x, y)) - 0.5
    prof = {"driver": "GTiff", "width": w, "height": h, "count": 4, "dtype": "uint8", "crs": src.crs, "transform": dst_t,
            "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256, "photometric": "RGB", "alpha": "YES",
            "SPARSE_OK": "TRUE", "BIGTIFF": "IF_SAFER"}
    with rasterio.open(out, "w", **prof) as dst:
        for r in range(0, h, block):
            for c in range(0, w, block):
                bw, bh = min(block, w - c), min(block, h - r)
                if bent:
                    mx, my = lattice_map(lambda i, j: bent_back(i + c, j + r), bw, bh)
                    p = np.array([(mx.min(), my.min()), (mx.max(), my.max())])
                else:
                    p = np.array([back * v for v in ((c, r), (c + bw, r), (c, r + bh), (c + bw, r + bh))])
                x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - 3, 0)
                x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 3, (src.width, src.height))
                if x1 <= x0 or y1 <= y0:
                    continue
                a = src.read(window=Window(x0, y0, x1 - x0, y1 - y0))
                if not a[3].any():
                    continue
                # cv2 puts pixel centres at whole numbers, the affine at halves
                if bent:
                    mx, my = mx - np.float32(x0), my - np.float32(y0)
                    f = lambda img: cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                else:
                    t = Affine.translation(-x0 - 0.5, -y0 - 0.5) * back * Affine.translation(c + 0.5, r + 0.5)
                    f = lambda img: cv2.warpAffine(img, np.array(t[:6]).reshape(2, 3), (bw, bh), borderValue=0,
                                                   flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
                on = (a[3] > 127).astype(np.float32)
                cover = f(on)
                ok = cover > 0.5
                if not ok.any():
                    continue
                res = np.zeros((4, bh, bw), np.uint8)
                for i in range(3):  # weighted by coverage: nothing from outside the image bleeds into its edge
                    v = f(a[i] * on)
                    res[i][ok] = np.clip(np.rint(v[ok] / cover[ok]), 0, 255)
                res[3][ok] = 255
                dst.write(res, window=Window(c, r, bw, bh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--reference", type=Path, help="orthophoto; without it the models stay at the accuracy of GPS")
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
    ap.add_argument("--method", choices=("shift", "similarity"), default="shift")
    ap.add_argument("--min-photos", type=int, default=3, help="similarity: agreeing shared photos that tie two models firmly")
    ap.add_argument("--tie-points", type=Path, help="similarity: tie_points.json of ../signs/locate_v2.py")
    ap.add_argument("--section", help="section name in --tie-points; default: the folder two levels above the models")
    ap.add_argument("--reference-field", action="store_true",
                    help="also bend every group of models smoothly onto the reference, from all visible texture")
    ap.add_argument("--no-apply", action="store_true", help="only write shifts.json")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = [Model(d / "ground" if (d / "ground" / "ground_twoband.tif").exists() else d) for d in args.models]
    models.sort(key=lambda m: -m.n_px)
    if args.reference_field and not args.reference:
        ap.error("--reference-field needs --reference")
    ref = rasterio.open(args.reference) if args.reference else None
    anchors = {m.name: anchor_to_reference(m, ref, args) if ref else [] for m in models}
    links = {}
    for a, b in itertools.combinations(models, 2):
        ls = pair_links(a, b, args)
        if ls:
            links[(a.name, b.name)] = ls
    shifts, resid, wts = solve(models, anchors, links, args)

    similar = args.method == "similarity"
    if similar:
        notes = []
        for m in models:
            m.cams = load_cameras(m, notes)
            at = np.array(list(m.cams.values())) if m.cams else np.argwhere(m.valid)[::97, ::-1] * [RES, -RES] + [m.x0, m.y1]
            m.centre = at.mean(0)
            m.cells = max(1, len(np.unique(np.floor(at / 40), axis=0)))
            m.radius = max(5.0, math.sqrt(((at - m.centre) ** 2).sum(1).mean()))
        ties = photo_ties(models, args.min_photos)
        if args.tie_points:
            top = args.models[0].resolve()
            section = args.section or (top.parent if top.name == "ground" else top).parent.parent.name
            ties += read_tie_points(args.tie_points, section, models, any(m.cams for m in models))
        moves, patches, groups = solve_similarity(models, anchors, links, shifts, ties, args)
        shifts = {n: mv.d for n, mv in moves.items()}

    report = {"reference": args.reference.name if ref else None, "models": [], "links": []}
    for m in models:
        a = anchors[m.name]
        report["models"].append({
            "name": m.name, "ground_m2": round(m.n_px * RES * RES), "marking_patches": len(a),
            "anchored_by": len(anchor_patches(a, args)),
            "patch_shift_median": [round(float(v), 2) for v in np.median([[p["dx"], p["dy"]] for p in a], 0)] if a else None,
            "shift": [round(float(v), 2) for v in shifts[m.name]]})
        if similar:
            own = patches[m.name]
            group = next((g for g in groups if m.name in g), [m.name])
            if own is not None:
                report["models"][-1]["anchored_by"] = len(own)
            report["models"][-1] |= {"transform": moves[m.name].report(), "group": group, "group_anchored_by":
                                     sum(r if patches[n] is None else len(patches[n]) for n, r in
                                         ((n, len(anchor_patches(anchors[n], args))) for n in group))}
    for (na, nb), ls in links.items():
        for l in ls:
            d = shifts[na] - shifts[nb]
            if similar:
                p = np.array([l["x"], l["y"]])
                d = moves[na](p) - moves[nb](p + [l["dx"], l["dy"]]) + [l["dx"], l["dy"]]
            else:
                l = {k: v for k, v in l.items() if k not in ("x", "y")}
            report["links"].append({"a": na, "b": nb, **{k: round(v, 2) for k, v in l.items()},
                                    "residual_m": round(float(np.hypot(d[0] - l["dx"], d[1] - l["dy"])), 2)})
    if similar:
        report |= {"method": "similarity", "notes": notes, "ties": []}
        for a, b, kind in dict.fromkeys((t["a"], t["b"], t["kind"]) for t in ties):
            tt = [t for t in ties if (t["a"], t["b"], t["kind"]) == (a, b, kind)]
            before = [np.linalg.norm(t["pa"] - t["pb"]) for t in tt]
            after = [np.linalg.norm(moves[a](t["pa"]) - moves[b](t["pb"])) for t in tt]
            report["ties"].append({"a": a, "b": b, "kind": kind, "n": len(tt), "used": sum(t["use"] for t in tt),
                                   "before_median_m": round(float(np.median(before)), 3),
                                   "after_median_m": round(float(np.median(after)), 3), "after_max_m": round(float(max(after)), 3)})
    text = json.dumps(report, indent=1)
    if args.reference_field:
        sys.path[:0] = [p for p in [str(Path(__file__).resolve().parents[1])] if p not in sys.path]
        from common.moves import ModelMove
        placed = moves if similar else {m.name: Move((0.0, 0.0), shifts[m.name]) for m in models}
        linked = list(links) + ([(a, b) for g in groups for a, b in zip(g, g[1:])] if similar else [])
        report["reference_field"] = reference_field(models, placed, anchors, {r["name"]: r["anchored_by"] for r in report["models"]}, linked, ref)
        entry = {r["name"]: r for r in report["models"]}
        for g in report["reference_field"]:
            for n, field in g.pop("fields").items():
                entry[n] |= {"field_source": g["source"], "field_good": g["good_of"][n]} | ({"field": field} if field else {})
            del g["good_of"]
        # the raster takes the placement from the file, like the signs
        bent = {n: ModelMove.from_entry(r) for n, r in entry.items() if r.get("field")}
        text = re.sub(r"\[[-\d.,\s]+\]", lambda k: re.sub(r"\s+", " ", k[0]), json.dumps(report, indent=1))  # a row of numbers per line
        for g in report["reference_field"]:
            print(json.dumps({"reference_field": g}))
    else:
        bent = {}
    (args.out / "shifts.json").write_text(text)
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
        place = bent.get(m.name) or (moves[m.name] if similar and not moves[m.name].rigid else None)
        if place:
            resample(m, place, f)
        else:
            subprocess.run(["gdal_translate", "-q", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-a_ullr",
                            str(b.left + dx), str(b.top + dy), str(b.right + dx), str(b.bottom + dy),
                            str(m.dir / "ground_twoband.tif"), str(f)], check=True)
        files.append(str(f))
        cg = m.dir / "cars.geojson"
        if cg.exists():
            for ft in json.loads(cg.read_text())["features"]:
                def mv(c):
                    x, y = to_m.transform(c[0], c[1])
                    return list(to_ll.transform(*(place((x, y)) if place else (x + dx, y + dy))))
                g = ft["geometry"]
                polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
                polys = [[[mv(c) for c in ring] for ring in p] for p in polys]
                g = {"type": "MultiPolygon", "coordinates": polys} if g["type"] == "MultiPolygon" else {"type": "Polygon", "coordinates": polys[0]}
                feats.append({"type": "Feature", "geometry": g, "properties": {**ft.get("properties", {}), "model": m.name}})
    (args.out / "cars.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    # rotated or scaled rasters lie on whole multiples of the pixel size: put the mosaic there too
    g = models[0].src.transform.a
    tap = ["-tr", str(g), str(g), "-tap"] if bent or similar and not all(mv.rigid for mv in moves.values()) else []
    subprocess.run(["gdalbuildvrt", "-q", *tap, str(args.out / "mosaic.vrt"), *files], check=True)
    subprocess.run(["gdal_translate", "-q", "-of", "COG", "-co", "COMPRESS=JPEG", "-co", "QUALITY=88", "-b", "1",
                    "-b", "2", "-b", "3", "-mask", "4", str(args.out / "mosaic.vrt"), str(args.out / "mosaic_5cm.tif")],
                   check=True)
    print(f"wrote {args.out / 'mosaic_5cm.tif'}, {len(feats)} cars")


if __name__ == "__main__":
    main()
