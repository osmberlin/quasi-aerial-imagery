#!/usr/bin/env python3
"""One image of a whole survey from the mosaics of its sections, as GeoTIFF and as raster PMTiles.

    survey_tiles.py --mosaics S001/aligned/mosaic_5cm.tif ... --out OUT/name [--signs signs.geojson --icons DIR]

Writes <out>.tif (Cloud Optimized GeoTIFF, CRS of the mosaics, JPEG with a mask) and <out>.pmtiles (EPSG:3857, WebP,
512 px tiles, down to the zoom level of the pixel size). With --signs also <out>-signs.tif and <out>-signs.pmtiles,
in which every sign is drawn as its pictogram with its code beside the street, where the image is empty, and a line leads
to a dot at its position; signs less than 0.5 m apart share one panel. Red: relevant for parking, else blue. Doubtful signs
have an orange frame, a code without a picture gets the one of its first variant (350-10 for 350), else it is written out. In the PMTiles the pictograms keep their size on the
screen (from --sign-zoom on, placed anew per level; dots below it), in the GeoTIFF they are about 2 m large.
With --cars also <out>-cars.pmtiles: one outline per parked car (blue, orange when uncertain, white without a fill
when it may have been driving) and beside the street the time of the visit it was seen in. With --finished the only mosaic is a
finished image: it is used as it is and only the versions with drawings are written.
Later mosaics lie on top of earlier ones where they overlap; there is no blending between sections.
Needs gdalbuildvrt, gdal_translate and, for signs, resvg. Nothing is masked here: number plates stay as they are.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("GDAL_CACHEMAX", "128")
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds

HALF = math.pi * 6378137
TILE = 512
ICON = 40  # px
TEXT = 13  # px for the code below a pictogram
REACH = 400  # px, longest line from a sign to its panel


# --- PMTiles v3 (https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md) ---

def tile_id(z: int, x: int, y: int) -> int:
    """Position on the Hilbert curve, counted over all zoom levels."""
    d, s = (4 ** z - 1) // 3, 2 ** z // 2
    while s > 0:
        rx, ry = int(x & s > 0), int(y & s > 0)
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        x, y = x & (s - 1), y & (s - 1)
        s //= 2
    return d


def varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out + bytes([n]))


def directory(entries) -> bytes:
    """entries: (tile id, offset, length, run length), sorted; run length 0 points to a leaf directory."""
    out = [varint(len(entries))]
    last = 0
    for e in entries:
        out.append(varint(e[0] - last))
        last = e[0]
    out += [varint(e[3]) for e in entries]
    out += [varint(e[2]) for e in entries]
    end = None
    for e in entries:
        out.append(varint(0 if e[1] == end else e[1] + 1))
        end = e[1] + e[2]
    return gzip.compress(b"".join(out), mtime=0)


def write_pmtiles(path: Path, tiles: dict, read, bounds, minzoom: int, maxzoom: int, meta: dict) -> None:
    """tiles: {(z, x, y): key}; read(key) gives the bytes of a tile. bounds in degrees."""
    order = sorted((tile_id(*t), key) for t, key in tiles.items())
    entries, offset = [], 0
    with tempfile.TemporaryFile(dir=path.parent) as body:
        for tid, key in order:
            data = read(key)
            body.write(data)
            entries.append((tid, offset, len(data), 1))
            offset += len(data)
        leaves, root = b"", directory(entries)
        size = 2048
        while len(root) > 16384 - 127:  # the header and the root directory have to fit in the first 16 KB
            leaves, top = b"", []
            for i in range(0, len(entries), size):
                leaf = directory(entries[i:i + size])
                top.append((entries[i][0], len(leaves), len(leaf), 0))
                leaves += leaf
            root, size = directory(top), size * 2
        metadata = gzip.compress(json.dumps(meta).encode(), mtime=0)
        a = 127 + len(root)
        b = a + len(metadata)
        c = b + len(leaves)
        n = len(entries)
        head = b"PMTiles\x03" + b"".join(v.to_bytes(8, "little") for v in (
            127, len(root), a, len(metadata), b, len(leaves), c, offset, n, n, n))
        head += bytes([1, 2, 1, 4, minzoom, maxzoom])  # clustered, gzip directories, tiles as they are, WebP
        e7 = lambda v: round(v * 1e7).to_bytes(4, "little", signed=True)
        w, s, e, nn = bounds
        head += e7(w) + e7(s) + e7(e) + e7(nn) + bytes([min(maxzoom, minzoom + 4)]) + e7((w + e) / 2) + e7((s + nn) / 2)
        assert len(head) == 127
        part = path.with_suffix(".part")
        with open(part, "wb") as f:
            f.write(head + root + metadata + leaves)
            body.seek(0)
            while chunk := body.read(1 << 22):
                f.write(chunk)
        part.replace(path)


# --- signs ---

def load_icons(codes, folders) -> dict:
    """code -> square RGBA pictogram of 128 px."""
    icons = {}
    with tempfile.TemporaryDirectory() as tmp:
        for code in sorted(codes):
            c = code.split(":")[-1]
            base = c.split("-")[0]
            names = [f"DE_{n.replace('.', '_').replace('-', '_')}.svg" for n in (c, base)] + [f"{c}.svg", f"{base}.svg"]
            svg = next((d / n for n in names for d in folders if (d / n).exists()), None)
            if svg is None:  # 350 has no picture of its own, only 350-10 and 350-20 (the two directions)
                stem = "DE_" + base.replace(".", "_")
                svg = next((f for d in folders for f in sorted([*d.glob(f"{stem}_[1-9]0.svg"), *d.glob(f"{base}-[1-9]0.svg")])), None)
            png = Path(tmp) / "icon.png"
            if svg and subprocess.run(["resvg", "-h", "128", str(svg), str(png)], capture_output=True).returncode == 0:
                im = Image.open(png).convert("RGBA")
            else:
                im = Image.new("RGBA", (128, 128), "white")
                draw = ImageDraw.Draw(im)
                draw.rectangle((2, 2, 125, 125), outline="black", width=4)
                size = min(48, int(200 / max(len(c), 1)))
                draw.text((64, 64), c, fill="black", anchor="mm", font=ImageFont.load_default(size))
            im.thumbnail((128, 128), Image.LANCZOS)
            square = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
            square.paste(im, ((128 - im.width) // 2, (128 - im.height) // 2))
            icons[code] = square
    return icons


def stacks(features, crs, near=0.5):
    """[(x, y, [(code, doubtful, parking), ...])]: signs that stand less than `near` metres apart, highest first."""
    x, y = transform("EPSG:4326", crs, *zip(*(f["geometry"]["coordinates"][:2] for f in features))) if features else ([], [])
    out, cells = [], {}
    for i in sorted(range(len(features)), key=lambda i: -(features[i]["properties"].get("height_m") or 0)):
        p = features[i]["properties"]
        cx, cy = int(x[i] // near), int(y[i] // near)
        hit = next((k for a in (-1, 0, 1) for b in (-1, 0, 1) for k in cells.get((cx + a, cy + b), ())
                    if math.hypot(out[k][0] - x[i], out[k][1] - y[i]) < near), None)
        if hit is None:
            cells.setdefault((cx, cy), []).append(len(out))
            out.append((x[i], y[i], []))
            hit = -1
        out[hit][2].append((p["traffic_sign"], bool(p.get("doubtful")), bool(p.get("parking_relevant"))))
    return out


def panel(n: int) -> tuple[int, int]:
    """Half width and half height in px of a panel with n signs."""
    return ICON // 2 + 5, (n * (ICON + TEXT) + 6) // 2


def covered(tif: Path, crs, cell: float):
    """Where the image has data, as a summed-area table on a coarse grid, and the grid."""
    with rasterio.open(tif) as src, WarpedVRT(src, crs=crs, add_alpha=True) as vrt:
        w, h = math.ceil(vrt.width * vrt.res[0] / cell), math.ceil(vrt.height * vrt.res[1] / cell)
        alpha = vrt.read(4, out_shape=(h, w), resampling=Resampling.average) > 0
        table = np.zeros((h + 1, w + 1), np.int32)
        table[1:, 1:] = alpha.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        return table, vrt.bounds.left, vrt.bounds.top, vrt.width * vrt.res[0] / w, vrt.height * vrt.res[1] / h


def place(stacks_, cover, res):
    """[(x, y, panel x, panel y, signs)]: the nearest place for each panel that covers neither the image nor another panel.
    res: metres of the map per pixel of the drawing. Crowded signs choose first."""
    if not stacks_:
        return []
    table, left, top, cw, ch = cover
    rows, cols = table.shape[0] - 1, table.shape[1] - 1
    xy = np.array([s[:2] for s in stacks_])
    crowd = [int((np.abs(xy - p).max(1) < 60 * res).sum()) for p in xy]
    radii = np.arange(36, REACH, 6)
    angles = np.arange(24) * math.pi / 12
    dx, dy = (np.outer(radii, f(angles)).ravel() * res for f in (np.cos, np.sin))
    taken, out = {}, []
    size = 200 * res

    def cells(x0, y0, x1, y1):
        return [(i, j) for i in range(int(x0 // size), int(x1 // size) + 1) for j in range(int(y0 // size), int(y1 // size) + 1)]

    for k in sorted(range(len(stacks_)), key=lambda k: -crowd[k]):
        x, y, signs = stacks_[k]
        hw, hh = (v * res for v in panel(len(signs)))
        cx, cy = x + dx, y + dy
        c0, c1 = (np.clip(np.floor((v - left) / cw).astype(int) + e, 0, cols) for v, e in ((cx - hw, 0), (cx + hw, 1)))
        r0, r1 = (np.clip(np.floor((top - v) / ch).astype(int) + e, 0, rows) for v, e in ((cy + hh, 0), (cy - hh, 1)))
        on_image = table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0]
        gap = 3 * res

        def clear(i):
            box = cx[i] - hw - gap, cy[i] - hh - gap, cx[i] + hw + gap, cy[i] + hh + gap
            return all(box[2] <= o[0] or box[0] >= o[2] or box[3] <= o[1] or box[1] >= o[3] for c in cells(*box) for o in taken.get(c, ()))

        # no empty place near: the one that hides the least of the image
        best = next((i for i in np.flatnonzero(on_image == 0) if clear(i)), None)
        if best is None:
            best = next((i for i in np.argsort(on_image, kind="stable") if clear(i)), 0)
        box = cx[best] - hw, cy[best] - hh, cx[best] + hw, cy[best] + hh
        for c in cells(*box):
            taken.setdefault(c, []).append(box)
        out.append((x, y, float(cx[best]), float(cy[best]), signs))
    return out


def reach_of(placed, res):
    """Boxes (left, bottom, right, top) that hold the panel, the line and the dot of each sign."""
    out = []
    for x, y, px, py, signs in placed:
        hw, hh = (v * res for v in panel(len(signs)))
        e = 6 * res
        out.append((min(px - hw, x) - e, min(py - hh, y) - e, max(px + hw, x) + e, max(py + hh, y) + e))
    return np.array(out).reshape(-1, 4)


def draw_signs(im: Image.Image, items, icons) -> None:
    """items: (x, y, panel x, panel y, signs) in px of the image; lines first, so that they pass under the panels."""
    draw = ImageDraw.Draw(im)
    colour = lambda signs: "#d00000" if any(s[2] for s in signs) else "#1d4ed8"
    for x, y, px, py, signs in items:
        draw.line((x, y, px, py), fill="white", width=4)
        draw.line((x, y, px, py), fill=colour(signs), width=2)
    for x, y, px, py, signs in items:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colour(signs), outline="white")
    font = ImageFont.load_default(10)
    for x, y, px, py, signs in items:
        hw, hh = panel(len(signs))
        x0, y0 = round(px) - hw, round(py) - hh
        draw.rounded_rectangle((x0, y0, x0 + 2 * hw - 1, y0 + 2 * hh - 1), 4, fill="white",
                               outline="#f97316" if any(s[1] for s in signs) else "#666666", width=3 if any(s[1] for s in signs) else 1)
        for k, (code, _, parking) in enumerate(signs):
            top = y0 + 3 + k * (ICON + TEXT)
            icon = icons[code].resize((ICON, ICON), Image.LANCZOS)
            im.paste(icon, (x0 + 5, top), icon)
            text = code.split(":")[-1]
            draw.text((x0 + hw, top + ICON + TEXT // 2), text if len(text) < 9 else text[:8] + "…", fill="#d00000" if parking else "#1d4ed8", anchor="mm", font=font)


# --- parked cars ---

CAR, CAR_UNCERTAIN, CAR_DRIVING = (29, 78, 216), (234, 88, 12), (255, 255, 255)
VISIT_ZOOM = 18  # the time of the visit is written from this zoom level on


def load_cars(path: Path):
    """Outlines [(corners, certain, driving)] and visits [(x, y, text)] in EPSG:3857, and a box (left, bottom, right, top) for each."""
    cars, visits = [], []
    for f in json.loads(path.read_text())["features"]:
        g, p = f["geometry"], f["properties"]
        ring = g["coordinates"][0][:-1] if g["type"] == "Polygon" else [g["coordinates"]]
        x, y = transform("EPSG:4326", "EPSG:3857", *zip(*(c[:2] for c in ring)))
        if g["type"] == "Polygon":
            cars.append((np.column_stack([x, y]), bool(p["certain"]), bool(p.get("driving"))))
        else:
            visits.append((x[0], y[0], p["visit"]))
    return (cars, np.array([[*c.min(0), *c.max(0)] for c, *_ in cars]).reshape(-1, 4),
            visits, np.array([[x, y, x, y] for x, y, _ in visits]).reshape(-1, 4))


def draw_cars(rgba, z, x, y) -> Image.Image | None:
    """The tile with its cars, drawn at twice the size for smooth lines; None when none reaches into it."""
    cars, car_boxes, visits, visit_boxes = G["cars"]
    w, s, e, n = tile_box(z, x, y)
    res = 2 * HALF / TILE / 2 ** z

    def near(b, margin):
        m = margin * res
        return np.flatnonzero((b[:, 0] < e + m) & (b[:, 2] > w - m) & (b[:, 1] < n + m) & (b[:, 3] > s - m))

    here, texts = near(car_boxes, 4), near(visit_boxes, 80) if z >= VISIT_ZOOM else []
    if not len(here) and not len(texts):
        return None
    im = Image.fromarray(rgba if rgba is not None else np.zeros((TILE, TILE, 4), np.uint8))
    # the text lies below the cars, so that it hides none
    draw, font = ImageDraw.Draw(im), ImageFont.load_default(12)
    for i in texts:
        a, b, text = visits[i]
        px, py = (a - w) / res, (n - b) / res
        half = draw.textlength(text, font=font) / 2 + 5
        draw.rounded_rectangle((px - half, py - 9, px + half, py + 9), 4, fill="white", outline="#666666")
        draw.text((px, py), text, fill="#222222", anchor="mm", font=font)
    over = Image.new("RGBA", (2 * TILE, 2 * TILE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(over)
    line = 5 if z >= 19 else 3 if z >= 17 else 1
    for i in here:
        corners, certain, driving = cars[i]
        px = [((a - w) / res * 2, (n - b) / res * 2) for a, b in corners]
        colour = CAR_DRIVING if driving else CAR if certain else CAR_UNCERTAIN
        if not driving:
            draw.polygon(px, fill=(*colour, 90))
        draw.line([*px, px[0], px[1]], fill=(*colour, 255), width=max(1, line - 2) if driving else line, joint="curve")
    return Image.alpha_composite(im, over.resize((TILE, TILE), Image.LANCZOS))


# --- tiles ---

G: dict = {}


def init(tif, boxes, signs, icons, zmax, sign_zoom, quality, tmp, cars=None):
    G.update(boxes=np.array(boxes), signs=signs, cars=cars, icons=icons, zmax=zmax, sign_zoom=sign_zoom, quality=quality, tmp=tmp)
    G["src"] = rasterio.open(tif)
    res = 2 * HALF / TILE / 2 ** zmax
    G["vrt"] = WarpedVRT(G["src"], crs="EPSG:3857", resampling=Resampling.bilinear, add_alpha=True,
                         transform=rasterio.Affine(res, 0, -HALF, 0, -res, HALF), width=TILE * 2 ** zmax, height=TILE * 2 ** zmax)


def tile_box(z, x, y):
    s = 2 * HALF / 2 ** z
    return -HALF + x * s, HALF - (y + 1) * s, -HALF + (x + 1) * s, HALF - y * s


def near_boxes(z, x, y) -> bool:
    w, s, e, n = tile_box(z, x, y)
    b = G["boxes"]
    return bool(((b[:, 0] < e) & (b[:, 2] > w) & (b[:, 1] < n) & (b[:, 3] > s)).any())


def signs_in(z, x, y):
    """Signs that reach into this tile, in its pixels."""
    if z not in G["signs"]:
        return []
    placed, reach = G["signs"][z]
    w, s, e, n = tile_box(z, x, y)
    res = 2 * HALF / TILE / 2 ** z
    near = np.flatnonzero((reach[:, 0] < e) & (reach[:, 2] > w) & (reach[:, 1] < n) & (reach[:, 3] > s))
    return [((p[0] - w) / res, (n - p[1]) / res, (p[2] - w) / res, (n - p[3]) / res, p[4]) for p in (placed[i] for i in near)]


def encode(im: Image.Image) -> bytes:
    f = io.BytesIO()
    im.save(f, "WEBP", quality=G["quality"], method=4)
    return f.getvalue()


def halve(rgba: np.ndarray) -> np.ndarray:
    """Mean of 2 x 2 pixels, weighted by alpha, so that the empty side does not darken the edge."""
    h, w = rgba.shape[0] // 2, rgba.shape[1] // 2
    a = rgba.reshape(h, 2, w, 2, 4).astype(np.float32)
    alpha = a[..., 3:]
    total = alpha.sum((1, 3))
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = np.round((a[..., :3] * alpha).sum((1, 3)) / np.maximum(total, 1))
    out[..., 3] = np.round(total[..., 0] / 4)
    return out


def join(children) -> np.ndarray | None:
    if all(c is None for c in children):
        return None
    big = np.zeros((2 * TILE, 2 * TILE, 4), np.uint8)
    for k, c in enumerate(children):
        if c is not None:
            big[(k // 2) * TILE:(k // 2 + 1) * TILE, (k % 2) * TILE:(k % 2 + 1) * TILE] = c
    return halve(big)


def emit(z, x, y, rgba, put) -> None:
    if rgba is not None:
        put("plain", (z, x, y), encode(Image.fromarray(rgba)))
    if G["signs"]:
        here = signs_in(z, x, y)
        if here:
            im = Image.fromarray(rgba if rgba is not None else np.zeros((TILE, TILE, 4), np.uint8))
            if z >= G["sign_zoom"]:
                draw_signs(im, here, G["icons"])
            else:
                draw = ImageDraw.Draw(im)
                for px, py, *_ in here:
                    draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#d00000", outline="white")
            put("signs", (z, x, y), encode(im))
        elif rgba is not None:
            put("signs", (z, x, y), None)  # same bytes as the plain tile
    if G["cars"]:
        im = draw_cars(rgba, z, x, y)
        if im is not None:
            put("cars", (z, x, y), encode(im))
        elif rgba is not None:
            put("cars", (z, x, y), None)


def build(z, x, y, put) -> np.ndarray | None:
    if not near_boxes(z, x, y):
        return None
    if z == G["zmax"]:
        a = G["vrt"].read(window=((y * TILE, (y + 1) * TILE), (x * TILE, (x + 1) * TILE)))
        rgba = np.ascontiguousarray(a.transpose(1, 2, 0)) if a[3].any() else None
    else:
        rgba = join([build(z + 1, 2 * x + dx, 2 * y + dy, put) for dy in (0, 1) for dx in (0, 1)])
    emit(z, x, y, rgba, put)
    return rgba


class Store:
    """Tiles of one process: one file, and where each tile lies in it."""

    def __init__(self, path):
        self.path, self.f, self.index = str(path), open(path, "wb"), {"plain": {}, "signs": {}, "cars": {}}

    def __call__(self, kind, tile, data):
        if data is None:
            self.index[kind][tile] = self.index["plain"][tile]
        else:
            self.index[kind][tile] = (self.path, self.f.tell(), len(data))
            self.f.write(data)


def subtree(zxy):
    store = Store(Path(G["tmp"]) / "{}-{}-{}.bin".format(*zxy))
    rgba = build(*zxy, store)
    store.f.close()
    return zxy, rgba, store.index


def run(*cmd) -> None:
    subprocess.run([str(c) for c in cmd], check=True, stdout=subprocess.DEVNULL)


def cog(sources, out: Path, tmp: Path, quality: int, jobs: int) -> None:
    vrt = tmp / f"{out.stem}.vrt"
    run("gdalbuildvrt", "-q", "-overwrite", "-resolution", "highest", vrt, *sources)
    part = out.with_suffix(".part.tif")
    run("gdal_translate", "-q", "-of", "COG", "-co", "COMPRESS=JPEG", "-co", f"QUALITY={quality}", "-co", "OVERVIEW_RESAMPLING=AVERAGE",
        "-co", "BIGTIFF=IF_SAFER", "-co", "SPARSE_OK=YES", "-co", f"NUM_THREADS={jobs}", vrt, part)
    part.replace(out)


def sign_raster(like: Path, stacks_, icons, out: Path) -> None:
    """The panels on the grid of `like`, enlarged by the signs at its edge; with a mask."""
    with rasterio.open(like) as src:
        res, t, crs = src.res[0], src.transform, src.crs
        w, h = src.width, src.height
    k = max(1, round(2 / res / ICON))  # pictograms of about 2 m
    placed = place(stacks_, covered(like, crs, 0.4), res * k)
    reach = reach_of(placed, res * k)
    pad = 600 * k
    x0, y0 = t.c - pad * res, t.f + pad * res
    w, h = w + 2 * pad, h + 2 * pad
    profile = dict(driver="GTiff", width=w, height=h, count=3, dtype="uint8", crs=crs, transform=rasterio.Affine(res, 0, x0, 0, -res, y0),
                   tiled=True, blockxsize=512, blockysize=512, compress="DEFLATE", SPARSE_OK=True, BIGTIFF="IF_SAFER")
    step = 1024 * k
    blocks = {}
    for i, (l, b, r, u) in enumerate(reach):
        for c in range(int((l - x0) / res) // step, int((r - x0) / res) // step + 1):
            for j in range(int((y0 - u) / res) // step, int((y0 - b) / res) // step + 1):
                blocks.setdefault((j, c), []).append(i)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(out, "w", **profile) as dst:
        for (j, c), here in sorted(blocks.items()):
            ww, hh = min(step, w - c * step), min(step, h - j * step)
            if j < 0 or c < 0 or ww <= 0 or hh <= 0:
                continue
            im = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
            px = lambda x, y: ((x - x0) / res / k - c * 1024, (y0 - y) / res / k - j * 1024)
            draw_signs(im, [(*px(p[0], p[1]), *px(p[2], p[3]), p[4]) for p in (placed[i] for i in here)], icons)
            a = np.asarray(im).repeat(k, 0).repeat(k, 1)[:hh, :ww]
            win = rasterio.windows.Window(c * step, j * step, ww, hh)
            dst.write(a[..., :3].transpose(2, 0, 1), window=win)
            dst.write_mask(a[..., 3] > 127, window=win)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mosaics", type=Path, nargs="+", required=True, help="RGB GeoTIFFs with a mask, all in one CRS; the last lies on top")
    ap.add_argument("--out", type=Path, required=True, help="path without extension")
    ap.add_argument("--signs", type=Path)
    ap.add_argument("--icons", type=Path, nargs="*", default=[], help="folders with <code>.svg or DE_<code>.svg")
    ap.add_argument("--cars", type=Path, help="GeoJSON in WGS84: polygons with `certain` and optional `driving`, points with `visit` (text)")
    ap.add_argument("--finished", action="store_true", help="the only mosaic is a finished image: do not write it again")
    ap.add_argument("--sign-zoom", type=int, default=18, help="pictograms from this zoom level on, dots for three levels below it")
    ap.add_argument("--minzoom", type=int, default=10)
    ap.add_argument("--maxzoom", type=int, help="default: the level nearest to the pixel size")
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--attribution", default="")
    args = ap.parse_args()
    if args.finished and len(args.mosaics) != 1:
        ap.error("--finished takes exactly one mosaic")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".tiles-") as tmp:
        tmp = Path(tmp)
        plain = args.mosaics[0] if args.finished else args.out.parent / f"{args.out.name}.tif"
        if not args.finished:
            cog(args.mosaics, plain, tmp, args.quality, args.jobs)
        boxes = []
        for m in args.mosaics:
            with rasterio.open(m) as src:
                crs, res = src.crs, src.res[0]
                boxes.append(transform_bounds(src.crs, "EPSG:3857", *src.bounds))
        lat = transform_bounds("EPSG:3857", "EPSG:4326", *boxes[0])[1]
        zmax = args.maxzoom or round(math.log2(2 * HALF / TILE * math.cos(math.radians(lat)) / res))

        signs, icons = {}, {}
        if args.signs:
            features = json.loads(args.signs.read_text())["features"]
            icons = load_icons({f["properties"]["traffic_sign"] for f in features}, args.icons)
            sign_raster(plain, stacks(features, crs), icons, tmp / "signs.tif")
            cog([plain, tmp / "signs.tif"], args.out.parent / f"{args.out.name}-signs.tif", tmp, args.quality, args.jobs)
            merged = stacks(features, "EPSG:3857", 0.5 / math.cos(math.radians(lat)))
            cover = covered(plain, "EPSG:3857", 0.6)
            for z in range(max(args.minzoom, args.sign_zoom - 3), zmax + 1):
                res = 2 * HALF / TILE / 2 ** z
                placed = place(merged, cover, res) if z >= args.sign_zoom else [(x, y, x, y, s) for x, y, s in merged]
                signs[z] = placed, reach_of(placed, res)
                boxes += [tuple(b) for b in signs[z][1]]
                print(f"zoom {z}: {len(placed)} panels or dots", flush=True)

        cars = load_cars(args.cars) if args.cars else None
        if cars:
            boxes += [tuple(b) for b in cars[1]]
        settings = (plain, boxes, signs, icons, zmax, args.sign_zoom, args.quality, tmp, cars)
        init(*settings)
        zsplit = min(zmax, max(args.minzoom, 16))
        n = 2 ** zsplit
        todo = set()
        for w, s, e, t in boxes:
            for x in range(int((w + HALF) / (2 * HALF) * n), int((e + HALF) / (2 * HALF) * n) + 1):
                for y in range(int((HALF - t) / (2 * HALF) * n), int((HALF - s) / (2 * HALF) * n) + 1):
                    todo.add((zsplit, x, y))
        index = {"plain": {}, "signs": {}, "cars": {}}
        level = {}
        with ProcessPoolExecutor(args.jobs, initializer=init, initargs=settings) as pool:
            for i, (t, rgba, part) in enumerate(pool.map(subtree, sorted(todo))):
                level[t[1:]] = rgba
                for kind in index:
                    index[kind].update(part[kind])
                if i % 50 == 0:
                    print(f"{i + 1} of {len(todo)} blocks", flush=True)
        store = Store(tmp / "top.bin")
        for z in range(zsplit - 1, args.minzoom - 1, -1):
            up = {}
            for x, y in {(x // 2, y // 2) for x, y in level}:
                up[x, y] = join([level.get((2 * x + dx, 2 * y + dy)) for dy in (0, 1) for dx in (0, 1)])
                emit(z, x, y, up[x, y], store)
            level = up
        store.f.close()
        for kind in index:
            index[kind].update(store.index[kind])

        files = {}

        def read(key):
            path, offset, length = key
            f = files.setdefault(path, None) or files.__setitem__(path, open(path, "rb")) or files[path]
            f.seek(offset)
            return f.read(length)

        b = np.array(boxes)
        bounds = transform_bounds("EPSG:3857", "EPSG:4326", b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
        for kind, suffix in (("plain", ""), ("signs", "-signs"), ("cars", "-cars")):
            if index[kind] and not (args.finished and kind == "plain"):
                path = args.out.parent / f"{args.out.name}{suffix}.pmtiles"
                write_pmtiles(path, index[kind], read, bounds, args.minzoom, zmax,
                              {"name": path.stem, "type": "overlay", "format": "webp", "attribution": args.attribution})
                print(f"{path}: {len(index[kind])} tiles, zoom {args.minzoom} to {zmax}, {path.stat().st_size / 1e6:.0f} MB")
        for f in files.values():
            f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
