#!/usr/bin/env python3
"""Download the Baden-Württemberg orthophoto (LGL-BW DOP20, open data WMS, no login) for a window into a
GeoTIFF in the scene CRS, as a visual reference in Baden-Württemberg (the counterpart of fetch_ign_ortho.py).

The WMS serves EPSG:25832 directly, so for scenes in that CRS tiles are requested on the target grid and
not warped. Other CRSs are fetched in EPSG:25832 and warped.

    fetch_lgl_dop.py --crs EPSG:25832 --bbox E0 N0 E1 N1 --output dop.tif [--gsd 0.2]
    fetch_lgl_dop.py --like ground_nearest.tif --output dop.tif      # window and CRS of an existing raster

Licence: Datenlizenz Deutschland - Namensnennung - Version 2.0. Attribution: "LGL-BW (year), dl-de/by-2-0,
www.lgl-bw.de". The image year is not in the WMS; it is written as "unknown" into the GeoTIFF tags.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

WMS = "https://owsproxy.lgl-bw.de/owsproxy/ows/WMS_LGL-BW_ATKIS_DOP_20_C"
LAYER = "IMAGES_DOP_20_RGB"
WORK_CRS = "EPSG:25832"
TILE_PX = 2000  # the service allows 15000; smaller tiles retry cheaper


def get_tile(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> np.ndarray:
    query = urllib.parse.urlencode({
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": LAYER, "STYLES": "", "CRS": WORK_CRS,
        "BBOX": f"{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}", "WIDTH": w, "HEIGHT": h, "FORMAT": "image/png",
    })
    req = urllib.request.Request(f"{WMS}?{query}", headers={"User-Agent": "quasi-aerial-imagery-fetch-dop"})
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(req, timeout=120).read()
            return np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        except Exception as exc:  # network error or an XML error document instead of an image
            if attempt == 2:
                raise SystemExit(f"WMS failed for {x0:.0f},{y0:.0f}: {exc}")
            time.sleep(5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crs", default=os.environ.get("ORTHO_CRS"), help="scene CRS of the output (default: env ORTHO_CRS)")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("E0", "N0", "E1", "N1"), help="window in the scene CRS, metres")
    ap.add_argument("--like", type=Path, help="raster whose CRS and bounds define the window")
    ap.add_argument("--gsd", type=float, default=0.2, help="pixel size in metres (the source is 0.2 m)")
    ap.add_argument("--margin", type=float, default=0.0, help="widen the window by this many metres")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-pixels", type=int, default=60_000_000)
    args = ap.parse_args()
    if args.like:
        with rasterio.open(args.like) as src:
            crs, bbox = src.crs.to_string(), tuple(src.bounds)
    elif args.bbox and args.crs:
        crs, bbox = args.crs, tuple(args.bbox)
    else:
        ap.error("give --like, or --bbox with --crs (or env ORTHO_CRS)")
    g = args.gsd
    e0, n0, e1, n1 = bbox[0] - args.margin, bbox[1] - args.margin, bbox[2] + args.margin, bbox[3] + args.margin
    direct = rasterio.crs.CRS.from_user_input(crs) == rasterio.crs.CRS.from_user_input(WORK_CRS)
    if direct:  # request the target grid itself, snapped to whole pixels
        sx0, sy0 = math.floor(e0 / g) * g, math.floor(n0 / g) * g
        sx1, sy1 = math.ceil(e1 / g) * g, math.ceil(n1 / g) * g
    else:
        sx0, sy0, sx1, sy1 = transform_bounds(crs, WORK_CRS, e0, n0, e1, n1, densify_pts=21)
        sx0, sy0 = math.floor((sx0 - 3 * g) / g) * g, math.floor((sy0 - 3 * g) / g) * g
        sx1, sy1 = sx1 + 3 * g, sy1 + 3 * g
    w_src, h_src = int(round((sx1 - sx0) / g)), int(round((sy1 - sy0) / g))
    sy1 = sy0 + h_src * g
    if w_src * h_src > args.max_pixels:
        raise SystemExit(f"{w_src} x {h_src} px is more than --max-pixels {args.max_pixels}; use a smaller window")
    img = np.zeros((h_src, w_src, 3), np.uint8)
    for ty in range(0, h_src, TILE_PX):
        for tx in range(0, w_src, TILE_PX):
            w, h = min(TILE_PX, w_src - tx), min(TILE_PX, h_src - ty)
            x0, x1 = sx0 + tx * g, sx0 + (tx + w) * g
            y1, y0 = sy1 - ty * g, sy1 - (ty + h) * g
            img[ty:ty + h, tx:tx + w] = get_tile(x0, y0, x1, y1, w, h)
    print(f"downloaded {w_src} x {h_src} px in {WORK_CRS}")

    if direct:
        out, transform, w_out, h_out = np.moveaxis(img, 2, 0), from_origin(sx0, sy1, g, g), w_src, h_src
    else:
        w_out, h_out = int(math.ceil((e1 - e0) / g)), int(math.ceil((n1 - n0) / g))
        transform = from_origin(e0, n1, g, g)
        out = np.zeros((3, h_out, w_out), np.uint8)
        reproject(np.moveaxis(img, 2, 0), out, src_transform=from_origin(sx0, sy1, g, g), src_crs=WORK_CRS,
                  dst_transform=transform, dst_crs=crs, resampling=Resampling.bilinear)
    with rasterio.open(args.output, "w", driver="GTiff", width=w_out, height=h_out, count=3, dtype="uint8", crs=crs,
                       transform=transform, compress="deflate", photometric="RGB", tiled=True) as dst:
        dst.write(out)
        dst.update_tags(source=f"LGL-BW WMS {LAYER}", licence="dl-de/by-2-0, www.lgl-bw.de", image_year="unknown")
    print(f"{args.output}: {w_out} x {h_out} px, {crs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
