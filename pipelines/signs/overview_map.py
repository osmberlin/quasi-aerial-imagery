"""Overview of a sign layer: SVG with the mosaic as background, each sign as its pictogram (or its best crop)
placed outside the street space, code and id below it, and a leader line to the position.

    overview_map.py --mosaic mosaic.tif --signs signs.geojson --run RUN --out overview.svg
                    [--icons DIR ...] [--bbox minx miny maxx maxy] [--width 2400]

The street space is where the mosaic has data (its mask). Pictograms are looked up by code in each `--icons`
folder as `<code>.svg` (e.g. 274.1.svg) or `DE_<code with . and - as _>.svg`, then by the base code; without one
the sign's best crop is used. Writes `<out>` (background embedded) and `<out stem>_bg.jpg` next to it; open the SVG in a browser.
"""
import argparse
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--mosaic", type=Path, required=True)
ap.add_argument("--signs", type=Path, required=True)
ap.add_argument("--run", type=Path, required=True, help="output folder of detect_classify.py (crops/)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--icons", type=Path, nargs="*", default=[])
ap.add_argument("--bbox", type=float, nargs=4, help="window in the mosaic CRS")
ap.add_argument("--width", type=int, default=2400)
ap.add_argument("--icon", type=int, default=34, help="pictogram size in px")
args = ap.parse_args()

src = rasterio.open(args.mosaic)
b = src.bounds
win = args.bbox or [b.left, b.bottom, b.right, b.top]
scale = (win[2] - win[0]) / args.width
w, h = args.width, int((win[3] - win[1]) / scale)
window = rasterio.windows.from_bounds(*win, transform=src.transform)
rgb = src.read([1, 2, 3], window=window, out_shape=(3, h, w), resampling=Resampling.average, boundless=True)
mask = src.read_masks(1, window=window, out_shape=(h, w), resampling=Resampling.nearest, boundless=True) > 0
bg = cv2.cvtColor(np.ascontiguousarray(rgb.transpose(1, 2, 0)), cv2.COLOR_RGB2BGR)
bg[~mask] = 235
bg_path = args.out.with_name(args.out.stem + "_bg.jpg")
cv2.imwrite(str(bg_path), bg, [cv2.IMWRITE_JPEG_QUALITY, 82])
street_dist = distance_transform_edt(~mask)  # px to the nearest street pixel (0 on the street)

to_crs = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)


def icon_for(code: str, crop: Path):
    c = code.replace("DE:", "")
    names = [c, c.replace(".", "_")]
    base = c.split("-")[0]
    names += [base, base.replace(".", "_")]
    for d in args.icons:
        for n in names:
            for f in (d / f"{n}.svg", d / f"DE_{n.replace('.', '_').replace('-', '_')}.svg"):
                if f.exists():
                    return "data:image/svg+xml;base64," + base64.b64encode(f.read_bytes()).decode(), True
    ok, buf = cv2.imencode(".jpg", cv2.imread(str(crop)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), False


S = args.icon
taken = []  # boxes (x0, y0, x1, y1) of placed labels
label_h = S + 26


def free(x, y):
    x0, y0, x1, y1 = x - S / 2 - 3, y - S / 2 - 3, x + S / 2 + 3, y - S / 2 + label_h
    if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
        return False
    if mask[int(y0):int(y1), int(x0):int(x1)].any():
        return False
    return not any(not (x1 < a or x0 > c or y1 < bb or y0 > d) for a, bb, c, d in taken)


feats = json.loads(args.signs.read_text())["features"]
pts = []
for f in feats:
    x, y = to_crs.transform(*f["geometry"]["coordinates"])
    px, py = (x - win[0]) / scale, (win[3] - y) / scale
    if 0 <= px < w and 0 <= py < h:
        pts.append((px, py, f["properties"]))
# place signs in dense areas first, so they get the nearest free spots
pts.sort(key=lambda t: -sum(1 for u in pts if math.hypot(u[0] - t[0], u[1] - t[1]) < 60))

parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" '
         f'viewBox="0 0 {w} {h}" font-family="Helvetica, Arial, sans-serif">',
         f'<image href="data:image/jpeg;base64,{base64.b64encode(bg_path.read_bytes()).decode()}" x="0" y="0" width="{w}" height="{h}"/>']
lines, labels, dots, placed = [], [], [], []
n_svg = 0
for px, py, p in pts:
    spot = None
    for r in range(int(S * 0.9), 400, 6):  # rings of growing radius, 24 directions, nearest free spot wins
        for k in range(24):
            a = 2 * math.pi * k / 24
            x, y = px + r * math.cos(a), py + r * math.sin(a)
            if free(x, y):
                spot = (x, y)
                break
        if spot:
            break
    if spot is None:
        spot = (px + S, py - S)
    x, y = spot
    taken.append((x - S / 2 - 3, y - S / 2 - 3, x + S / 2 + 3, y - S / 2 + label_h))
    placed.append((px, py, p))
    href, is_svg = icon_for(p["traffic_sign"], args.run / p["best_crop"])
    n_svg += is_svg
    col = "#d00000" if p["parking_relevant"] else "#1d4ed8"
    lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="1.2" opacity="0.8"/>')
    frame = "" if is_svg else f' stroke="#555" stroke-dasharray="2 2"'
    labels.append(f'<rect x="{x - S / 2 - 2:.1f}" y="{y - S / 2 - 2:.1f}" width="{S + 4}" height="{label_h:.0f}" fill="white" opacity="0.85" rx="3"{frame}/>'
                  f'<image href="{href}" x="{x - S / 2:.1f}" y="{y - S / 2:.1f}" width="{S}" height="{S}" preserveAspectRatio="xMidYMid meet"/>'
                  f'<text x="{x:.1f}" y="{y + S / 2 + 10:.1f}" font-size="10" text-anchor="middle" fill="{col}">{p["traffic_sign"].replace("DE:", "")}</text>'
                  f'<text x="{x:.1f}" y="{y + S / 2 + 20:.1f}" font-size="8" text-anchor="middle" fill="#444">#{p["id"]}'
                  f'{"" if p["position"] == "triangulated" else " ~"}</text>')
    r = 4 if p["position"] == "triangulated" else 3
    fill = col if p["position"] == "triangulated" else "white"
    dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}" stroke="{col}" stroke-width="1.5"/>')
# hull around each group of two or more signs: their points and their labels (as in OSMCha2's group hulls)
hulls = []
groups = {}
for (px, py, p), box in zip(placed, taken):
    if p.get("group_size", 1) > 1:
        g = groups.setdefault(p["group"], [])
        g += [(px, py), (box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])]
for g, pts_g in groups.items():
    a = np.array(pts_g, float)
    c = a.mean(0)
    a = c + (a - c) * 1.0 + np.sign(a - c) * 6  # a little padding
    try:
        hv = a[ConvexHull(a).vertices]
    except Exception:
        continue
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in hv)
    hulls.append(f'<polygon points="{path}" fill="#f59e0b" fill-opacity="0.14" stroke="#d97706" stroke-width="1.5" '
                 f'stroke-linejoin="round" stroke-dasharray="5 3"/>')
parts += hulls + lines + dots + labels
parts.append(f'<text x="10" y="{h - 12}" font-size="13" fill="#222">{len(pts)} signs; red = parking-relevant; filled dot = '
             f'triangulated, ring and "~" = single view; dashed frame = photo crop (no pictogram); orange hull = signs of one code seen in common frames; {scale:.2f} m/px</text>')
parts.append("</svg>")
args.out.write_text("\n".join(parts))
print(args.out, w, h, "m/px", round(scale, 3), "pictograms", n_svg, "of", len(pts))
