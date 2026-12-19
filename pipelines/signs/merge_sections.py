"""Merge the sign layers of several sections into one GeoJSON (EPSG:4326).

    merge_sections.py --out signs_all.geojson SECTION_DIR [SECTION_DIR ...]

Reads <section>/signs/signs.geojson. Sections overlap, so a sign near a boundary is in two layers: points of
the same sign code closer than --merge-m (default 3 m, the MERGE_M of locate_signs.py) are one sign; the one
seen in more frames is kept and the other's frames are added to it. Each feature gets `section` and a
`group` id unique over all sections (`<section>:<group>`); `id` is renumbered.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("sections", type=Path, nargs="+")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--merge-m", type=float, default=3.0)
ap.add_argument("--crs", default="EPSG:25832", help="metric CRS for distances")
args = ap.parse_args()


def same_sign(a, b):
    a, b = a.replace("DE:", ""), b.replace("DE:", "")
    return bool(a) and (a == b or a.startswith(b + "-") or b.startswith(a + "-"))


to_m = Transformer.from_crs("EPSG:4326", args.crs, always_xy=True)
feats = []
for s in args.sections:
    f = s / "signs" / "signs.geojson"
    if not f.exists():
        print("no layer:", f)
        continue
    for ft in json.loads(f.read_text())["features"]:
        p = ft["properties"]
        p["section"] = s.name
        p["group"] = f"{s.name}:{p.get('group', p['id'])}"
        feats.append(ft)
xy = np.array([to_m.transform(*ft["geometry"]["coordinates"]) for ft in feats]) if feats else np.zeros((0, 2))
order = sorted(range(len(feats)), key=lambda i: -feats[i]["properties"]["n_frames"])
gone, merged_pairs = set(), 0
tree = cKDTree(xy) if len(xy) else None
for i in order:
    if i in gone:
        continue
    for j in tree.query_ball_point(xy[i], args.merge_m):
        if j == i or j in gone:
            continue
        a, b = feats[i]["properties"], feats[j]["properties"]
        if a["section"] == b["section"] or not same_sign(a["traffic_sign"], b["traffic_sign"]):
            continue
        frames = sorted(set(a["frames"].split(",")) | set(b["frames"].split(",")))
        a["frames"], a["n_frames"] = ",".join(frames), len(frames)
        a["also_in_section"] = ",".join(sorted(set(filter(None, a.get("also_in_section", "").split(","))) | {b["section"]}))
        gone.add(j)
        merged_pairs += 1
out = [feats[i] for i in range(len(feats)) if i not in gone]
for k, ft in enumerate(out):
    ft["properties"]["id"] = k
args.out.write_text(json.dumps({"type": "FeatureCollection", "features": out}))
print(f"{len(out)} signs from {len(args.sections)} sections ({merged_pairs} duplicates at section boundaries merged) -> {args.out}")
