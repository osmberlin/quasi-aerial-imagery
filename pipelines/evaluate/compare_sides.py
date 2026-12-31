#!/usr/bin/env python3
"""Exploration: compare a car layer with the Lörrach parking count per edge AND side, for each count period.

The count app's edges (GeoJSON, `id` = "<start node>-<end node>", geometry in edge direction) and a read-only download
of the count database (entries.json) give left/right counts (car, van, lorry/bus) per period. A car of the layer
belongs to the nearest edge if it lies within MAXD m and projects inside the edge, at least END m from its ends; its
side is the sign of the cross product with the edge direction. Only edges that the photo track covers to at least
80 % are compared.

The layer must hold the cars of the counted visit only; a layer over all days is compared with one visit here (R-311).

    compare_sides.py EDGES.geojson ENTRIES.json LAYER_FILE_NAME [MAXD] [END] [DATA_DIR]
"""
import glob, json, sys
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

edges_f, entries_f, layer = sys.argv[1:4]
MAXD = float(sys.argv[4]) if len(sys.argv) > 4 else 9.0
END = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
R = sys.argv[6] if len(sys.argv) > 6 else "data/2026-09-loerrach-max2"
t = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
KS = ("pkw", "kleintransporter", "lkw_bus")

C = []
for f in sorted(glob.glob(f"{R}/sections/S0*/cars-explore-2026-12-31/{layer}")):
    for ft in json.load(open(f))["features"]:
        if ft["properties"].get("kind", "car") != "car":
            continue
        g = ft["geometry"]; ring = g["coordinates"][0][0] if g["type"] == "MultiPolygon" else g["coordinates"][0]
        C.append(np.mean([t.transform(*q) for q in ring[:-1]], 0))
C = np.array(C)
keep = np.ones(len(C), bool)
for i, j in sorted(cKDTree(C).query_pairs(1.5)):
    if keep[i] and keep[j]:
        keep[j] = False
C = C[keep]
import rasterio  # noqa: E402
LAB = []
for f in sorted(glob.glob(f"{R}/sections/S0*/models/m*/ground/base.labels.tif")):
    sec = f.split("/sections/")[1].split("/")[0]; m = f.split("/models/")[1].split("/")[0]
    sj = json.load(open(f"{R}/sections/{sec}/aligned/shifts.json"))
    sh = {x["name"]: x["shift"] for x in sj["models"]}.get(m)
    if sh is not None:
        LAB.append((rasterio.open(f), np.array(sh)))


def rendered(pts):
    """True where some model's base raster has a label (the ground was rendered there)."""
    ok = np.zeros(len(pts), bool)
    for src, sh in LAB:
        b = src.bounds; q = pts - sh
        inb = (q[:, 0] > b.left) & (q[:, 0] < b.right) & (q[:, 1] > b.bottom) & (q[:, 1] < b.top) & ~ok
        if inb.any():
            v = np.array([x[0] for x in src.sample(q[inb], indexes=1)])
            ok[np.flatnonzero(inb)[v > 0]] = True
    return ok

counts = {x["id"].split("/", 1)[-1]: x["data"]["periods"] for x in json.load(open(entries_f)) if not x["id"].startswith("_meta")}
E = []
for ft in json.load(open(edges_f))["features"]:
    eid = str(ft["properties"]["id"])
    if not ft["geometry"]:
        continue
    L = np.array([t.transform(*q) for q in ft["geometry"]["coordinates"]])
    E.append((eid, L))

# assign every car to its nearest edge segment
segs = []
for k, (eid, L) in enumerate(E):
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
    for a, b, c0, c1 in zip(L[:-1], L[1:], cum[:-1], cum[1:]):
        n = max(1, int(np.ceil((c1 - c0) / 20)))  # short pieces: candidates are found by the middle of a piece
        for i in range(n):
            segs.append((k, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, c0 + (c1 - c0) * i / n, cum[-1]))
A = np.array([s[1] for s in segs]); B = np.array([s[2] for s in segs])
mid = cKDTree((A + B) / 2)
got = {k: [0, 0] for k in range(len(E))}
for p in C:
    best = None
    for si in mid.query_ball_point(p, MAXD + 11):
        k, a, b, c0, tot = segs[si]
        d = b - a; l2 = d @ d
        if l2 < 1e-9:
            continue
        u = np.clip((p - a) @ d / l2, 0, 1); q = a + u * d; dist = np.linalg.norm(p - q)
        s = c0 + u * np.sqrt(l2)
        if dist <= MAXD and END <= s <= tot - END and (best is None or dist < best[0]):
            best = (dist, k, np.sign(d[0] * (p - a)[1] - d[1] * (p - a)[0]))
    if best:
        got[best[1]][0 if best[2] > 0 else 1] += 1   # left = positive cross product
rows = []
for k, (eid, L) in enumerate(E):
    tot = np.linalg.norm(np.diff(L, axis=0), axis=1).sum()
    dense = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 5))) for a, b in zip(L[:-1], L[1:])])
    if eid not in counts:
        continue
    cov = float(rendered(dense).mean())
    rows.append({"edge": eid, "length": round(float(tot)), "coverage": round(cov, 2), "ours_left": got[k][0], "ours_right": got[k][1],
                 "periods": {p: {s: (None if all(v[s].get(c) is None for c in KS) else sum(v[s].get(c) or 0 for c in KS)) for s in ("left", "right")}
                             for p, v in counts[eid].items()}})
json.dump(rows, open(f"{R}/counts-2026-12-31/sides_{layer.split('.')[0]}.json", "w"))
cov = [r for r in rows if r["coverage"] >= 0.8]
for per in ("sunday", "midday", "evening", "period_4", "period_5"):
    o, c = [], []
    for r in cov:
        v = r["periods"].get(per)
        if not v:
            continue
        for s in ("left", "right"):
            if v[s] is not None:
                o.append(r[f"ours_{s}"]); c.append(v[s])
    if len(c) < 10:
        continue
    o, c = np.array(o), np.array(c); d = o - c
    m, z = c >= 3, c == 0
    print(f"{per}: sides {len(c)}, counted {c.sum()}, ours {o.sum()}; sides with 3+ cars ({m.sum()}): within ±1 {np.mean(np.abs(d[m]) <= 1):.0%}, "
          f"MAE {np.abs(d[m]).mean():.2f}, bias {d[m].mean():+.2f}; summed error / count {np.abs(d).sum() / c.sum():.0%}; "
          f"false cars per empty side {o[z].mean():.2f}; all sides within ±1 {np.mean(np.abs(d) <= 1):.0%} (no car at all: {np.mean(c <= 1):.0%})")
print("cars", len(C), "edges", len(E), "covered", len(cov))
