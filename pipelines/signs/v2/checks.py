"""Checks of sign layers: duplicates in any GeoJSON layer, and how well split photo sets repeat a position.

    python -I v2/checks.py LAYER.geojson [LAYER.geojson ...]      duplicates per layer
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


def duplicates(path, radius=5.0, front=60.0, crs="EPSG:25832", facing=None):
    """Pairs of the same code within `radius` m, all and facing the same way. The present layer has no facing: pass
    `facing` (one angle per feature) to compare it on equal terms."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    fs = json.loads(Path(path).read_text())["features"]
    if len(fs) < 2:
        return dict(signs=len(fs), pairs=0, pairs_same_facing=0)
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xy = np.array([to_m.transform(*f["geometry"]["coordinates"]) for f in fs])
    fac = facing if facing is not None else [f["properties"].get("facing_deg") for f in fs]
    code = [f["properties"]["traffic_sign"].split(",")[0] for f in fs]
    pairs = [(a, b) for a, b in cKDTree(xy).query_pairs(radius) if code[a] == code[b]]
    same = [p for p in pairs if fac[p[0]] is not None and fac[p[1]] is not None and abs((fac[p[0]] - fac[p[1]] + 180) % 360 - 180) < front]
    return dict(signs=len(fs), pairs=len(pairs), pairs_same_facing=len(same), list=same)


def split_repeat(rays, signs, times, gap_s=60.0):
    """Each sign solved twice from disjoint photos: (a) every other photo, (b) photos of two passes at least `gap_s`
    apart. Returns the distances (m) and the distance expected from the covariances. Only signs with at least two
    photos per half and a horizontal angle over 15 degrees in each half count."""
    from .associate import make_sign
    out = dict(alternate=[], passes=[])
    for R, lst, tm in zip(rays, signs, times):
        for s in lst:
            if s.single or len(s.members) < 4:
                continue
            mem = sorted(s.members, key=lambda i: tm[R.frame[i]])
            tt = np.array([tm[R.frame[i]] for i in mem])
            splits = [("alternate", mem[::2], mem[1::2])]
            k = int(np.argmax(np.diff(tt)))
            if np.diff(tt)[k] > gap_s:
                splits.append(("passes", mem[:k + 1], mem[k + 1:]))
            for name, a, b in splits:
                if min(len(a), len(b)) < 2:
                    continue
                A, B = make_sign(R, a, s.pos), make_sign(R, b, s.pos)
                if min(A.angle, B.angle) < 15:
                    continue
                d = A.pos[:2] - B.pos[:2]
                C = A.cov[:2, :2] + B.cov[:2, :2]
                out[name].append((float(np.linalg.norm(d)), math.sqrt(float(np.trace(C)))))
    res = {}
    for k, v in out.items():
        v = np.array(v).reshape(-1, 2)
        res[k] = dict(n=len(v)) if not len(v) else dict(
            n=len(v), distance_median_m=round(float(np.median(v[:, 0])), 3), distance_p90_m=round(float(np.percentile(v[:, 0], 90)), 3),
            expected_rms_m=round(float(np.median(v[:, 1])), 3), within_2_sigma=round(float((v[:, 0] < 2 * v[:, 1]).mean()), 2))
    return res


if __name__ == "__main__":
    for f in sys.argv[1:]:
        r = duplicates(f)
        print(f, {k: v for k, v in r.items() if k != "list"})
