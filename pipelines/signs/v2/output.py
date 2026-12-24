"""Merged signs -> features, photo table, and the photos that should show a sign but have no detection."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .associate import class_match
from .detections import F_VIEW

CAMERA_HEIGHT = 1.95     # lens above ground (m), only for height_m
POLE_M = 0.6             # signs closer than this in plan share a pole
GROUP_M = 30.0
EXPECT_RANGE = (2.0, 20.0)   # photos in this range ...
EXPECT_ANGLE = 60.0          # ... seeing the face from less than this off its normal ...
EXPECT_BOX = 30.0            # ... with a predicted box at least this high (px, detector view) should have a detection
PARKING = ("283", "286", "290", "314", "315", "325", "1020", "1040", "1042", "1044", "1052", "1053", "1060")
FV = F_VIEW(1280, 72.0)


def map_deg(a):
    """Map azimuth from +x (rad) -> compass degrees."""
    return (90 - math.degrees(a)) % 360


def photo_id(model, k):
    """One photo, also when it belongs to two sections; two photos with one file name differ in position."""
    return f"{model.frames[k]}@{model.gps[k][0]:.0f},{model.gps[k][1]:.0f}"


def view_angle(p, c, facing):
    return math.degrees(abs((math.atan2(c[1] - p[1], c[0] - p[0]) - facing + math.pi) % (2 * math.pi) - math.pi))


def pick_code(rows):
    """Most supported full code of a sign, its classifier, and the alternatives by class."""
    full, by = defaultdict(float), defaultdict(float)
    from .detections import base
    for r in rows:
        w = r["conf"] * float(np.clip(r["box_h"] / 40, 0.3, 2.0)) * (0.3 if r["weak"] else 1.0)
        for name, p in r["votes"].items():
            by[name] += w * p
        if r["win"]:
            full[(r["win"][0], r["win"][1])] += w * r["win"][2]
    tot = max(sum(by.values()), 1e-9)
    alt = sorted(((k, v / tot) for k, v in by.items()), key=lambda x: -x[1])
    if not full:
        return (alt[0][0] if alt else ""), "p", alt
    top = max((sum(v for (c, _), v in full.items() if base(c) == base(code)), code) for code, _ in full)[1]
    code, clf = max(((v, k) for k, v in full.items() if base(k[0]) == base(top)))[1]
    return code, clf, alt


def expected_photos(p, facing, size, facing_ok, cams, tree, skip):
    """Photos (index into cams) in which the face should be large enough to be detected."""
    out = []
    if not facing_ok:
        return out
    for k in tree.query_ball_point(p[:2], EXPECT_RANGE[1]):
        if cams["photo"][k] in skip:
            continue
        c = cams["xyz"][k]
        dist = math.hypot(p[0] - c[0], p[1] - c[1])
        if dist < EXPECT_RANGE[0] or size * FV / dist < EXPECT_BOX or view_angle(p, c, facing) > EXPECT_ANGLE:
            continue
        out.append((k, dist))
    return out


def group_ids(codes, xy, photos):
    """Signs of one code within GROUP_M seen in common photos (D-137)."""
    parent = list(range(len(codes)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    if len(codes) > 1:
        for a, b in cKDTree(xy).query_pairs(GROUP_M):
            if codes[a] == codes[b] and photos[a] & photos[b]:
                parent[root(a)] = root(b)
    ids = {}
    g = [ids.setdefault(root(i), len(ids)) for i in range(len(codes))]
    n = Counter(g)
    return g, [n[x] for x in g]


def pole_ids(xy, sds, model_sets):
    """Signs whose plan positions agree within POLE_M (a little more when both are uncertain) stand on one pole."""
    parent = list(range(len(xy)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    if len(xy) > 1:
        for a, b in cKDTree(xy).query_pairs(1.2):
            lim = min(1.2, max(POLE_M, 1.5 * math.hypot(sds[a], sds[b])))
            if np.linalg.norm(xy[a] - xy[b]) < lim:
                parent[root(a)] = root(b)
    ids = {}
    return [ids.setdefault(root(i), len(ids)) for i in range(len(xy))]


def loose_match(p, model_c, rays_of_photo, votes, size):
    """A detection of this photo that lies where the sign should be, not yet given to it: (row, kind) or None."""
    best = None
    v = p - model_c
    dist = float(np.linalg.norm(v))
    lim = max(math.radians(2.5), 0.6 / dist)
    for d, row, vec, used in rays_of_photo:
        if used:
            continue
        a = math.acos(float(np.clip(d @ v / dist, -1, 1)))
        s = 2 * math.tan(row["ang_h"] / 2) * dist
        if a > lim or not 0.5 < s / size < 2.0:
            continue
        m = float(class_match(vec, votes)[0])
        if m < 0.4:
            continue
        val = m - a / lim
        if best is None or val > best[0]:
            best = (val, row)
    return best[1] if best else None
