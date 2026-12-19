"""Place detected signs by intersecting rays from COLMAP camera poses; write a GeoJSON point layer (EPSG:4326).

    locate_signs.py --scene SCENE --run RUN --weights WEIGHTS --out signs.geojson [--shifts shifts.json] [--crs EPSG:25832]

SCENE holds `ingest/photos.csv` (GPS per frame) and the COLMAP models `scene/colmap/run/<models>/<k>/txt`
(`--models`, default `sparse-relax`); RUN is the output folder of detect_classify.py. Each model with at least
20 frames is georeferenced as render_ground_ortho.py does it (levelled from the cameras, 2D similarity of the
camera centres to GPS), then moved by its 2D shift from `--shifts` (align_models.py: model name `m<k>`), so the
points match the aligned mosaic. Method and thresholds: README.md.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "4-ground"))
sys.path.insert(0, str(PIPE))
import render_ground_ortho as rgo  # noqa: E402
from common.crs import resolve_crs  # noqa: E402


def same_sign(pc, gcodes):
    """Panoramax code (e.g. 350, 274-30) and GTSIGN codes ('350-10;350-20') name the same sign, ignoring variants."""
    if not pc:
        return False
    return any(g == pc or g.startswith(pc + "-") or pc.startswith(g + "-") for g in gcodes.split(";"))


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--scene", type=Path, required=True)
ap.add_argument("--run", type=Path, required=True, help="output folder of detect_classify.py (with det/)")
ap.add_argument("--weights", type=Path, required=True, help="folder with de_road_signs_mapping.csv")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--models", default="sparse-relax", help="folder under scene/colmap/run/ with one model per subfolder")
ap.add_argument("--shifts", type=Path, help="shifts.json of align_models.py")
ap.add_argument("--crs", help="scene CRS (default: env ORTHO_CRS, else the UTM zone at the median GPS position)")
args = ap.parse_args()
PILOT, RUN, OUTP = args.scene, args.run, args.out

SIGN_H = 0.6          # assumed sign size (m) for single-view distance
GAP_MAX = 0.6         # max closest-approach distance between two rays (m)
RANGE = (1.5, 30.0)   # ray length window (m)
MIN_ANGLE = 4.0       # min horizontal angle between rays (deg)
HEIGHT = (-1.5, 3.5)  # sign height relative to the camera (m)
ATTACH_M = 2.5      # a lone ray joins a triangulated sign of the same class it passes this close to (m)
MIN_BOX_SINGLE = 35 # single-view signs need a box at least this high (px in a 1280 px, 72 deg view: closer than ~17 m)
MERGE_M = 3.0       # final signs of the same code closer than this are one sign (overlapping COLMAP models)
PARKING = ("283", "286", "290", "314", "315", "325", "1020", "1040", "1042", "1044", "1052", "1053", "1060")

ll = {}
for line in (PILOT / "ingest/photos.csv").read_text().splitlines()[1:]:
    p = line.split(",")
    ll[Path(p[0]).stem.lower()] = (float(p[2]), float(p[1]))
CRS = resolve_crs(float(np.median([v[0] for v in ll.values()])), float(np.median([v[1] for v in ll.values()])), args.crs)
to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
gps = {k: to_utm.transform(*v) for k, v in ll.items()}
shifts = {m["name"]: np.array(m["shift"], float) for m in json.loads(args.shifts.read_text())["models"]} if args.shifts else {}

INV = {  # ERP convention -> pixel angles (lon, lat-from-top) back to a camera ray
    "x-right_y-down_z-forward": lambda lo, la: np.array([math.cos(la) * math.sin(lo), math.sin(la), math.cos(la) * math.cos(lo)]),
    "x-right_y-up_z-forward": lambda lo, la: np.array([math.cos(la) * math.sin(lo), -math.sin(la), math.cos(la) * math.cos(lo)]),
    "x-right_y-down_z-backward": lambda lo, la: np.array([math.cos(la) * math.sin(lo), math.sin(la), -math.cos(la) * math.cos(lo)]),
}

# poses: frame stem -> (model k, centre xyz in metres (x, y in CRS, z relative), to_geo dir function)
poses, model_info = {}, {}
for mdir in sorted((p for p in (PILOT / "scene/colmap/run" / args.models).iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
    txt = mdir / "txt"
    if not (txt / "images.txt").exists():
        continue
    images, points = rgo.read_model(txt)
    if len(images) < 20:
        continue
    cam = [l.split() for l in (txt / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")][0]
    conv, err = rgo.pick_convention(images, points, int(cam[2]), int(cam[3]))
    level, linfo = rgo.level_rotation(images)
    names = sorted(n for n in images if Path(n).stem.lower() in gps)
    cen = np.array([level @ images[n][2] for n in names])
    utm = np.array([gps[Path(n).stem.lower()] for n in names])
    s, r2, t2 = rgo.fit_similarity_2d(cen[:, :2], utm)
    sh = shifts.get(f"m{mdir.name}", np.zeros(2))
    resid = np.linalg.norm(s * cen[:, :2] @ r2.T + t2 - utm, axis=1)
    model_info[mdir.name] = dict(frames=len(names), convention=conv, reproj_px=round(err, 2), scale=round(float(s), 4),
                                 gps_resid_m_median=round(float(np.median(resid)), 2), shift=sh.tolist(), level=linfo["method"])
    for n in names:
        rot, _, c, _ = images[n]
        cl = level @ c
        xy = s * r2 @ cl[:2] + t2 + sh
        poses[Path(n).stem] = (mdir.name, np.array([xy[0], xy[1], s * cl[2]]), rot, level, s, r2, conv)


def ray(frame, u, v, w, h):
    k, c, rot, level, s, r2, conv = poses[frame]
    d_cam = INV[conv]((u / w - 0.5) * 2 * math.pi, (v / h - 0.5) * math.pi)
    d = level @ (rot.T @ d_cam)
    d = np.array([*(s * r2 @ d[:2]), s * d[2]])
    return k, c, d / np.linalg.norm(d)


PNX_CODES = {c.strip() for row in open(args.weights / "de_road_signs_mapping.csv").read().splitlines()[1:]
             for c in row.split(",")[1:2] if c.strip().startswith("DE:")}


def key_of(d):
    """Class key for grouping, or None for a reject.

    The Panoramax classifier wins where it is sure (it was right in 56 of 97 hand-checked disagreements, GTSIGN in 22);
    GTSIGN takes over for classes the Panoramax model does not have (220 one-way plates, 626, Zusatzzeichen) and where
    the Panoramax model is unsure.
    """
    gid, gcode, gconf = d["gtsign"][0]
    p_ok = bool(d["pnx_code"]) and d["pnx_conf"] >= 0.5 and not d["pnx"].startswith("bad")
    g_new = not any(("DE:" + g) in PNX_CODES or ("DE:" + g.split("-")[0]) in PNX_CODES for g in gcode.split(";"))
    if p_ok and not (gconf >= 0.8 and g_new):
        return "p" + d["pnx"]
    if d["pnx"].startswith("bad") and not (gconf >= 0.8 and g_new):  # warning lamps, partial and dark crops
        return None
    if gconf >= 0.5:
        return "g" + gid
    return None


def strong(d):
    """A single-view sign is kept only if GTSIGN is sure or both classifiers agree."""
    gid, gcode, gconf = d["gtsign"][0]
    pc = d["pnx_code"].replace("DE:", "").split(",")[0]
    return gconf >= 0.8 or (gconf >= 0.5 and pc and same_sign(pc, gcode))


dets = []
for f in sorted((RUN / "det").glob("*.json")):
    j = json.loads(f.read_text())
    stem = Path(j["frame"]).stem
    if stem not in poses:
        continue
    keep = []
    for d in j["det"]:
        kk = key_of(d)
        if kk is None:
            continue
        k, c, dr = ray(stem, *d["erp_uv"], j["w"], j["h"])
        ang = abs(d["erp_v_top_bottom"][1] - d["erp_v_top_bottom"][0]) / j["h"] * math.pi
        rec = dict(frame=stem, i=d["i"], key=kk, model=k, c=c, d=dr, ang=ang, det=d)
        # same sign seen in two overlapping views of one frame: keep the one with the higher detector confidence
        dup = next((o for o in keep if o["key"] == kk and math.degrees(math.acos(min(1, float(o["d"] @ dr)))) < 2.0), None)
        if dup is None:
            keep.append(rec)
        elif d["det_conf"] > dup["det"]["det_conf"]:
            keep[keep.index(dup)] = rec
    dets.extend(keep)
print(f"{len(dets)} usable detections in {len({d['frame'] for d in dets})} frames; models {model_info}")

# pairwise intersections per class key and model
mids, pair_ids = [], []
by = defaultdict(list)
for i, d in enumerate(dets):
    by[(d["key"], d["model"])].append(i)
for (kk, m), idx in by.items():
    cs = np.array([dets[i]["c"][:2] for i in idx])
    tree = cKDTree(cs)
    for a, b in tree.query_pairs(2 * RANGE[1]):
        i, j = idx[a], idx[b]
        A, B = dets[i], dets[j]
        if A["frame"] == B["frame"]:
            continue
        d1, d2, w0 = A["d"], B["d"], A["c"] - B["c"]
        aa, bb, cc, dd, ee = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w0, d2 @ w0
        den = aa * cc - bb * bb
        if den < 1e-9:
            continue
        t1, t2 = (bb * ee - cc * dd) / den, (aa * ee - bb * dd) / den
        if not (RANGE[0] < t1 < RANGE[1] and RANGE[0] < t2 < RANGE[1]):
            continue
        p1, p2 = A["c"] + t1 * d1, B["c"] + t2 * d2
        h1, h2 = d1[:2] / np.linalg.norm(d1[:2]), d2[:2] / np.linalg.norm(d2[:2])
        if np.linalg.norm(p1 - p2) > GAP_MAX or math.degrees(math.acos(min(1, abs(float(h1 @ h2))))) < MIN_ANGLE:
            continue
        mid = (p1 + p2) / 2
        if not (HEIGHT[0] < mid[2] - (A["c"][2] + B["c"][2]) / 2 < HEIGHT[1]):
            continue
        mids.append(mid)
        pair_ids.append((i, j))

# cluster intersection points (single linkage, 1 m) within one class key; assign each detection once
signs, used = [], set()
if mids:
    mids = np.array(mids)
    tree = cKDTree(mids[:, :2])
    parent = list(range(len(mids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in tree.query_pairs(1.0):
        if dets[pair_ids[a][0]]["key"] == dets[pair_ids[b][0]]["key"]:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for a in range(len(mids)):
        groups[find(a)].append(a)
    for g in sorted(groups.values(), key=len, reverse=True):
        members = {x for a in g for x in pair_ids[a]} - used
        if len({dets[x]["frame"] for x in members}) < 2:
            continue
        used |= members
        pos = np.median(mids[g], axis=0)
        signs.append(dict(pos=pos, members=sorted(members), method="triangulated", n_pairs=len(g),
                          spread_m=round(float(np.median(np.linalg.norm(mids[g][:, :2] - pos[:2], axis=1))), 2)))

# leftovers: distance from apparent size, merged per class key within 2 m
left = []
for i, d in enumerate(dets):
    if i in used:
        continue
    dist = min(RANGE[1], SIGN_H / (2 * math.tan(max(d["ang"], 1e-4) / 2)))
    p = d["c"] + dist * d["d"]
    # a ray that passes within 1 m of a triangulated sign of the same class belongs to it
    near = None
    for s_ in signs:
        if dets[s_["members"][0]]["key"] != d["key"]:
            continue
        v = s_["pos"] - d["c"]
        t = float(v @ d["d"])
        if RANGE[0] < t < RANGE[1] and np.linalg.norm(v[:2] - t * d["d"][:2]) < ATTACH_M:
            near = s_
            break
    if near is not None:
        near["members"].append(i)
        used.add(i)
        continue
    hit = next((L for L in left if L["key"] == d["key"] and np.linalg.norm(L["pos"][:2] - p[:2]) < 2.0), None)
    if hit:
        hit["members"].append(i)
        hit["pos"] = np.mean([dets[x]["c"] + min(RANGE[1], SIGN_H / (2 * math.tan(max(dets[x]["ang"], 1e-4) / 2))) * dets[x]["d"]
                              for x in hit["members"]], axis=0)
    else:
        left.append(dict(key=d["key"], pos=p, members=[i]))
for L in left:
    if not any(strong(dets[x]["det"]) and dets[x]["det"]["box_h_px"] >= MIN_BOX_SINGLE for x in L["members"]):
        continue
    signs.append(dict(pos=L["pos"], members=L["members"], method="single-view (size)", n_pairs=0, spread_m=None))

def sign_code(s_):
    mem = [dets[x] for x in s_["members"]]
    keys = [m["key"] for m in mem]
    kk = max(set(keys), key=keys.count)
    if kk.startswith("g"):
        return "DE:" + gdesc_codes(kk[1:])
    pn = [m["det"]["pnx_code"] for m in mem if "p" + m["det"]["pnx"] == kk]
    return pn[0].split(",")[0] if pn else kk


def gdesc_codes(gid):
    return next((m["det"]["gtsign"][0][1] for m in dets if m["det"]["gtsign"][0][0] == gid), "?").split(";")[0]


# merge signs of the same code closer than MERGE_M (same sign reconstructed in two overlapping models)
signs.sort(key=lambda s_: (s_["n_pairs"], len(s_["members"])), reverse=True)
merged = []
for s_ in signs:
    host = next((m for m in merged if same_sign(sign_code(m).replace("DE:", ""), sign_code(s_).replace("DE:", "")) and np.linalg.norm(m["pos"][:2] - s_["pos"][:2]) < MERGE_M), None)
    if host is None:
        merged.append(s_)
    else:
        host["members"] = sorted(set(host["members"]) | set(s_["members"]))
signs = merged

feats = []
for sid, s in enumerate(signs):
    mem = [dets[x] for x in s["members"]]
    keys = [m["key"] for m in mem]
    kk = max(set(keys), key=keys.count)
    g = [m["det"]["gtsign"][0] for m in mem]
    gid = max({x[0] for x in g}, key=[x[0] for x in g].count)
    gcode = next(x[1] for x in g if x[0] == gid)
    pnx = [m["det"]["pnx_code"] or m["det"]["pnx"] for m in mem]
    pnx_top = max(set(pnx), key=pnx.count)
    code = gcode.split(";")[0] if kk.startswith("g") else (pnx_top.replace("DE:", "") if pnx_top else "")
    lon, lat = to_ll.transform(float(s["pos"][0]), float(s["pos"][1]))
    best = max(mem, key=lambda m: m["det"]["det_conf"] * m["det"]["box_h_px"])
    feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 8), round(lat, 8)]}, "properties": {
        "id": sid, "traffic_sign": f"DE:{code}" if code else "", "stvo_class_numbers": gcode if kk.startswith("g") else "",
        "classifier": "GTSIGN-220 ViT" if kk.startswith("g") else "Panoramax classify_de_road_signs",
        "gtsign_conf_median": round(float(np.median([x[2] for x in g if x[0] == gid])), 3),
        "pnx_code": pnx_top, "pnx_agrees": bool(gcode != "?" and same_sign(pnx_top.replace("DE:", "").split(",")[0], gcode)),
        "parking_relevant": any(code.startswith(p) for p in PARKING),
        "position": s["method"], "intersections": s["n_pairs"], "spread_m": s["spread_m"],
        "n_frames": len({m["frame"] for m in mem}), "n_detections": len(mem),
        "det_conf_max": max(m["det"]["det_conf"] for m in mem),
        "colmap_model": mem[0]["model"], "best_crop": f"crops/{best['frame']}/{best['i']:02d}.jpg",
        "frames": ",".join(sorted({m["frame"] for m in mem})),
        "model_id": "yolo11m_panoramax + GTSIGN-220 vit_gtsign_all_classes + Panoramax/classify_de_road_signs"}})
OUTP.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=0))
(OUTP.with_suffix(".info.json")).write_text(json.dumps(dict(models=model_info, detections=len(dets),
                                                            signs=len(feats), triangulated=sum(1 for s in signs if s["n_pairs"])), indent=1))
print(f"{len(feats)} signs ({sum(1 for s in signs if s['n_pairs'])} triangulated) -> {OUTP}")
