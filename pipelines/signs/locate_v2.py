"""Traffic signs of a whole survey: one precise point per physical sign, and the photos that show it.

    locate_v2.py --out OUT_DIR --weights WEIGHTS SECTION_DIR [SECTION_DIR ...]

Reads per section the detections of detect_classify.py (`signs/run/det`), the COLMAP models
(`scene/colmap/run/<--models>/<k>/txt`), `ingest/photos.csv` and `aligned/shifts.json`; writes signs.geojson,
sign_photos.csv, tie_points.json and report.json to OUT_DIR. Method: README-v2.md.
"""
import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2 import crossmodel as xm  # noqa: E402
from v2 import output as op  # noqa: E402
from v2.checks import split_repeat  # noqa: E402
from v2.associate import ClassIndex, associate, build_rays, drop_ghosts, fold_doubles, learn_sizes, make_sign, tiny  # noqa: E402
from v2.detections import load_pnx_codes, load_run  # noqa: E402
from v2.poses import blind, load_section  # noqa: E402


def gps_offset(crs, lonlat, epoch):
    """Expected offset (m) between WGS 84 as a GPS receiver gives it today and an ETRS89 map: the Eurasian plate has
    moved about 0.9 m since 1989. Zero for other CRSs."""
    if not crs.upper().startswith("EPSG:258"):
        return np.zeros(2)
    tr = Transformer.from_crs("EPSG:9989", "EPSG:7931", always_xy=True)   # ITRF2020 -> ETRF2000
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    a = tr.transform(lonlat[0], lonlat[1], 0.0, epoch)
    return np.array(to_m.transform(a[0], a[1])) - np.array(to_m.transform(*lonlat))


def prepare(job):
    """One section: models, rays and signs per model (runs in a worker process)."""
    scene, models_dir, crs, cache, weights = job
    t0 = time.time()
    models, crs, conv = load_section(scene, scene.name, models_dir, crs, cache)
    det = scene / "signs" / "run" / "det"
    run = load_run(det, load_pnx_codes(weights)) if det.is_dir() else {}
    t1 = time.time()
    classes, rays, signs = ClassIndex(), [], []
    for m in models:
        for f in m.frames:
            for r in run.get(f, {"rows": []})["rows"]:
                for v in r["votes"]:
                    classes.col(v)
    for m in models:
        R = build_rays(m, conv[m.name], run, classes)
        rays.append(R)
        signs.append(associate(R, classes=classes))
    return scene.name, crs, models, rays, signs, classes.names, {f: j["file"] for f, j in run.items()}, (t1 - t0, time.time() - t1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sections", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True, help="folder with de_road_signs_mapping.csv")
    ap.add_argument("--models", default="sparse", help="folder under scene/colmap/run/ with one model per subfolder")
    ap.add_argument("--cache", type=Path, help="folder for parsed poses (default: OUT/cache)")
    ap.add_argument("--crs", help="map CRS for all sections (default: UTM zone of the first section)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--epoch", type=float, default=2026.7, help="year of the photos, for the plate motion since 1989")
    ap.add_argument("--placement", choices=("auto", "present", "adjusted"), default="auto",
                    help="auto: signs of sections with a field in shifts.json stay on it, signs of sections without one keep the placement "
                         "of their present mosaic; present: all keep it; adjusted: all get the new shifts")
    ap.add_argument("--keep-shifts", action="store_const", const="present", dest="placement", help="same as --placement present")
    ap.add_argument("--no-check", action="store_true", help="skip the cross validation on held-out signs")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    clock, t0 = {}, time.time()

    crs = args.crs
    if crs is None:
        crs = load_section(args.sections[0], args.sections[0].name, "-", None, None)[1]
    jobs = [(s, args.models, crs, args.cache or args.out / "cache", args.weights) for s in args.sections]
    if args.jobs > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(args.jobs) as pool:
            res = pool.map(prepare, jobs, chunksize=1)
    else:
        res = [prepare(j) for j in jobs]
    clock["sections"] = time.time() - t0

    # one class index for the survey
    classes = ClassIndex()
    for r in res:
        for n in r[5]:
            classes.col(n)
    K = len(classes.names)
    models, rays, signs, files, sec_time, left_out = [], [], [], [], {}, 0
    for name, _, ms, rs, ss, names, fl, tm in res:
        cols = [classes.ix[n] for n in names]
        sec_time[name] = [round(x, 1) for x in tm]
        for m, R, lst in zip(ms, rs, ss):
            V = np.zeros((len(R.V), K)); V[:, cols] = R.V
            R.V = V
            for s in lst:
                v = np.zeros(K); v[cols] = s.votes
                s.votes, s.model = v, len(models)
            left_out += len(m.misplaced)
            models.append(m); rays.append(R); signs.append(lst); files.append(fl)
    if not models:
        raise SystemExit("no COLMAP models found")

    # class sizes learned from the survey, then every sign solved again with them
    t1 = time.time()
    sizes = learn_sizes([s for lst in signs for s in lst], classes)
    for R, lst in zip(rays, signs):
        # before the class size pulls on them: a wrong size is what gives a ghost away. A sign seen from one place has no
        # size of its own, its distance is only right with the class size
        fine = {id(s) for s in drop_ghosts(R, [s for s in lst if not s.single], sizes)}
        lst[:] = [s for s in lst if s.single or id(s) in fine]
        for k, s in enumerate(lst):
            n = make_sign(R, s.members, s.pos, sizes)
            n.single, n.model, n.tiny = s.single, s.model, tiny(R, s, sizes.get(int(s.votes.argmax())))
            split = np.trace(s.cov[:2, :2]) - np.trace(n.cov[:2, :2])
            if split > 0 and not s.single:    # keep what merge_split added
                n.cov = n.cov + np.diag([split / 2, split / 2, 0])
            lst[k] = n
        lst[:] = fold_doubles(R, drop_ghosts(R, lst, sizes), sizes)
    clock["sizes"] = time.time() - t1

    # shifts between the models
    t1 = time.time()
    ll = np.array(Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(*np.median(np.vstack([m.gps for m in models]), 0)))
    expected = gps_offset(crs, ll, args.epoch)

    pid = [[op.photo_id(m, k) for k in range(len(m.frames))] for m in models]

    def photos_of(s):
        return {pid[s.model][rays[s.model].frame[i]] for i in s.members}

    def box_of(s):
        R = rays[s.model]
        return {pid[s.model][R.frame[i]]: (round(R.ref[i][1]["u"] / 6), round(R.ref[i][1]["v"] / 6)) for i in s.members}
    adj, ties = xm.align(models, signs, expected)
    clock["shifts"] = time.time() - t1
    t1 = time.time()
    check = {} if args.no_check else xm.cross_validate(models, signs, expected, photos_of)
    repeat = {} if args.no_check else split_repeat(rays, signs, [m.times for m in models])
    clock["check"] = time.time() - t1

    # one sign per physical sign
    t1 = time.time()
    flat, pos, mod, clusters = xm.merge_signs(models, signs, adj, box_of)
    place = xm.place_sigma(models, mod, np.array([s.pos[:2] for s in flat]).reshape(-1, 2))
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    detected = [set(fl) for fl in files]
    cams = dict(xyz=np.vstack([np.column_stack([adj.move(i, m.centres), m.centres[:, 2]]) for i, m in enumerate(models)]),
                photo=[p for lst in pid for p in lst], model=np.repeat(np.arange(len(models)), [len(m.frames) for m in models]),
                k=np.concatenate([np.arange(len(m.frames)) for m in models]))
    ran = np.array([models[mm].frames[kk] in detected[mm] for mm, kk in zip(cams["model"], cams["k"])])
    cams = dict(xyz=cams["xyz"][ran], model=cams["model"][ran], k=cams["k"][ran], photo=[p for p, r in zip(cams["photo"], ran) if r])
    cam_tree = cKDTree(cams["xyz"][:, :2])
    used = {(s.model, i) for s in flat for i in s.members}
    by_photo = defaultdict(list)
    for mi, R in enumerate(rays):
        for i in range(len(R.c)):
            by_photo[(mi, int(R.frame[i]))].append((R.d[i], R.ref[i][1], R.V[i], (mi, i) in used))

    out = []
    for cl in clusters:
        cl = sorted(cl, key=lambda k: (flat[k].single, flat[k].cov[0, 0] + flat[k].cov[1, 1]))
        p, rel, tot, W = xm.combine(flat, pos, mod, cl, adj, place)
        w = np.array([W[k] for k in cl])
        f = np.array([flat[k].facing for k in cl]); fw = w / np.array([flat[k].facing_sd for k in cl]) ** 2
        facing = math.atan2((fw * np.sin(f)).sum(), (fw * np.cos(f)).sum())
        height = float((w * [flat[k].pos[2] - flat[k].cam_z for k in cl]).sum() / w.sum()) + op.CAMERA_HEIGHT
        size = float(np.exp((w * np.log([flat[k].size for k in cl])).sum() / w.sum()))
        votes = sum(flat[k].votes * len(flat[k].members) for k in cl)
        votes = votes / max(votes.sum(), 1e-9)
        own = {int(mod[k]): flat[k] for k in cl}
        rows, table = [], {}
        for k in cl:
            s, m = flat[k], models[mod[k]]
            R = rays[mod[k]]
            for i, miss in zip(s.members, s.resid):
                stem, r = R.ref[i]
                rows.append(r)
                fk = R.frame[i]
                dist = float(np.linalg.norm(s.pos - R.c[i]))
                e = dict(section=m.section, model=m.name, frame=files[mod[k]][stem], box=r["box"], yaw=r["yaw"], u=r["u"], v=r["v"], dist=dist,
                         angle=op.view_angle(s.pos, R.c[i], s.facing), status="weak" if r["weak"] else "seen", det_conf=r["conf"], i=r["i"],
                         row=r, stem=stem, miss=float(np.linalg.norm(np.cross(s.pos - R.c[i], R.d[i]))))
                old = table.get(pid[mod[k]][fk])
                if old is None or (old["status"] == "weak" and e["status"] == "seen"):
                    table[pid[mod[k]][fk]] = e
        # photos that should show it
        fsd = min(flat[k].facing_sd for k in cl)
        base_p = np.r_[p, 0.0]
        for q, dist in op.expected_photos(base_p, facing, size, fsd < math.radians(40), cams, cam_tree, set(table)):
            mi, fk = int(cams["model"][q]), int(cams["k"][q])
            relsd = math.sqrt(max(rel.trace() / 2, 0) + (0 if mi in own else min(np.trace(adj.rel_cov(mi, int(mod[c]), p)) / 2 for c in cl)))
            if relsd > 1.0:
                continue
            m = models[mi]
            c = m.centres[fk]
            if mi in own:
                target = own[mi].pos
            else:   # height relative to the camera carries over between models, the zero of z does not
                target = np.r_[adj.unmove(mi, p)[0], c[2] + height - op.CAMERA_HEIGHT]
            r = op.loose_match(target, c, by_photo.get((mi, fk), []), votes, size)
            v = target - c
            if m.frames[fk] in m.dead and blind(m.dead[m.frames[fk]], v):
                continue
            dist = float(np.linalg.norm(v))
            cam_v = m.rots[fk].T @ (v / dist)
            e = dict(section=m.section, model=m.name, frame=files[mi][m.frames[fk]], dist=dist, angle=op.view_angle(target, c, facing), stem=m.frames[fk], miss=None)
            if r is not None:
                e.update(box=r["box"], yaw=r["yaw"], u=r["u"], v=r["v"], status="weak" if r["weak"] else "seen", det_conf=r["conf"], i=r["i"], row=None, loose=True)
            else:
                e.update(box=None, yaw=None, status="expected_not_seen", det_conf=None, i=None, row=None,
                         u=(math.atan2(cam_v[0], cam_v[2]) / (2 * math.pi) + 0.5), v=math.asin(max(-1, min(1, cam_v[1]))) / math.pi + 0.5)
            old = table.get(cams["photo"][q])
            if old is None or (old["status"] == "expected_not_seen" and e["status"] != "expected_not_seen"):
                table[cams["photo"][q]] = e
        code, clf, alt = op.pick_code(rows)
        out.append(dict(p=p, rel=rel, tot=tot, facing=facing, fsd=fsd, height=height, size=size, cl=cl, rows=rows, table=table, code=code, clf=clf, alt=alt,
                        single=all(flat[k].single for k in cl), angle=max(flat[k].angle for k in cl)))
    out.sort(key=lambda o: (o["p"][0], o["p"][1]))
    seen = [{q for q, e in o["table"].items() if e["status"] != "expected_not_seen"} for o in out]
    xy = np.array([o["p"] for o in out]).reshape(-1, 2)
    groups, gsize = op.group_ids([o["code"] for o in out], xy, seen)
    poles = op.pole_ids(xy, [math.sqrt(o["rel"].trace() / 2) for o in out], None)

    feats, rows_csv = [], []
    for sid, o in enumerate(out):
        best = max((e for e in o["table"].values() if e.get("row")), key=lambda e: e["row"]["conf"] * e["row"]["box_h"] * (0.3 if e["row"]["weak"] else 1))
        q, placed = place_of(o["p"], [int(mod[k]) for k in o["cl"]], models, adj, args.placement)
        o["tot"] = o["tot"] + np.outer(q - o["p"], q - o["p"])   # what the present mosaic is probably off counts as uncertainty
        lon, lat = to_ll.transform(float(q[0]), float(q[1]))
        st = Counter(e["status"] for e in o["table"].values())
        n_seen = st["seen"] + st["weak"]
        near = [e for e in o["table"].values() if e["dist"] <= op.EXPECT_RANGE[1] and e["angle"] <= op.EXPECT_ANGLE]
        ratio = sum(e["status"] != "expected_not_seen" for e in near) / len(near) if near else None
        gts = [r for r in o["rows"] if r["win"] and r["win"][1] == "g"]
        miss = [e["miss"] for e in o["table"].values() if e["miss"] is not None]
        secs = sorted({e["section"] for q_, e in o["table"].items() if e["status"] != "expected_not_seen"})
        sm = math.sqrt(o["tot"].trace() / 2)
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 8), round(lat, 8)]}, "properties": {
            "id": sid, "pole_id": poles[sid], "group": groups[sid], "group_size": gsize[sid], "traffic_sign": f"DE:{o['code']}" if o["code"] else "",
            "class_share": round(o["alt"][0][1], 3) if o["alt"] else None,
            "class_alternatives": ";".join(f"DE:{k}={v:.2f}" for k, v in o["alt"][1:4] if v > 0.03),
            "classifier": "GTSIGN-220 ViT" if o["clf"] == "g" else "Panoramax classify_de_road_signs",
            "gtsign_share": round(len(gts) / len(o["rows"]), 2),
            "parking_relevant": o["code"].startswith(op.PARKING),
            "position": "single-view (size)" if o["single"] else "triangulated",
            "placement": placed, "sigma_m": round(sm, 2), "sigma_rel_m": round(math.sqrt(o["rel"].trace() / 2), 2),
            "cov_xx": round(float(o["tot"][0, 0]), 4), "cov_xy": round(float(o["tot"][0, 1]), 4), "cov_yy": round(float(o["tot"][1, 1]), 4),
            "max_ray_angle_deg": round(o["angle"]), "spread_m": round(float(np.median(miss)), 2) if miss else None,
            "facing_deg": round(op.map_deg(o["facing"])), "facing_sigma_deg": round(math.degrees(o["fsd"])),
            "height_m": round(o["height"], 1), "sign_size_m": round(o["size"], 2),
            "n_photos": n_seen, "n_frames": n_seen, "n_detections": len(o["rows"]), "n_expected_not_seen": st["expected_not_seen"],
            "seen_share": None if ratio is None else round(ratio, 2),
            "doubtful": bool(all(flat[k].tiny for k in o["cl"]) or o["single"] and ratio is not None and ratio < 0.34 or n_seen <= 3 and ratio is not None and ratio < 0.25),
            "det_conf_max": max(r["conf"] for r in o["rows"]),
            "models": ",".join(sorted({models[mod[k]].key for k in o["cl"]})), "sections": ",".join(secs),
            "colmap_model": models[mod[o["cl"][0]]].name[1:], "section": best["section"],
            "best_crop": f"crops/{best['stem']}/{best['i']:02d}.jpg",
            "frames": ",".join(sorted({e["stem"] for e in o["table"].values() if e["status"] != "expected_not_seen"}))}})
        for e in sorted(o["table"].values(), key=lambda e: e["dist"]):
            rel_uv = e["status"] == "expected_not_seen"
            rows_csv.append([sid, e["section"], e["model"], e["frame"], e["status"], "" if e["i"] is None else e["i"], "" if e["yaw"] is None else e["yaw"],
                             "" if e["box"] is None else " ".join(map(str, e["box"])), round(e["u"], 4 if rel_uv else 1), round(e["v"], 4 if rel_uv else 1),
                             round(e["dist"], 1), round(e["angle"]), "" if e["det_conf"] is None else e["det_conf"], int(bool(e.get("loose")))])
    (args.out / "signs.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    with open(args.out / "sign_photos.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sign_id", "section", "model", "frame", "status", "det_index", "view_yaw", "box_x1y1x2y2", "erp_u", "erp_v", "distance_m",
                     "viewing_angle_deg", "det_conf", "loose"])
        wr.writerows(rows_csv)
    clock["merge_and_output"] = time.time() - t1

    write_ties(args.out / "tie_points.json", crs, models, adj, ties)
    write_report(args.out / "report.json", args, crs, models, signs, clusters, feats, rows_csv, sizes, classes, expected, adj, ties, check, repeat, sec_time, clock, t0, left_out)
    print(f"{len(feats)} signs from {len(args.sections)} sections in {time.time() - t0:.0f} s -> {args.out / 'signs.geojson'}")


def place_of(p, ms, models, adj, placement):
    """Where a sign is written, and how: "field" (on the reference), "present" (as the present shifts.json puts its
    model, so that it sits on the present mosaic) or "adjusted" (new shifts). `ms`: its models, the best one first."""
    field = [m for m in ms if models[m].field_good is not None]
    if placement == "adjusted" or placement == "auto" and field:
        return p.copy(), "field" if field else "adjusted"
    return adj.unmove((field or ms)[0], p)[0], "present"


def write_ties(path, crs, models, adj, ties):
    """Tie points and adjustment for align_models.py: positions are those of the models with GPS fit only (no placement)."""
    raw = lambda i, xy: models[i].move0.inverse(np.asarray(xy)[:2])
    rows = [dict(kind=x["kind"], model_a=models[x["a"]].key, model_b=models[x["b"]].key,
                 a=[round(float(v), 3) for v in raw(x["a"], x["pa"])], b=[round(float(v), 3) for v in raw(x["b"], x["pb"])],
                 weight=round(x["w"] / x["sd"] ** 2, 3), sigma_m=round(x["sd"], 3), residual_m=round(x["resid"], 3)) for x in ties]
    ms = []
    for i, m in enumerate(models):
        q, r = adj.p[4 * i:4 * i + 4], adj.radius[i]
        ms.append(dict(model=m.key, frames=len(m.frames), anchored_by=m.anchored, shift_present=[round(float(v), 2) for v in m.shift0],
                       centre=[round(float(v), 3) for v in raw(i, adj.centre[i])],
                       shift=[round(float(v), 3) for v in adj.centre[i] + q[:2] - raw(i, adj.centre[i])],
                       rotation_deg=round(math.degrees(m.move0.angle + q[2] / r), 3), scale=round(m.move0.scale * (1 + float(q[3] / r)), 5),
                       sigma_shift_m=round(math.sqrt(np.trace(adj.cov(i, adj.centre[i])) / 2), 2)))
    path.write_text(json.dumps(dict(
        crs=crs, note="a, b: position of one point in the two models after their GPS fit, before any shift. New position of a point x of a model: "
        "centre + shift + scale * R(rotation, counter-clockwise) (x - centre), linearised",
        common_gps_offset=[round(float(v), 2) for v in adj.g], models=ms, ties=rows), indent=1))


def write_report(path, args, crs, models, signs, clusters, feats, rows, sizes, classes, expected, adj, ties, check, repeat, sec_time, clock, t0, left_out):
    P = [f["properties"] for f in feats]
    sig = np.array([p["sigma_m"] for p in P]) if P else np.zeros(1)
    rel = np.array([p["sigma_rel_m"] for p in P]) if P else np.zeros(1)
    st = Counter(r[4] for r in rows)
    bins = {}
    for lo, hi in ((2, 5), (5, 10), (10, 15), (15, 20)):
        c = Counter(r[4] for r in rows if lo <= r[10] < hi and r[11] <= op.EXPECT_ANGLE)
        n = sum(c.values())
        bins[f"{lo}-{hi} m"] = dict(photos=n, seen=round(c["seen"] / n, 3), weak=round(c["weak"] / n, 3), expected_not_seen=round(c["expected_not_seen"] / n, 3)) if n else {}
    path.write_text(json.dumps(dict(
        sections=[s.name for s in args.sections], crs=crs, models=len(models), misplaced_photos_left_out=left_out, models_with_signs=sum(bool(s) for s in signs),
        signs=len(feats), signs_before_merging_models=sum(map(len, signs)), triangulated=sum(p["position"] == "triangulated" for p in P),
        doubtful=sum(p["doubtful"] for p in P), placement=dict(Counter(p["placement"] for p in P)), poles=len({p["pole_id"] for p in P}), in_several_models=sum("," in p["models"] for p in P),
        sigma_m=dict(median=round(float(np.median(sig)), 2), p90=round(float(np.percentile(sig, 90)), 2)),
        sigma_rel_m=dict(median=round(float(np.median(rel)), 2), p90=round(float(np.percentile(rel, 90)), 2)),
        photo_status=dict(st), detection_share_by_distance=bins,
        detection_share_note="share of photos in range and in front of a known sign with a detection; hidden signs count as misses and signs never detected are not in it, so it is not the recall",
        shifts=dict(expected_gps_offset=[round(float(v), 2) for v in expected], common_gps_offset=[round(float(v), 2) for v in adj.g],
                    ties=dict(Counter(x["kind"] for x in ties)), rejected_ties=sum(x["w"] < 0.3 for x in ties),
                    model_sigma_m=dict(median=round(float(np.median([math.sqrt(np.trace(adj.cov(i, adj.centre[i])) / 2) for i in range(len(models))])), 2)),
                    scale_change_percent=dict(largest=round(100 * max(abs(adj.scale(i) - 1) for i in range(len(models))), 1)),
                    groups=len(set(xm.connected(len(models), ties)))),
        held_out_check=check, repeat_with_disjoint_photos=repeat,
        sign_heights_m={classes.names[k]: [round(v[0], 2), round(v[1], 2)] for k, v in sizes.items()},
        seconds={k: round(v, 1) for k, v in clock.items()} | dict(total=round(time.time() - t0, 1), per_section_load_and_associate=sec_time)), indent=1))


if __name__ == "__main__":
    main()
