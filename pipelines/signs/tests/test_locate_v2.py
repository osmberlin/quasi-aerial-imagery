"""Synthetic scenes for locate_v2.py: cameras on a street, signs with known position, class, facing and size."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SIGNS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGNS))
from v2 import crossmodel as xm  # noqa: E402
from v2.associate import ClassIndex, Rays, associate  # noqa: E402
from v2.detections import class_of, class_votes, frame_entries  # noqa: E402
from v2.poses import Model, misplaced  # noqa: E402

RNG = np.random.default_rng(3)


def street(n=8, step=6.0, y=0.0):
    return np.column_stack([np.arange(n) * step, np.full(n, y), np.zeros(n)])


def sign(x, y, z, code, facing_deg, size=0.6, reads=None):
    """`reads`: frame -> other class the classifiers name there."""
    return dict(p=np.array([x, y, z], float), code=code, f=math.radians(facing_deg), size=size, reads=reads or {})


def rays_of(cams, signs, noise=0.001, weak=lambda f, k: False, reach=20.0):
    names = sorted({s["code"] for s in signs} | {c for s in signs for c in s["reads"].values()})
    rows = []
    for f, c in enumerate(cams):
        for k, s in enumerate(signs):
            v = s["p"] - c
            dist = np.linalg.norm(v)
            off = abs((math.atan2(-v[1], -v[0]) - s["f"] + math.pi) % (2 * math.pi) - math.pi)
            if dist > reach or off > math.radians(75):
                continue
            d = v / dist + RNG.normal(0, noise, 3)
            ang = 2 * math.atan(s["size"] / 2 / dist)
            V = np.zeros(len(names)); V[names.index(s["reads"].get(f, s["code"]))] = 0.95
            rows.append((c, d / np.linalg.norm(d), ang, ang * max(math.cos(off), 0.2), ang * 881, f, V, weak(f, k), k))
    c, d, ah, aw, bh, fr, V, wk, k = zip(*rows)
    R = Rays(np.array(c), np.array(d), np.array(ah), np.array(aw), np.array(bh), np.full(len(c), 0.8), np.array(fr), np.array(V),
             np.array(wk), np.ones(len(c), bool), [(f"f{f}", {}) for f in fr])
    return R, np.array(k), names


def check_members(R, truth, found):
    for s in found:
        assert len({truth[i] for i in s.members}) == 1, "a sign holds rays of two signs"
        assert len(set(R.frame[s.members])) == len(s.members), "two detections of one photo"


def test_two_signs_on_one_pole_stay_apart():
    R, k, names = rays_of(street(), [sign(20, 4, 1.4, "283", 270), sign(20, 4, 0.75, "1040", 270, size=0.4)])
    out = associate(R)
    assert len(out) == 2
    check_members(R, k, out)
    a, b = sorted(out, key=lambda s: -s.pos[2])
    assert np.linalg.norm(a.pos - [20, 4, 1.4]) < 0.08 and np.linalg.norm(b.pos - [20, 4, 0.75]) < 0.08
    from v2.output import pole_ids
    assert len(set(pole_ids([a.pos[:2], b.pos[:2]], [0.05, 0.05], None))) == 1


def test_front_and_back_are_two_signs():
    """Back to back on a pole beside the street: all rays together span only 155 degrees."""
    R, k, _ = rays_of(street(8), [sign(21, 5, 1.2, "350", 180), sign(21, 5, 1.2, "350", 0)])
    out = associate(R)
    assert len(out) == 2
    check_members(R, k, out)
    assert abs((math.degrees(out[0].facing - out[1].facing) + 180) % 360 - 180) > 90
    from v2.output import pole_ids
    assert len(set(pole_ids([s.pos[:2] for s in out], [0.05, 0.05], None))) == 1


def test_one_sign_facing_the_street_is_not_split():
    R, k, _ = rays_of(street(8), [sign(21, 5, 1.2, "350", 270)])
    out = associate(R)
    assert len(out) == 1 and out[0].angle > 100 and len(out[0].members) == len(k)
    assert abs(math.degrees(out[0].facing) + 90) < 15


def test_class_confusion_does_not_split_a_sign():
    R, k, names = rays_of(street(), [sign(20, 4, 1.4, "283", 270, reads={2: "286", 4: "286"})])
    out = associate(R)
    assert len(out) == 1 and len(out[0].members) == len(k)
    assert names[out[0].votes.argmax()] == "283"


def test_one_to_one_per_photo():
    """Three equal signs in a row 1.2 m apart: every photo shows all three, no ray may be used twice or mixed up."""
    signs = [sign(18 + 1.2 * i, 5, 1.0, "314", 270) for i in range(3)]
    R, k, _ = rays_of(street(), signs)
    out = associate(R)
    assert len(out) == 3
    check_members(R, k, out)
    used = [i for s in out for i in s.members]
    assert len(used) == len(set(used))


def test_weak_boxes_confirm_but_never_create():
    s = [sign(20, 4, 1.4, "283", 270)]
    R, _, _ = rays_of(street(), s, weak=lambda f, k: True)
    assert associate(R) == []
    R, k, _ = rays_of(street(), s, weak=lambda f, k: f not in (2, 4))
    out = associate(R)
    assert len(out) == 1 and len(out[0].members) == len(k)


def test_sigma_covers_the_error():
    err, sd = [], []
    for _ in range(25):
        R, _, _ = rays_of(street(), [sign(20, 5, 1.0, "267", 250)], noise=0.0015)
        s = associate(R)[0]
        err.append(np.linalg.norm(s.pos[:2] - [20, 5])); sd.append(math.sqrt(np.trace(s.cov[:2, :2])))
    assert np.mean(np.array(err) < 2 * np.array(sd)) > 0.9


def test_single_photo_is_placed_by_size_with_a_large_sigma():
    R, _, _ = rays_of(street(1), [sign(8, 3, 1.0, "267", 200, size=0.62)])
    s, = associate(R)
    assert s.single and np.linalg.norm(s.pos - [8, 3, 1.0]) < 1.0
    assert math.sqrt(np.linalg.eigvalsh(s.cov[:2, :2])[-1]) > 1.0


def model(name, cams, anchored=0, frames=None, sec="A"):
    n = len(cams)
    return Model(sec, name, frames or [f"{name}_{i}" for i in range(n)], cams, np.repeat(np.eye(3)[None], n, 0), np.zeros(2), anchored, 1.0, [],
                 cams[:, :2].copy(), np.arange(n) * 2.0)


def two_models(shift, scale=1.0, shared=()):
    codes = ["283", "267", "350", "314", "205"]
    signs = [sign(6 + 9 * i, 4 + (i % 2) * 2, 1.0 + 0.2 * i, c, 270) for i, c in enumerate(codes)]
    A, B = street(9), street(9, y=1.0)
    B[:, 0] += 2.0
    Ra, _, names = rays_of(A, signs)
    Rb, _, _ = rays_of(B, signs)
    ctr = B[:, :2].mean(0)

    def warp(xy):
        return ctr + scale * (xy - ctr) + shift
    Rb.c[:, :2] = warp(Rb.c[:, :2])
    Bm = B.copy(); Bm[:, :2] = warp(B[:, :2])
    fb = [f"b{i}" for i in range(9)]
    ma, mb = model("m0", A, anchored=3), model("m1", Bm, frames=fb)
    if shared:  # photos of A that are also in B
        extra = A[list(shared)].copy(); extra[:, :2] = warp(extra[:, :2])
        mb = model("m1", np.vstack([Bm, extra]), frames=fb + [f"m0_{i}" for i in shared])
        mb.gps = np.vstack([B[:, :2], A[list(shared), :2]])
    lists = []
    for k, R in enumerate((Ra, Rb)):
        lst = associate(R)
        for s in lst:
            s.model = k
        lists.append(lst)
    return [ma, mb], lists, signs


def merged_errors(models, lists, signs):
    adj, ties = xm.align(models, lists, np.zeros(2))
    flat, pos, mod, clusters = xm.merge_signs(models, lists, adj, lambda s: {(s.model, i): i for i in s.members})
    out = [xm.combine(flat, pos, mod, c, adj) for c in clusters]
    return adj, ties, clusters, [min(np.linalg.norm(o[0] - s["p"][:2]) for s in signs) for o in out]


def test_two_models_with_a_shift_become_one_layer():
    models, lists, signs = two_models(np.array([1.6, -0.9]))
    adj, ties, clusters, err = merged_errors(models, lists, signs)
    assert sum(t["kind"] == "sign" for t in ties) >= 4
    assert len(clusters) == len(signs) and all(len(c) == 2 for c in clusters)
    assert max(err) < 0.6  # anchored model +- 0.4 m; the pair agrees far better:
    d = adj.move(1, models[1].centres[:1])[0] - (models[1].centres[0, :2] - [1.6, -0.9]) - adj.p[:2]
    assert np.linalg.norm(d) < 0.35


def test_shared_photos_find_the_scale():
    models, lists, signs = two_models(np.array([0.5, 0.4]), scale=1.04, shared=range(0, 9))
    adj, ties = xm.align(models, lists, np.zeros(2), signs=False)
    # both models share the correction, so look at how well they agree and not at one scale
    gap = adj.move(0, models[0].centres) - adj.move(1, models[1].centres[9:])
    assert np.linalg.norm(gap, axis=1).max() < 0.1
    only_shift, _ = xm.align(models, lists, np.zeros(2), signs=False, similarity=False)
    gap = only_shift.move(0, models[0].centres) - only_shift.move(1, models[1].centres[9:])
    assert np.linalg.norm(gap, axis=1).max() > 0.5


def test_far_apart_models_are_not_tied_by_one_pole():
    """Two signs on one pole are one witness: no constellation."""
    models, lists, _ = two_models(np.array([1.6, -0.9]))
    lists = [[s for s in lst if abs(s.pos[0] - 6) < 3] for lst in lists]
    _, ties = xm.align(models, lists, np.zeros(2))
    assert not [t for t in ties if t["kind"] == "sign"]


def test_misplaced_photos():
    gps = np.column_stack([np.arange(12) * 8.0, np.zeros(12)])
    xy = gps + [1.0, 0.5]
    xy[6] = xy[5]
    bad = misplaced(xy, gps, np.arange(12) * 2.0, [f"c_{i}" for i in range(12)])
    assert bad.tolist() == [i == 6 for i in range(12)]


def row(i, box, conf=0.9, pnx=("no_stop", "DE:283", 0.95), g=("105", "283;283-10", 0.9), yaw=0, u=2700.0, v=1300.0, h=50.0):
    return dict(i=i, yaw=yaw, box=box, det_conf=conf, box_h_px=h, box_w_px=h, erp_uv=[u, v], erp_v_top_bottom=[v - 25, v + 25],
                pnx=pnx[0], pnx_code=pnx[1], pnx_conf=pnx[2], gtsign=[list(g)])


def test_both_detection_formats():
    codes = {"DE:283", "DE:286"}
    old = dict(w=5376, h=2688, det=[row(0, [600, 600, 650, 650])])
    e, = frame_entries(old, codes)
    assert e["win"] == ("283", "p", 0.95) and not e["weak"]
    new = json.loads(json.dumps(old)) | dict(schema=2, det_low=[row(1, [900, 600, 950, 650], conf=0.15, u=3100.0)])
    new["det"][0]["pnx_top5"] = [["no_stop", "DE:283", 0.6], ["no_parking", "DE:286", 0.3]]
    new["det"][0]["pnx_conf"] = 0.6
    a, b = frame_entries(new, codes)
    assert b["weak"] and not a["weak"] and a["votes"]["286"] > 0.1


def test_class_rule_is_the_one_of_locate_signs():
    codes = {"DE:283"}
    d = row(0, [0, 0, 1, 1], pnx=("bad", "", 0.9), g=("1", "220-10", 0.85))
    assert class_of(d, codes) == ("220-10", "g", 0.85)
    d["gtsign"][0][2] = 0.7
    assert class_of(d, codes) is None and sum(class_votes(d, codes).values()) < 0.5


def test_two_views_of_one_sign_in_a_photo_are_one_entry():
    j = dict(w=5376, h=2688, det=[row(0, [1240, 600, 1280, 650], conf=0.7, u=3195.0), row(1, [610, 600, 660, 650], conf=0.6, yaw=45, u=3200.0)])
    e, = frame_entries(j, {"DE:283"})
    assert e["i"] == 1  # the box that is not cut by the edge of its view


@pytest.mark.parametrize("jobs", [1])
def test_command_line(tmp_path, jobs):
    """The whole program on a written scene: files, columns, one sign, a photo that should show it."""
    sys.path.insert(0, str(SIGNS))
    import locate_v2
    sec = tmp_path / "S900"
    cams = street(24, 5.0, 0.0) + np.random.default_rng(1).normal(0, 0.3, (24, 3)) * [1, 1, 0.05]
    p = np.array([60, 5, 1.2])
    txt = sec / "scene/colmap/run/sparse/0/txt"; txt.mkdir(parents=True)
    (sec / "ingest").mkdir(); (sec / "signs/run/det").mkdir(parents=True)
    (txt / "cameras.txt").write_text("1 EQUIRECTANGULAR 5376 2688 1\n")
    from pyproj import Transformer
    ll = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    im, gps, pts = [], ["name,lat,lon,alt_m,capture_unix_s,gap"], []
    Rcw = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # camera x east, y down, z north
    q = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)
    grid = np.array([[x, y, z] for x in (0, 40, 80) for y in (-9, 11) for z in (0.5, 3)], float)
    for i, g in enumerate(grid):
        pts.append(f"{i} {g[0]} {g[1]} {g[2]} 0 0 0 1")

    def uv(X, c):
        d = Rcw @ (X - c); d = d / np.linalg.norm(d)
        return (math.atan2(d[0], d[2]) / 2 / math.pi + 0.5) * 5376, (math.asin(d[1]) / math.pi + 0.5) * 2688, np.linalg.norm(X - c)
    for i, c in enumerate(cams):
        t = -Rcw @ c
        im.append(f"{i + 1} {' '.join(map(str, q))} {t[0]} {t[1]} {t[2]} 1 a_{i:03d}.jpg")
        im.append(" ".join(f"{uv(g, c)[0]} {uv(g, c)[1]} {k}" for k, g in enumerate(grid)))
        lon, lat = ll.transform(400000 + c[0], 5270000 + c[1])
        gps.append(f"a_{i:03d}.JPG,{lat:.8f},{lon:.8f},300,{1000 + 2 * i},")
        u, v, dist = uv(p, c)
        det = []
        if dist < 20 and i != 11:
            half = 25 / 881 / math.pi * 2688
            wide = 50 * max(0.2, abs(p[1] - c[1]) / math.hypot(*(p - c)[:2]))   # the sign faces the street
            r = row(0, [600, 600, 600 + wide, 650], u=u, v=v, h=0.6 / dist * 881)
            r["erp_v_top_bottom"] = [v - half, v + half]
            det = [r]
        (sec / f"signs/run/det/a_{i:03d}.json").write_text(json.dumps(dict(frame=f"a_{i:03d}.jpg", w=5376, h=2688, view=1280, hfov=72.0, det=det)))
    (txt / "images.txt").write_text("# x\n" + "\n".join(im) + "\n"); (txt / "points3D.txt").write_text("\n".join(pts) + "\n")
    (sec / "ingest/photos.csv").write_text("\n".join(gps) + "\n")
    w = tmp_path / "w"; w.mkdir(); (w / "de_road_signs_mapping.csv").write_text("YOLO,traffic_sign\nno_stop,DE:283\n")
    locate_v2.main([str(sec), "--out", str(tmp_path / "o"), "--weights", str(w), "--jobs", str(jobs), "--crs", "EPSG:25832", "--keep-shifts"])
    f, = json.loads((tmp_path / "o/signs.geojson").read_text())["features"]
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(*f["geometry"]["coordinates"])
    assert math.hypot(x - 400060, y - 5270005) < 0.3 and f["properties"]["traffic_sign"] == "DE:283"
    rows = (tmp_path / "o/sign_photos.csv").read_text().splitlines()
    assert any("a_011.jpg,expected_not_seen" in r for r in rows)
    assert {p.name for p in (tmp_path / "o").iterdir()} >= {"signs.geojson", "sign_photos.csv", "tie_points.json", "report.json"}
