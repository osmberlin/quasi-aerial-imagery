"""align_models.py: synthetic street models with known shift, rotation and scale (no photos, no COLMAP)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import align_models as am

X0, Y0, GSD = 400000.0, 5275000.0, 0.05
CRS = "EPSG:25832"
SCRIPT = Path(__file__).resolve().parents[1] / "align_models.py"


def options(**kw):
    return argparse.Namespace(**{**dict(patch=8.0, min_patches=3, patch_tolerance=0.8, pair_weight=4.0, prior_weight=0.05,
                                        min_photos=3), **kw})


def camera_model(name, frames, true_xy, move):
    """A model whose GPS fit put its cameras at the inverse of `move`."""
    m = argparse.Namespace(name=name, cams=dict(zip(frames, unmove(move, true_xy))), n_px=1)
    at = np.array(list(m.cams.values()))
    m.centre, m.radius = at.mean(0), float(np.sqrt(((at - at.mean(0)) ** 2).sum(1).mean()))
    m.cells = max(1, len(np.unique(np.floor(at / 40), axis=0)))
    return m


def unmove(mv, xy):
    return (np.asarray(xy) - mv.c - mv.d) @ np.linalg.inv(mv.matrix).T + mv.c


def street(n=60, step=5.0):
    s = np.arange(n) * step
    return np.c_[X0 + s, Y0 + 15 * np.sin(s / 60)], [f"f{i:03d}.jpg" for i in range(n)]


def solve(ms, links=None, anchors=None, ties=None, **kw):
    args = options(**kw)
    anchors = {m.name: [] for m in ms} | (anchors or {})
    links = links or {}
    shifts, _, _ = am.solve(ms, anchors, links, args)
    ties = am.photo_ties(ms, args.min_photos) if ties is None else ties
    return (*am.solve_similarity(ms, anchors, links, shifts, ties, args), shifts)


def test_shared_photos_close_the_gap():
    xy, f = street()
    mid = xy.mean(0)
    a = camera_model("m0", f[:36], xy[:36], am.Move(mid))
    b = camera_model("m1", f[24:], xy[24:], am.Move(mid, (0.8, -0.6), 0.004, 0.012))
    # every third shared photo takes no part and is checked
    held = f[24:36:3]
    left = argparse.Namespace(**{**vars(b), "cams": {k: v for k, v in b.cams.items() if k not in held}})
    moves, _, groups, shifts = solve([a, left])
    assert groups == [["m0", "m1"]]
    gap = lambda f_a, f_b: np.median([np.linalg.norm(f_a(a.cams[k]) - f_b(b.cams[k])) for k in held])
    assert gap(lambda p: p + shifts["m0"], lambda p: p + shifts["m1"]) > 0.6
    assert gap(moves["m0"], moves["m1"]) < 0.12


def test_misplaced_photos_are_left_out():
    xy, f = street()
    a = camera_model("m0", f[:36], xy[:36], am.Move(xy.mean(0)))
    b = camera_model("m1", f[24:], xy[24:], am.Move(xy.mean(0), (0.5, 0.5)))
    for k in f[26:29]:
        b.cams[k] = b.cams[k] + [4.0, 3.0]
    used = {t["photo"] for t in am.photo_ties([a, b], 3)}
    assert used == set(f[24:36]) - set(f[26:29])


def test_single_shared_photo_is_not_trusted():
    xy, f = street()
    a = camera_model("m0", f[:31], xy[:31], am.Move(xy.mean(0)))
    b = camera_model("m1", f[30:], xy[30:], am.Move(xy.mean(0), (2.0, 0.0)))
    moves, _, groups, _ = solve([a, b])
    assert groups == [] and moves["m1"].rigid and not moves["m1"].d.any()


def patch(p, d):
    return {"x": p[0], "y": p[1], "dx": d[0], "dy": d[1], "score": 0.6, "ratio": 1.5}


def test_patches_of_several_models_anchor_the_group():
    """One or two patches per model are too few alone; together they agree. A wild one is left out."""
    xy, f = street()
    d = (-0.9, -1.1)
    a = camera_model("m0", f[:36], xy[:36], am.Move(xy.mean(0)))
    b = camera_model("m1", f[24:], xy[24:], am.Move(xy.mean(0)))
    anchors = {"m0": [patch(xy[3], d), patch(xy[15], d)], "m1": [patch(xy[45], d), patch(xy[55], (3.0, 2.0))]}
    moves, patches, _, shifts = solve([a, b], anchors=anchors)
    assert not shifts["m0"].any() and [len(patches[n]) for n in ("m0", "m1")] == [2, 1]
    for m in (a, b):
        assert np.allclose(moves[m.name].d, d, atol=0.25)


def test_group_without_agreeing_patches_stays_at_gps():
    xy, f = street()
    a = camera_model("m0", f[:36], xy[:36], am.Move(xy.mean(0)))
    b = camera_model("m1", f[24:], xy[24:], am.Move(xy.mean(0)))
    anchors = {"m0": [patch(xy[3], (4, 1)), patch(xy[15], (-3, 2))], "m1": [patch(xy[45], (0, -4))]}
    moves, patches, _, _ = solve([a, b], anchors=anchors)
    assert not any(patches.values()) and np.abs(moves["m0"].d).max() < 1e-6


def test_models_without_photos_keep_the_shift():
    xy, f = street()
    a, b = camera_model("m0", f[:30], xy[:30], am.Move(xy.mean(0))), camera_model("m1", f[30:], xy[30:], am.Move(xy.mean(0)))
    link = {("m0", "m1"): [{"dx": 0.4, "dy": -0.2, "score": 0.5, "x": xy[30, 0], "y": xy[30, 1]}]}
    anchors = {"m0": [patch(xy[i], (-0.5, -1.0)) for i in (2, 9, 20)]}
    moves, _, groups, shifts = solve([a, b], links=link, anchors=anchors)
    assert groups == []
    for n in ("m0", "m1"):
        assert moves[n].rigid and (moves[n].d == shifts[n]).all()


def test_implausible_models_are_only_shifted():
    xy, f = street(20, 2.0)
    a, b = camera_model("m0", f, xy, am.Move(xy.mean(0))), camera_model("m1", f, xy, am.Move(xy.mean(0)))
    far = xy[10] + [10.0, 0]
    ties = [{"kind": "sign", "a": "m0", "b": "m1", "pa": p, "pb": p + e, "sd": 0.01, "n": 0, "use": True}
            for p, e in ((xy[0], (3.0, 0)), (far, (-3.0, 0)))]
    moves, *_ = solve([a, b], ties=ties)
    assert all(abs(m.s) <= am.MAX_SCALE and abs(m.r) <= am.MAX_TURN for m in moves.values())


def test_tie_points_file(tmp_path):
    row = dict(kind="sign", model_a="S1/m0", model_b="S1/m1", a=[1, 2], b=[2, 3], weight=4.0, sigma_m=0.4, residual_m=0.1)
    f = tmp_path / "tie_points.json"
    f.write_text(json.dumps({"ties": [row, {**row, "model_b": "S2/m1"}, {**row, "kind": "overlap"}, {**row, "kind": "photo"},
                                      {**row, "model_b": "S1/m9"}]}))
    ms = [argparse.Namespace(name=n) for n in ("m0", "m1")]
    assert [t["kind"] for t in am.read_tie_points(f, "S1", ms, True)] == ["sign"]
    assert [t["kind"] for t in am.read_tie_points(f, "S1", ms, False)] == ["sign", "photo"]


# ---- rasters and the whole script ---------------------------------------------------------------

def ground(w_m=90, h_m=30, seed=3):
    """Texture of a street seen from above at GSD, its valid mask and marking labels."""
    rng = np.random.default_rng(seed)
    h, w = int(h_m / GSD), int(w_m / GSD)
    img = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
    img = 110 + 30 * img / img.std()
    lab = np.ones((h, w), np.uint8)
    for x in range(100, w - 100, 300):
        img[h // 2 - 60:h // 2 + 60, x:x + 12] = 235
        lab[h // 2 - 60:h // 2 + 60, x:x + 12] = am.MARKING
    return np.clip(img, 0, 255).astype(np.uint8), lab


def write(path, bands, t, crs=CRS):
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(photometric="RGB", alpha="YES") if len(bands) == 4 else {}
    with rasterio.open(path, "w", driver="GTiff", width=bands[0].shape[1], height=bands[0].shape[0], count=len(bands),
                       dtype="uint8", crs=crs, transform=t, tiled=True, compress="deflate", **kw) as d:
        d.write(np.stack(bands))


def section(tmp_path, moves, spans, shared):
    """Section folder with one raster and one images.txt per model; model k shows spans[k] (m) of the street and lies
    wrong by the inverse of moves[k]. The reference is the true street."""
    img, lab = ground()
    h, w = img.shape
    t = Affine(GSD, 0, X0, 0, -GSD, Y0 + h * GSD)
    sec = tmp_path / "S1"
    write(sec / "ref/dop20.tif", [img] * 3, t)
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    rows = ["name,lat,lon,alt_m,capture_unix_s,gap_m_from_previous"]
    for k, (mv, (x0, x1)) in enumerate(zip(moves, spans)):
        c0, c1 = int(x0 / GSD), int(x1 / GSD)
        # raster of the model: pixel p shows the true street at mv(p)
        tk = Affine(GSD, 0, X0 + x0 + 0.013, 0, -GSD, Y0 + h * GSD + 0.021)
        m = Affine.translation(-0.5, -0.5) * ~t * mv.affine() * tk * Affine.translation(0.5, 0.5)
        f = lambda a, i: cv2.warpAffine(a, np.array(m[:6]).reshape(2, 3), (c1 - c0, h), flags=i | cv2.WARP_INVERSE_MAP, borderValue=0)
        g, on = f(img, cv2.INTER_CUBIC), f(np.full_like(img, 255), cv2.INTER_NEAREST)
        d = sec / f"models/m{k}/ground"
        write(d / "ground_twoband.tif", [g, g, g, on], tk)
        write(d / "ground_nearest.labels.tif", [f(lab, cv2.INTER_NEAREST)], tk)
        # cameras on a zigzag every 2 m, in a model frame of another size and direction; GPS = where the raster puts them
        xs = np.arange(x0 + 3, x1 - 2, 2.0)
        true = np.c_[X0 + xs, Y0 + h * GSD / 2 + 4 * np.sin(xs / 7)]
        here = unmove(mv, true)
        a = np.radians(30)
        local = (here - here.mean(0)) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) / 3
        txt = sec / f"models/m{k}/colmap/run/sparse/0/txt"
        txt.mkdir(parents=True)
        lines = ["# comment"]
        R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        for i, (x, c) in enumerate(zip(xs, local)):
            name = f"{'s' if shared else 'm%d' % k}_{int(round((x - 1) / 2)):03d}.jpg"
            tr = -R @ np.array([*c, 0.0])
            lines += [f"{i + 1} 0.7071067811865476 0.7071067811865476 0 0 {tr[0]} {tr[1]} {tr[2]} 1 {name}", ""]
            lon, lat = to_ll.transform(*here[i])
            rows.append(f"{name},{lat:.9f},{lon:.9f},300,0,")
        (txt / "images.txt").write_text("\n".join(lines) + "\n")
        q = [to_ll.transform(*unmove(mv, (X0 + x0 + 10 + dx, Y0 + 10 + dy))) for dx, dy in ((0, 0), (4, 0), (4, 2), (0, 0))]
        (d / "cars.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [q]}}]}))
    (sec / "ingest").mkdir()
    (sec / "ingest/photos.csv").write_text("\n".join(rows) + "\n")
    return sec, img, t


def run(sec, out, *extra):
    subprocess.run([sys.executable, str(SCRIPT), "--models", *map(str, sorted((sec / "models").glob("m*"))), "--reference",
                    str(sec / "ref/dop20.tif"), "--out", str(out), *extra], check=True, capture_output=True, text=True)
    return json.loads((out / "shifts.json").read_text())


def disagreement(out, t, shape, a="m0", b="m1"):
    """Mean grey difference of two moved rasters where both show ground, on the grid of the true street."""
    from rasterio.vrt import WarpedVRT
    g = []
    for n in (a, b):
        with rasterio.open(out / f"{n}.tif") as s, WarpedVRT(s, crs=s.crs, transform=t, width=shape[1], height=shape[0]) as v:
            g.append(v.read())
    ok = (g[0][3] > 0) & (g[1][3] > 0)
    assert ok.sum() > 1000
    return float(np.abs(g[0][0][ok].astype(float) - g[1][0][ok]).mean())


# photos.csv has one GPS position per photo, so both models see the same wrong GPS; the error of a model is then put
# into its raster and cameras by --tie-points, or by photos that only the raster of the model knows (test below)
def test_script_moves_rasters_with_tie_points(tmp_path):
    mid = np.array([X0 + 45, Y0 + 15])
    mv = [am.Move(mid), am.Move(mid + [20, 0], (0.5, -0.4), 0.004, 0.012)]
    sec, img, t = section(tmp_path, mv, [(0, 60), (35, 90)], shared=False)
    pts = [(X0 + x, Y0 + y) for x in (37, 47, 57) for y in (8, 22)]
    ties = [dict(kind="sign", model_a="S1/m0", model_b="S1/m1", a=list(unmove(mv[0], p)), b=list(unmove(mv[1], p)),
                 weight=400.0, sigma_m=0.05, residual_m=0) for p in pts]
    (tmp_path / "ties.json").write_text(json.dumps({"ties": ties}))
    old = run(sec, tmp_path / "shift")
    new = run(sec, tmp_path / "sim", "--method", "similarity", "--tie-points", str(tmp_path / "ties.json"))
    assert set(old) == {"reference", "models", "links"} and new["method"] == "similarity" and not new["notes"]
    assert {p.name for p in (tmp_path / "sim").iterdir()} == {p.name for p in (tmp_path / "shift").iterdir()}
    assert new["ties"][0]["after_median_m"] < 0.05 < 0.3 < new["ties"][0]["before_median_m"]
    assert disagreement(tmp_path / "sim", t, img.shape) < 0.5 * disagreement(tmp_path / "shift", t, img.shape)
    # the transform in shifts.json is the one applied: to the cars ...
    to_m = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    tr = {m["name"]: m["transform"] for m in new["models"]}
    for ft in json.loads((tmp_path / "sim/cars.geojson").read_text())["features"]:
        n = ft["properties"]["model"]
        src = json.loads((sec / f"models/{n}/ground/cars.geojson").read_text())["features"][0]["geometry"]["coordinates"][0][1]
        a, c = np.radians(tr[n]["rotation_deg"]), np.array(tr[n]["centre"])
        R = tr[n]["scale"] * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        want = c + tr[n]["shift"] + R @ (np.array(to_m.transform(*src)) - c)
        assert np.linalg.norm(want - to_m.transform(*ft["geometry"]["coordinates"][0][1])) < 0.005
    # ... and `shift` stays the displacement at the centre, for readers that know only that
    for m in new["models"]:
        assert np.allclose(m["shift"], m["transform"]["shift"], atol=0.006)
    with rasterio.open(tmp_path / "sim/mosaic_5cm.tif") as d, rasterio.open(tmp_path / "sim/m1.tif") as s:
        assert d.count == 3 and abs(s.transform.c / GSD - round(s.transform.c / GSD)) < 1e-4


def test_script_without_ties_equals_shift(tmp_path):
    mid = np.array([X0 + 45, Y0 + 15])
    sec, *_ = section(tmp_path, [am.Move(mid, (0.6, -0.5)), am.Move(mid)], [(0, 60), (62, 90)], shared=False)
    old, new = run(sec, tmp_path / "shift", "--method", "shift"), run(sec, tmp_path / "sim", "--method", "similarity")
    for a, b in zip(old["models"], new["models"]):
        assert {k: b[k] for k in a} == a
    for f in ("m0.tif", "m1.tif", "mosaic_5cm.tif", "cars.geojson"):
        assert (tmp_path / "sim" / f).read_bytes() == (tmp_path / "shift" / f).read_bytes()


def test_missing_poses_fall_back_to_shift(tmp_path):
    mid = np.array([X0 + 45, Y0 + 15])
    sec, *_ = section(tmp_path, [am.Move(mid), am.Move(mid)], [(0, 60), (40, 90)], shared=True)
    (sec / "models/m0/colmap/run/sparse/0/txt/images.txt").unlink()
    new = run(sec, tmp_path / "sim", "--method", "similarity", "--no-apply")
    assert len(new["notes"]) == 1 and all(m["transform"]["scale"] == 1 for m in new["models"])


def test_cameras_are_read_as_the_renderer_places_them(tmp_path):
    mid = np.array([X0 + 45, Y0 + 15])
    mv = am.Move(mid, (0.5, 0.2), 0.003, 0.01)
    sec, *_ = section(tmp_path, [mv, am.Move(mid)], [(0, 60), (40, 90)], shared=False)
    cams = am.read_cameras(sec / "models/m0/colmap/run/sparse/0/txt/images.txt", am.read_gps(sec / "ingest/photos.csv", CRS))
    x = 3 + 2.0 * np.arange(len(cams))
    true = np.c_[X0 + x, Y0 + 15 + 4 * np.sin(x / 7)]
    assert np.abs(np.array(list(cams.values())) - unmove(mv, true)).max() < 0.01


def test_resample_is_exact_and_blockwise(tmp_path):
    mid = np.array([X0 + 45, Y0 + 15])
    mv = am.Move(mid, (0.5, -0.4), 0.004, 0.012)
    sec, img, t = section(tmp_path, [mv], [(10, 60)], shared=False)
    m = am.Model(sec / "models/m0/ground")
    for name, block in (("a", 2048), ("b", 300)):
        am.resample(m, mv, tmp_path / f"{name}.tif", block)
    with rasterio.open(tmp_path / "a.tif") as a, rasterio.open(tmp_path / "b.tif") as b:
        A, B, ta = a.read(), b.read(), a.transform
    assert np.abs(A.astype(int) - B).max() <= 2  # cv2 rounds its coordinates to 1/32 px
    c, r = (int(round(v)) for v in ~ta * (X0 + 15, Y0 + 25))
    ct, rt = (int(round(v)) for v in ~t * (X0 + 15, Y0 + 25))
    got, want = A[0, r:r + 300, c:c + 700].astype(float), img[rt:rt + 300, ct:ct + 700].astype(float)
    assert np.abs(got - want).mean() < 4 and set(np.unique(A[3])) == {0, 255}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
