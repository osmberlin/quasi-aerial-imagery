"""global_poses.py on synthetic streets (no photos). Run with the environment of this folder:
pipelines/3-poses/global/.venv/bin/python -m pytest pipelines/3-poses/global/tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap
import pytest
from pyproj import Transformer
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import global_poses as gp

W, H = 2000, 1000
LEVEL = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # world from camera: x right = east, y down, z forward = north


def l_street(n: int, slope: float = 0.05) -> np.ndarray:
    """n cameras 4 m apart: half east, half north, climbing."""
    h = n // 2
    xy = np.r_[np.c_[4.0 * np.arange(h), np.zeros(h)], np.c_[np.full(n - h, 4.0 * h), 4.0 * np.arange(n - h)]]
    return np.c_[xy, slope * np.abs(xy).sum(1)]


def cameras(n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """World-from-camera rotations (any heading, the head nods by 8 degrees and rolls by 1) and positions."""
    heading = Rotation.from_euler("z", rng.uniform(-180, 180, (n, 1)), degrees=True).as_matrix()
    nod = Rotation.from_euler("xz", np.c_[rng.normal(-10, 8, n), rng.normal(0, 1, n)], degrees=True).as_matrix()
    return heading @ LEVEL @ nod, l_street(n)


def make_pairs(world, pos, rng, noise_deg=0.3, wrong=0) -> gp.Pairs:
    i, j = np.array([(a, b) for a in range(len(pos)) for b in range(a + 1, min(a + 6, len(pos)))]).T
    rot = np.einsum("kba,kbc->kac", world[j], world[i])
    dirs = np.einsum("kba,kb->ka", world[j], pos[i] - pos[j])
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    turn = Rotation.from_rotvec(np.radians(rng.normal(0, noise_deg, (len(i), 3)))).as_matrix()
    rot, dirs = turn @ rot, np.einsum("kab,kb->ka", turn, dirs)
    bad = rng.choice(len(i), wrong, replace=False)
    rot[bad] = Rotation.random(wrong, rng=rng).as_matrix() @ rot[bad] if wrong else rot[bad]
    dirs[bad] *= -1
    return gp.Pairs(i, j, rot, dirs, np.full(len(i), 60.0))


def test_solve_recovers_poses_despite_gps_noise_and_wrong_pairs():
    rng = np.random.default_rng(3)
    world, pos = cameras(40, rng)
    pairs = make_pairs(world, pos, rng, wrong=15)
    gps = pos + np.c_[rng.normal(0, 0.5, (40, 2)), rng.normal(0, 20, 40)]
    got, where, good = gp.solve_poses(pairs, gps, np.arange(40))
    fit = where - pos - np.median(where - pos, axis=0)
    # directions alone do not give the spacing along a straight street, so the result is as good as the GPS there
    assert np.percentile(np.hypot(fit[:, 0], fit[:, 1]), 90) < 1.2
    turn = Rotation.from_matrix(np.einsum("kab,kcb->kac", got, world))
    common = turn.mean()  # a tilt of the whole street, from the 20 m noise of the GPS heights; `upright` removes it later
    assert np.degrees(common.magnitude()) < 4
    assert np.degrees((turn * common.inv()).magnitude()).max() < 1.0
    assert 0 < (~good).sum() <= 25  # the wrong pairs are gone, nearly all others are kept


def test_upright_finds_the_vertical_from_the_roll():
    world, _ = cameras(60, np.random.default_rng(2))
    tilt = Rotation.from_euler("xy", [5, -3], degrees=True).as_matrix()
    turn, angle = gp.upright(tilt @ world)
    assert np.degrees(np.arccos((turn @ tilt)[2, 2])) < 0.7 and 5 < angle < 7
    # a straight street seen in one direction: only the tilt across it can be found
    one_way = np.tile(LEVEL, (60, 1, 1))
    across, along = (Rotation.from_euler(axis, 5, degrees=True).as_matrix() for axis in "yx")
    assert np.degrees(np.arccos((gp.upright(across @ one_way)[0] @ across)[2, 2])) < 1.0
    assert gp.upright(along @ one_way)[1] < 0.1


def test_checks_name_the_bad_photos():
    pos = l_street(30)
    up = np.tile([0, 0, 1.0], (30, 1))
    gps, points = pos + [2.0, -1.0, 50.0], np.full(30, 200)
    c = pos.copy()
    c[4, 0] += 60
    c[9, 2] += 5
    up[12] = [1, 0, 0]
    points[20] = 3
    c[26, :2] = c[25, :2]  # matched a repeating facade: stands still for 8 m
    c[27, :2] = c[25, :2]
    failed = gp.check_photos(c, up, points, gps, np.arange(30), min_points=15, max_gps=10, max_tilt=45, max_step=2)
    assert {k: np.flatnonzero(v).tolist() for k, v in failed.items()} == {"few points": [20], "collapsed": [27], "far from GPS": [4], "tilted": [12], "height": [9]}


def test_split_makes_small_overlapping_models_without_losing_photos():
    c = l_street(120)
    links = np.array([(a, b) for a in range(120) for b in range(a + 1, min(a + 4, 120))])
    models = gp.split(np.arange(120), c, links, max_images=50, max_rms=1.0, min_model=20)
    assert len(models) >= 3 and all(20 <= len(m) <= 50 for m in models)
    assert len(np.unique(np.concatenate(models))) == 120 < sum(map(len, models))
    assert len(gp.split(np.arange(120), c, links, 200, 100.0, 20)) == 1


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    """COLMAP database of 24 photos of random points beside a street, with matches and GPS."""
    rng = np.random.default_rng(5)
    world, pos = cameras(24, rng)
    near = pos[rng.integers(0, 24, 1500)]
    pts = near + np.c_[rng.uniform(-15, 15, (1500, 2)), rng.uniform(-2, 8, 1500)]
    path = tmp_path_factory.mktemp("db") / "database.db"
    db = pycolmap.Database.open(str(path))
    camera = pycolmap.Camera(model="EQUIRECTANGULAR", width=W, height=H, params=[W, H])
    camera.camera_id = db.write_camera(camera)
    rig = pycolmap.Rig()
    rig.add_ref_sensor(camera.sensor_id)
    rig_id = db.write_rig(rig)
    to_deg = Transformer.from_crs(25832, 4326, always_xy=True)
    seen, ids = [], []
    for k in range(24):
        image = pycolmap.Image(name=f"p{k:02}.jpg", camera_id=camera.camera_id)
        image.image_id = db.write_image(image)
        ids.append(image.image_id)
        frame = pycolmap.Frame()
        frame.rig_id = rig_id
        frame.add_data_id(image.data_id)
        db.write_frame(frame)
        ray = (pts - pos[k]) @ world[k]
        dist = np.linalg.norm(ray, axis=1)
        idx = np.flatnonzero(dist < 25)
        d = ray[idx] / dist[idx, None]
        uv = np.c_[(np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi) + 0.5) * W, (np.arcsin(d[:, 1]) / np.pi + 0.5) * H]
        db.write_keypoints(image.image_id, (uv + rng.normal(0, 0.3, uv.shape)).astype(np.float32))
        seen.append(idx)
        lon, lat = to_deg.transform(400000 + pos[k, 0] + rng.normal(0, 1), 5270000 + pos[k, 1] + rng.normal(0, 1))
        prior = pycolmap.PosePrior()
        prior.corr_data_id = image.data_id
        prior.position = [lat, lon, 300 + rng.normal(0, 3)]
        prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.WGS84
        db.write_pose_prior(prior)
    for a in range(24):
        for b in range(a + 1, min(a + 6, 24)):
            _, ma, mb = np.intersect1d(seen[a], seen[b], return_indices=True)
            m = np.c_[ma, mb].astype(np.uint32)
            db.write_matches(ids[a], ids[b], m)
            g = pycolmap.TwoViewGeometry()
            g.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
            g.inlier_matches = m
            g.cam2_from_cam1 = pycolmap.Rigid3d(pycolmap.Rotation3d(world[b].T @ world[a]), world[b].T @ (pos[a] - pos[b]))
            db.write_two_view_geometry(ids[a], ids[b], g)
    db.close()
    return path, world, pos


def centres(folder: Path) -> np.ndarray:
    rec = pycolmap.Reconstruction(str(folder))
    return np.array([im.projection_center() for im in sorted((rec.image(i) for i in rec.reg_image_ids()), key=lambda im: im.name)])


def test_database_to_models(database, tmp_path):
    path, _, pos = database
    out = tmp_path / "sparse"
    out.mkdir()  # an empty folder is accepted
    assert gp.main([str(path), str(out), "--threads", "1"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["0", "report.json"] and [p.name for p in tmp_path.iterdir()] == ["sparse"]
    marker = json.loads((out / "0" / gp.MARKER).read_text())
    assert marker["crs"] == "EPSG:25832"
    assert json.loads((out / "report.json").read_text())["photos_in_models_of_20"] == 24
    c = centres(out / "0") + marker["origin"] - [400000, 5270000, 0]
    d = c - pos
    assert np.abs(d[:, :2]).max() < 1.5  # GPS noise 1 m
    d -= d.mean(0)
    assert np.abs(d).max() < 0.6
    # the street climbs 4.6 m over 65 m; the vertical is good to about one degree
    assert abs(c[-1, 2] - c[0, 2] - (pos[-1, 2] - pos[0, 2])) < 65 * np.tan(np.radians(1))
    # a second run gives the same models; it needs --overwrite and leaves nothing else behind
    with pytest.raises(SystemExit, match="not empty"):
        gp.main([str(path), str(out)])
    before = centres(out / "0")
    assert gp.main([str(path), str(out), "--threads", "1", "--overwrite"]) == 0
    assert np.abs(centres(out / "0") - before).max() < 1e-6
    assert [p.name for p in tmp_path.iterdir()] == ["sparse"]


def test_no_pairs_gives_an_empty_folder(database, tmp_path):
    assert gp.main([str(database[0]), str(tmp_path / "sparse"), "--min-inliers", "100000"]) == 0
    assert [p.name for p in (tmp_path / "sparse").iterdir()] == ["report.json"]


def test_failure_leaves_the_old_models(database, tmp_path, monkeypatch):
    out = tmp_path / "sparse"
    (out / "0").mkdir(parents=True)
    monkeypatch.setattr(gp, "write_models", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        gp.main([str(database[0]), str(out), "--overwrite"])
    assert (out / "0").is_dir() and [p.name for p in tmp_path.iterdir()] == ["sparse"]
