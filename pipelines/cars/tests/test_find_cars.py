"""A street of known cars: their outlines drawn into the side views must come back as the same cars."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import views
from detect_vehicles import save, vehicles_only
from export_geojson import may_drive, to_geojson
from find_cars import Stages, find_cars, inputs
from geometry import car_body, line_angle
from places import Image, group_gaps, merge, riding_along, without_doubles
from streets import Streets
from survey import Survey

CARS = Path(__file__).resolve().parents[1]
X0, Y0, CAMERA = 400000.0, 5270000.0, 1.9
TRUE = [(8.0, 4.0, 0.0, 4.4), (14.0, 4.1, 0.03, 4.1), (20.0, 4.0, 0.0, 4.5), (26.0, 4.0, 0.0, 4.3), (15.0, -5.0, np.pi / 2, 4.4)]


class Found(SimpleNamespace):
    """A detection result as the model returns it."""
    def __len__(self):
        return len(self.class_id)


def draw(body, photo, side):
    """Outline of a body in a full view, drawn without the code under test."""
    ahead, right = views.view_axes(photo, side)
    p = body - [*photo["centre"][:2], CAMERA]
    az, dist = np.arctan2(p @ right, p @ ahead), np.hypot(p @ ahead, p @ right)
    image = np.zeros((views.HEIGHT, views.WIDTH), np.uint8)
    if np.abs(az).max() < 1.45:
        q = np.column_stack([az * views.FOCAL + views.WIDTH / 2, -p[:, 2] / dist * views.FOCAL + views.HORIZON])
        cv2.fillConvexPoly(image, cv2.convexHull(np.round(q).astype(np.int32)), 1)
    return image > 0


def scene(folder, moving=()):
    """A bike ride of 36 m along TRUE; `moving`: x of a car beside the camera per photo."""
    photos = []
    (folder / "masks").mkdir(parents=True)
    for k, x in enumerate(np.arange(0, 37, 3.0)):
        photo = dict(name=f"8979_{k:03d}", time=1000.0 + 2 * k, centre=[X0 + x, Y0, 0.0], axis=[1.0, 0.0], height=CAMERA,
                     masks=f"masks/{k:03d}_")
        photos.append(photo)
        bodies = [car_body(X0 + a, Y0 + b, h, n, 1.5) for a, b, h, n in TRUE]
        if k < len(moving):
            bodies.append(car_body(X0 + moving[k], Y0 - 2.6, 0, 4.4, 1.5))
        for side in views.SIDES:
            near_first = sorted(bodies, key=lambda b: np.hypot(*(b[:, :2].mean(0) - photo["centre"][:2])))
            masks, hidden = [], np.zeros((views.HEIGHT, views.WIDTH), bool)
            for body in near_first:
                m = draw(body, photo, side) & ~hidden
                hidden |= m
                if m.sum() > 2000:
                    masks.append(m)
            found = Found(class_id=np.full(len(masks), 3), confidence=np.linspace(0.9, 0.8, len(masks)), mask=np.array(masks))
            save(folder / f"{photo['masks']}{side}.npz", vehicles_only(found))
    edge = dict(id="1-2", name="Teststraße", line=[[X0 - 5, Y0], [X0 + 45, Y0]], window=[900.0, 1100.0])
    (folder / "photos.json").write_text(json.dumps(dict(crs="EPSG:25832", timezone="Europe/Berlin", edges=[edge], photos=photos)))
    ground = np.full((3, 400, 600), 120, np.uint8)
    with rasterio.open(folder / "image.tif", "w", driver="GTiff", width=600, height=400, count=3, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(X0 - 10, Y0 + 20, 0.1, 0.1)) as d:
        d.write(ground)
        d.write_mask(np.full((400, 600), 255, np.uint8))
    return folder


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = scene(tmp_path_factory.mktemp("street"))
    return folder, find_cars(folder / "photos.json", folder / "image.tif", folder / "run")


def test_every_car_is_found_once_at_its_place(run):
    _, cars = run
    assert len(cars) == len(TRUE)
    for x, y, heading, length in TRUE:
        car = min(cars, key=lambda c: np.hypot(c["x"] - X0 - x, c["y"] - Y0 - y))
        assert np.hypot(car["x"] - X0 - x, car["y"] - Y0 - y) < 0.35
        assert line_angle(car["heading"], heading) < np.radians(6)
        assert car["length"] == pytest.approx(length, abs=0.5)
        assert car["certain"] and len(car["photos"]) >= 2


def test_nothing_is_left_uncovered(run):
    assert json.loads((run[0] / "run/gaps.json").read_text()) == []


def test_finished_stages_are_kept_and_other_settings_refused(run, capsys):
    folder, cars = run
    capsys.readouterr()
    assert find_cars(folder / "photos.json", folder / "image.tif", folder / "run") == cars
    text = capsys.readouterr().out
    assert text.count("kept") == 10
    with pytest.raises(SystemExit):
        find_cars(folder / "photos.json", folder / "image.tif", folder / "run", max_offset=5)


def test_a_changed_image_or_mask_is_noticed_and_a_missing_one_refused(run, tmp_path):
    folder, _ = run
    shutil.copytree(folder, tmp_path / "s", copy_function=shutil.copy2)
    photos, image, out = tmp_path / "s/photos.json", tmp_path / "s/image.tif", tmp_path / "s/run"
    survey, note = Survey(photos), json.loads((folder / "run/settings.json").read_text())["inputs"]
    assert inputs(survey, photos, image)["masks"] == note["masks"]
    os.utime(image, (1, 1))                                 # an older date counts as another image too
    assert inputs(survey, photos, image)["image"][2] != note["image"][2]
    mask = survey.mask_files()[0]
    mask.write_bytes(mask.read_bytes() + b" ")
    assert inputs(survey, photos, image)["masks"] != note["masks"]
    mask.unlink()
    with pytest.raises(SystemExit, match="1 of 26 mask files"):
        find_cars(photos, image, out)


def test_stages_older_than_the_settings_are_not_kept(tmp_path):
    (tmp_path / "a.json").write_text("[1]")
    now = (tmp_path / "a.json").stat().st_mtime
    assert Stages(tmp_path, now).run("a.json", lambda: [2]) == [1]
    assert Stages(tmp_path, now + 1).run("a.json", lambda: [2]) == [2]


def test_an_image_in_another_crs_is_refused(run):
    with pytest.raises(ValueError, match="EPSG:25832"):
        Image(run[0] / "image.tif", "EPSG:25833")


def test_several_processes_give_the_same_cars(run, tmp_path):
    folder, cars = run
    assert find_cars(folder / "photos.json", folder / "image.tif", tmp_path, jobs=2) == cars


def test_a_car_that_drives_beside_the_camera_is_never_certain(tmp_path):
    folder = scene(tmp_path / "s", moving=[1 + 5.0 * k for k in range(7)])
    cars = find_cars(folder / "photos.json", folder / "image.tif", folder / "run")
    assert sum(c["certain"] for c in cars) == len(TRUE)
    assert not [c for c in cars if abs(c["y"] - Y0 + 2.6) < 1 and c["certain"]]


def test_a_car_that_rides_along_is_taken_out():
    survey = SimpleNamespace(streets=Streets([dict(id="1-2", name="A", line=[[0, 0], [90, 0]])]), times=np.arange(20) * 2.0)
    ground = SimpleNamespace(ground_share=lambda c: 0.1 if c["photos"] == [3] else 1.0)     # an image gap under one of them
    rides = [found(10.0 + 7 * k, [k], y=2.5, offset=1.6) for k in range(6)]
    parked = [found(30, [2], y=6.0, offset=5.0), found(40, [3, 4], y=2.5, offset=1.6), found(20, [12], y=-2.5, offset=1.6)]
    standing, riding = riding_along(survey, rides + parked, ground)
    assert riding == rides and standing == parked


def test_the_layer_has_a_polygon_per_car_and_the_visit_of_the_street(run):
    folder, cars = run
    layer = to_geojson(json.loads((folder / "photos.json").read_text()), cars)
    kinds = [f["geometry"]["type"] for f in layer["features"]]
    assert kinds == ["Polygon"] * len(TRUE) + ["Point"]
    first, visit = layer["features"][0], layer["features"][-1]["properties"]
    ring = np.array(first["geometry"]["coordinates"][0])
    assert (ring[0] == ring[-1]).all() and len(ring) == 5
    assert (ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]).sum() > 0        # counter-clockwise
    assert first["properties"]["certain"] is True and "driving" not in first["properties"]
    assert visit == dict(visit="Do 01.01. 1:15", edge="1-2", street="Teststraße")


def test_only_a_lone_car_on_open_ground_in_the_carriageway_may_drive():
    streets = Streets([dict(id="1-2", name="A", line=[[0, 0], [50, 0]])])
    car = dict(x=20, y=2, heading=0.1, photos=[4], ground_share=1.0, offset=1.1)
    assert may_drive(car, streets)
    for change in (dict(photos=[4, 5]), dict(ground_share=0.5), dict(offset=3.0), dict(heading=1.2)):
        assert not may_drive(car | change, streets)


def found(x, photos, **more):
    return dict(dict(x=x, y=0.0, heading=0.0, length=4.4, height=1.5, edge="1-2", range=5.0, match=0.8, photos=photos, without=0), **more)


def test_merging_keeps_two_cars_that_one_photo_shows_apart():
    cars, same, dropped = merge([found(0, [1, 2]), found(0.5, [4]), found(20, [7], without=2)])
    assert [c["photos"] for c in cars] == [[1, 2, 4]] and (same, dropped) == (1, 1)
    cars, same, dropped = merge([found(0, [1, 2]), found(2.5, [2, 3])])
    assert [c["photos"] for c in cars] == [[1, 2], [2, 3]] and (same, dropped) == (0, 0)


def test_of_two_cars_in_one_place_the_better_one_stays():
    assert [c["photos"] for c in without_doubles([found(0, [1]), found(1, [1, 2]), found(5, [3])])] == [[1, 2], [3]]


def test_gaps_close_to_each_other_are_one_place():
    gaps = [dict(x=0.0, y=0.0, range=5), dict(x=2.0, y=0.0, range=4), dict(x=9.0, y=0.0, range=3)]
    assert sorted(len(g) for g in group_gaps(gaps)) == [1, 2]


def test_detection_keeps_cars_buses_and_trucks_only():
    masks = np.zeros((3, views.HEIGHT, views.WIDTH), bool)
    masks[1, 100:200, 300:400] = True
    a = vehicles_only(Found(class_id=np.array([1, 3, 2]), confidence=np.array([0.9, 0.7, 0.8]), mask=masks))
    assert a["c"].tolist() == [3] and a["s"].tolist() == [0.7]
    assert np.unpackbits(a["m"], axis=-1).sum() == 50 * 50
    assert vehicles_only(Found(class_id=np.zeros(0), confidence=None, mask=None))["m"].shape[0] == 0


def test_detection_writes_both_sides_and_goes_on_where_it_stopped(tmp_path, monkeypatch, capsys):
    """The loop around the model, with a stand-in that finds one car in every view."""
    import detect_vehicles
    calls = []

    class Model:
        def __init__(self, **settings):
            assert settings["resolution"] == 504

        def predict(self, image, threshold):
            calls.append(image.size)
            mask = np.zeros((1, views.HEIGHT, views.WIDTH), bool)
            mask[0, 400:600, 500:900] = True
            return Found(class_id=np.array([3]), confidence=np.array([0.9]), mask=mask)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSegLarge=Model))
    (tmp_path / "S1/ingest/frames").mkdir(parents=True)
    photos = [dict(name=n, section=str(tmp_path / "S1"), axis=[1, 0], convention="", rotation=np.eye(3).tolist(), masks=f"masks/{n}_")
              for n in ("a", "b", "gone")]
    photos.append(dict(photos[0], name="b", rotation="broken", masks="masks/broken_"))     # render_view fails in the reader
    for n in "ab":
        cv2.imwrite(str(tmp_path / f"S1/ingest/frames/{n}.JPG"), np.zeros((256, 512, 3), np.uint8))
    (tmp_path / "photos.json").write_text(json.dumps(dict(photos=photos)))
    (tmp_path / "w.pt").touch()
    monkeypatch.setattr(sys, "argv", ["detect", str(tmp_path / "photos.json"), "--weights", str(tmp_path / "w.pt"), "--device", "cpu"])
    with pytest.raises(SystemExit) as end:
        detect_vehicles.main()
    text = capsys.readouterr().out
    assert end.value.code == 1 and "gone: no readable photo" in text and "2 photos done, 2 failed" in text
    assert calls == [(views.WIDTH, views.HEIGHT)] * 4
    assert sorted(f.name for f in (tmp_path / "masks").iterdir()) == ["a_left.npz", "a_right.npz", "b_left.npz", "b_right.npz"]
    with pytest.raises(SystemExit):
        detect_vehicles.main()
    assert len(calls) == 4


def test_no_other_script_runs_the_optional_step():
    pipelines = CARS.parent
    scripts = [f for f in pipelines.rglob("*.sh") if ".venv" not in f.parts and CARS not in f.parents]
    assert len(scripts) > 5
    assert not [f for f in scripts if "run_cars" in f.read_text() or "pipelines/cars" in f.read_text() or "/cars/" in f.read_text()]


def test_the_runner_goes_through_all_steps_and_stops_at_a_failure(tmp_path):
    log = tmp_path / "calls"
    fake = tmp_path / "python"
    fake.write_text(f'#!/bin/sh\necho "$(basename $1)" >> {log}\n[ "$(basename $1)" != "$FAIL" ] || exit 3\n'
                    'case $1 in *select_photos.py) for a; do o=$a; done; echo "{}" > $o;; esac\n')
    fake.chmod(0o755)
    for name in ("sections.txt", "streets.geojson", "town.tif"):
        (tmp_path / name).write_text("x")
    run = lambda **env: subprocess.run(
        [CARS / "run_cars.sh", "sections.txt", "streets.geojson", "town.tif", "out"], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHON": str(fake), "CARS_PYTHON": str(fake), "MIN_FREE_GB": "0", "MIN_AVAIL_MB": "0", "FAIL": "", **env})
    assert run().returncode != 0 and not log.exists()               # the camera height is required
    assert run(CAMERA_HEIGHTS="1.9", FAIL="find_cars.py").returncode == 3
    assert log.read_text().split() == ["select_photos.py", "detect_vehicles.py", "find_cars.py"]
    log.unlink()
    done = run(CAMERA_HEIGHTS="1.9")
    assert done.returncode == 0, done.stdout + done.stderr
    assert log.read_text().split() == ["select_photos.py", "detect_vehicles.py", "find_cars.py", "export_geojson.py", "survey_tiles.py"]
