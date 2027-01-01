from datetime import datetime
from zoneinfo import ZoneInfo

import json
import os
import sys

import numpy as np
import pytest

import select_photos
from select_photos import add_paths, best_visit, camera_heights, choose, cover, load_edges, split_visits

ZONE = ZoneInfo("Europe/Berlin")
SUNDAY = datetime(2026, 9, 27, 9, 0, tzinfo=ZONE).timestamp()
MONDAY = datetime(2026, 9, 28, 9, 0, tzinfo=ZONE).timestamp()


def ride(t0, xs, y=0.0, camera="8979", step=2.0):
    return [dict(name=f"{camera}_{t0:.0f}_{k}", time=t0 + k * step, centre=[float(x), float(y), 0.0]) for k, x in enumerate(xs)]


def street(id="1-2", y=0.0):
    return dict(id=id, name="A", line=[[0.0, y], [100.0, y]])


def test_cover_counts_the_part_of_the_street_with_photos():
    assert cover(range(0, 101, 5), 100) == 1
    assert cover(range(0, 51, 5), 100) == pytest.approx(0.6)


def test_a_pause_of_twenty_minutes_starts_a_new_visit():
    visits = split_visits([(0, 1, 0), (1100, 2, 1), (2400, 3, 2)])
    assert [[a[2] for a in v] for v in visits] == [[0, 1], [2]]


def test_sunday_goes_before_a_weekday_but_not_before_a_covered_street():
    full, part = [x for x in range(0, 101, 5)], [x for x in range(0, 41, 5)]
    visit = lambda t0, xs: [(t0 + k, x, k) for k, x in enumerate(xs)]
    chosen, share, sunday = best_visit([visit(MONDAY, full), visit(SUNDAY, full)], 100, ZONE)
    assert sunday and chosen[0][0] == SUNDAY
    chosen, share, sunday = best_visit([visit(MONDAY, full), visit(SUNDAY, part)], 100, ZONE)
    assert not sunday and share == 1


def test_only_the_photos_of_the_chosen_visit_stay():
    edges = [street(), street("3-4", 500)]
    photos = ride(MONDAY, range(0, 101, 5)) + ride(SUNDAY, range(0, 101, 5))
    chosen = choose(photos, edges, ZONE)
    assert len(chosen) == 21 and all(p["time"] < SUNDAY + 100 for p in chosen)
    assert edges[0]["window"] == [SUNDAY - 45, SUNDAY + 40 + 45] and "window" not in edges[1]
    assert chosen[0]["axis"] == [1, 0]


def test_a_ride_over_a_car_park_becomes_a_path():
    edges = [street()]
    xs, ys = [40, 45, 50, 50, 50, 50, 50], [0, 0, 5, 15, 20, 25, 30]
    photos = [dict(p, centre=[float(x), float(y), 0.0]) for p, x, y in zip(ride(SUNDAY, xs), xs, ys)]
    photos += ride(SUNDAY + 14, range(50, 101, 5)) + ride(SUNDAY - 40, range(0, 41, 5), step=4)
    chosen = choose(photos, edges, ZONE)
    away = [p for p in chosen if "axis" not in p]
    assert len(away) == 4
    paths = add_paths(chosen)
    assert all(p["axis"] == pytest.approx([0, 1], abs=0.6) for p in away[:3])
    assert all(e["id"].startswith("path-0-") for e in paths) and len(paths) >= 3
    assert paths[0]["line"][0] == [50.0, 5.0]           # begins at the last photo on the street


def test_far_from_every_street_nothing_is_chosen():
    photos = ride(SUNDAY, range(0, 101, 5)) + ride(SUNDAY + 5, range(0, 101, 5), y=60)
    assert len(choose(photos, [street()], ZONE)) == 21


def test_camera_heights_for_all_or_per_camera():
    assert camera_heights("1.9")("x_1") == 1.9
    assert camera_heights("8979=1.805,6340=1.95")("6340_GS1") == 1.95
    with pytest.raises(KeyError):
        camera_heights("8979=1.805")("6340_GS1")


def line(points, id="1-2"):
    return dict(type="Feature", properties=dict(id=id, name="A"), geometry=dict(type="LineString", coordinates=points))


def test_repeated_points_of_a_street_are_dropped(tmp_path):
    a, b = [7.66, 47.61], [7.67, 47.61]
    (tmp_path / "e.geojson").write_text(json.dumps(dict(features=[line([a, a, b]), line([a, a], "3-4")])))
    edges = load_edges(tmp_path / "e.geojson", "EPSG:25832")
    assert [(e["id"], len(e["line"])) for e in edges] == [("1-2", 2)]


@pytest.fixture
def survey(tmp_path, monkeypatch):
    """select_photos.main() on a street with one ride; the poses come from a stand-in."""
    from pyproj import Transformer
    section = tmp_path / "S1"
    (section / "ingest").mkdir(parents=True)
    (section / "ingest/photos.csv").write_text("name\n")
    (tmp_path / "sections.txt").write_text("S1\n")
    to_wgs = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    (tmp_path / "e.geojson").write_text(json.dumps(dict(features=[line([to_wgs.transform(4e5, 527e4), to_wgs.transform(4e5 + 100, 527e4)])])))
    loads, here = [], ride(SUNDAY, range(0, 101, 5))
    for p in here:
        p.update(centre=[4e5 + p["centre"][0], 527e4, 0.0], rotation=np.eye(3).tolist(), convention="", section="S1", size=21)

    def load(sections, crs, cache):
        loads.append(1)
        return [dict(p) for p in here], "EPSG:25832"

    monkeypatch.setattr(select_photos, "load_photos", load)

    def run(height="1.9", zone="Europe/Berlin"):
        monkeypatch.setattr(sys, "argv", ["select", "--sections", str(tmp_path / "sections.txt"), "--edges", str(tmp_path / "e.geojson"),
                                          "--camera-height", height, "--timezone", zone, "--out", str(tmp_path / "photos.json")])
        select_photos.main()
        return json.loads((tmp_path / "photos.json").read_text()), len(loads)

    run.folder, run.here = tmp_path, here
    return run


def test_the_photo_list_is_kept_until_something_it_depends_on_changes(survey):
    first, n = survey()
    assert n == 1 and len(first["photos"]) == 21 and survey() == (first, 1)
    higher, n = survey(height="2.1")
    assert n == 2 and higher["photos"][0]["height"] == 2.1
    assert higher["photos"][0]["masks"] == first["photos"][0]["masks"]          # the views are the same
    assert survey(height="2.1", zone="UTC")[1] == 3
    os.utime(survey.folder / "S1/ingest/photos.csv", (1, 1))
    assert survey(height="2.1", zone="UTC")[1] == 4


def test_a_corrected_street_asks_for_new_masks(survey):
    first, _ = survey()
    file = survey.folder / "e.geojson"
    data = json.loads(file.read_text())
    data["features"][0]["geometry"]["coordinates"][1][1] += 5e-5
    file.write_text(json.dumps(data))
    second, _ = survey()
    assert not {p["masks"] for p in first["photos"]} & {p["masks"] for p in second["photos"]}


def test_an_empty_choice_is_an_error(survey):
    for p in survey.here:
        p["centre"][1] += 5000
    with pytest.raises(SystemExit, match="none of 21 photos"):
        survey()
    assert not (survey.folder / "photos.json").exists()
