import cv2
import numpy as np
import pytest

import views
from geometry import Places, car_body, footprint, line_angle, nelder_mead, overlap
from streets import Streets, without_repeats


def car(x=0.0, y=0.0, heading=0.0, length=4.0, **more):
    return dict(x=x, y=y, heading=heading, length=length, height=1.5, **more)


def test_the_footprint_has_the_size_and_direction_of_the_car():
    q = footprint(car(10, 20, np.pi / 2, 4.5))
    assert cv2.contourArea(q) == pytest.approx(4.5 * 1.8, rel=1e-4)
    assert np.ptp(q, axis=0) == pytest.approx([1.8, 4.5], abs=1e-4)
    assert q.mean(0) == pytest.approx([10, 20])


def test_overlap_is_the_share_of_the_smaller_footprint():
    assert overlap(car(), car()) == pytest.approx(1, abs=1e-4)
    assert overlap(car(), car(x=2)) == pytest.approx(0.5, abs=1e-4)
    assert overlap(car(), car(y=2)) == 0
    assert overlap(car(length=7), car()) == pytest.approx(1, abs=1e-4)


def test_lines_have_no_direction():
    assert line_angle(0, np.pi) == pytest.approx(0)
    assert line_angle(0.1, -0.1 + 3 * np.pi) == pytest.approx(0.2)
    assert line_angle(0, np.pi / 2) == pytest.approx(np.pi / 2)


def test_places_finds_what_a_full_search_finds():
    rng = np.random.default_rng(1)
    items = [dict(x=x, y=y) for x, y in rng.uniform(-40, 40, (300, 2))]
    index = Places(items)
    for d in (3, 8, 22):
        near = index.near(1.5, -7.9, d)
        assert len(near) == sum(np.hypot(i["x"] - 1.5, i["y"] + 7.9) < d for i in items)


def test_the_optimiser_finds_the_bottom_of_a_bowl():
    p, v = nelder_mead(lambda p: (p[0] - 3) ** 2 + 2 * (p[1] + 1) ** 2, [0, 0], [0.5, 0.5], 200, 1e-12)
    assert p == pytest.approx([3, -1], abs=1e-4) and v < 1e-8


def test_a_van_has_a_longer_roof_than_a_car():
    low, high = car_body(0, 0, 0, 4.0, 1.5)[8:], car_body(0, 0, 0, 4.0, 2.2)[8:]
    assert np.ptp(high[:, 0]) > np.ptp(low[:, 0])


STREET = dict(id="1-2", name="A", line=[[0, 0], [60, 0], [60, 40]], window=[100, 200])
OTHER = dict(id="3-4", name="B", line=[[0, 30], [50, 30]])
PATH = dict(id="path-0-0", name=None, line=[[0, 6], [50, 6]], window=[100, 200])


def test_position_along_and_across_a_bent_street():
    s = Streets([STREET])
    assert s.along(np.array([10, 3]), 0) == pytest.approx((10, 3))
    assert s.along(np.array([57, 10]), 1) == pytest.approx((70, 3))
    assert s.edge_length == pytest.approx([100])


def test_a_repeated_point_is_dropped_and_never_gives_a_direction():
    assert without_repeats([[0, 0], [0, 0], [9, 0], [9, 0]]) == [[0, 0], [9, 0]]
    with pytest.raises(ValueError):
        Streets([dict(id="1", name=None, line=[[0, 0], [0, 0], [9, 0]])])


def test_a_street_close_by_goes_before_the_path_of_the_camera():
    s = Streets([STREET, PATH])
    assert s.edges[s.edge_of[s.nearest(np.array([20, 5]))]]["id"] == "1-2"
    assert s.edges[s.edge_of[s.nearest(np.array([20, 12]))]]["id"] == "path-0-0"


def test_a_photo_of_another_visit_gives_no_street():
    s = Streets([STREET, OTHER])
    assert s.nearest_in_visit(np.array([20, 5]), 150) == 0
    assert s.nearest_in_visit(np.array([20, 5]), 300) is None


def test_a_street_without_photos_lends_from_the_next_one():
    s = Streets([STREET, OTHER])
    assert s.nearest_in_visit(np.array([20, 22]), 150) == 0         # B is nearer but has no visit; A is 22 m away
    assert s.nearest_in_visit(np.array([20, 27]), 150) is None      # 27 m is too far


def test_the_two_sides_of_a_street_are_different_rows():
    s = Streets([STREET])
    assert s.side(np.array([20, 3])) == [0, True]
    assert s.side(np.array([20, -3])) == [0, False]


def test_the_key_of_a_view_changes_with_axis_and_pose_only():
    photo = dict(axis=[1.0, 0.0], rotation=np.eye(3).tolist(), convention="a", height=1.9)
    key = views.view_key(photo)
    assert views.view_key(dict(photo, height=2.0)) == key
    assert len({key, views.view_key(dict(photo, axis=[0.0, 1.0])), views.view_key(dict(photo, rotation=(-np.eye(3)).tolist()))}) == 3


@pytest.mark.parametrize("side, sign", [("left", 1), ("right", -1)])
def test_a_side_view_looks_away_from_the_street(side, sign):
    photo = dict(axis=[1.0, 0.0])
    ahead, right = views.view_axes(photo, side)
    assert ahead == pytest.approx([0, sign, 0]) and right == pytest.approx([sign, 0, 0])
    middle = views.view_rays(photo, side, views.WIDTH / 2 - 0.5, views.HORIZON - 0.5)
    assert middle == pytest.approx([0, sign, 0])


def test_a_side_view_shows_the_right_part_of_the_photo():
    """Identity pose: the camera looks along map y; the picture's columns run with the longitude."""
    lon = np.tile(np.linspace(0, 250, 1024, dtype=np.float32), (512, 1))
    photo = dict(axis=[1.0, 0.0], convention="x-right_y-up_z-backward", rotation=[[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    view = views.render_view(lon, photo, "left")
    assert view.shape == (views.HEIGHT, views.WIDTH)
    assert view[views.HORIZON, views.WIDTH // 2] == pytest.approx(125, abs=1)
    assert view[views.HORIZON, 0] == pytest.approx(125 - 250 * 85 / 360, abs=1)
