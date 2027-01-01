"""From fitted bodies to one car per place: merge, take out cars that ride along, straighten rows, look for what is missing."""
import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree

from fit import View, car_view, fit_track, outline
from follow import MIN_LATERAL_M
from geometry import Places, car_body, footprint, line_angle, overlap
from survey import Survey
from views import SIDES, view_axes

CERTAIN_MATCH = 0.65        # a certain car matches its masks at least this well, in two photos or more
SAME_VISIT_S = 1500
COMPLETE_RANGE_M = 13.0     # the complete check asks for every vehicle this close to the camera


def is_certain(car):
    return bool(len(car["photos"]) >= 2 and car["match"] > CERTAIN_MATCH)


def body_of(car):
    return car_body(car["x"], car["y"], car["heading"], car["length"], car["height"])


def photos_without(survey: Survey, car, tree=None):
    """How many side views of the same visit, less than 9 m away, look at the place of a car and show no vehicle there."""
    tree = tree or cKDTree(survey.centres)
    place = np.array([car["x"], car["y"]])
    first, last = survey.times[car["photos"][0]], survey.times[car["photos"][-1]]
    window = survey.edge_by_id[car["edge"]].get("window")
    without = 0
    for n in tree.query_ball_point(place, 9):
        t = survey.times[n]
        if n in car["photos"] or not first - SAME_VISIT_S < t < last + SAME_VISIT_S or \
                window and not window[0] <= t <= window[1]:
            continue
        photo = survey.photos[n]
        for side in SIDES:
            ahead, right = view_axes(photo, side)
            d = place - survey.centres[n]
            if d @ ahead[:2] < 0.55 * np.linalg.norm(d):
                continue
            seen = survey.any_vehicle(n, side)
            i = outline(body_of(car), View(seen, None, np.array(photo["centre"]), photo["height"], ahead, right))
            if i is not None and i.sum() > 30 and (i & seen).sum() < 0.35 * i.sum():
                without += 1
    return without


def merge(cars):
    """One car per place. Cars with `without` larger than their number of photos are dropped."""
    out, same, dropped = Places(), 0, 0
    cars = sorted(cars, key=lambda c: (c["edge"], c["x"]))
    for car in sorted(cars, key=lambda c: (c["without"] - len(c["photos"]), c["range"] - 3 * c["match"])):
        here = [o for o in out.near(car["x"], car["y"], 6) if overlap(o, car) > 0.3]
        # two detections in one photo are two cars, however close their fits are
        apart = [o for o in here if set(o["photos"]) & set(car["photos"])]
        if apart and overlap(apart[0], car) < 0.75 and car["match"] > 0.6:
            out.add(car)
        elif here:
            here[0]["photos"] = sorted(set(here[0]["photos"]) | set(car["photos"]))
            same += 1
        elif car["without"] > len(car["photos"]):
            dropped += 1
        else:
            out.add(car)
    return sorted(out, key=lambda c: (c["edge"], c["y"])), same, dropped


class Image:
    """The finished ground image: where it shows ground, no parked car can have been left out."""

    def __init__(self, path, crs):
        self.file = rasterio.open(path)
        if self.file.crs != CRS.from_user_input(crs):
            raise ValueError(f"{path} is in {self.file.crs}, the photos are in {crs}: warp the image first")

    def ground_share(self, car):
        """Share of a footprint for which the image shows ground (0 to 1)."""
        n, q = 40, footprint(car)
        x0, y0, x1, y1 = *q.min(0), *q.max(0)
        seen = self.file.read_masks(1, window=from_bounds(x0, y0, x1, y1, self.file.transform), boundless=True, out_shape=(n, n))
        inside = np.zeros((n, n), np.uint8)
        corners = (q - [x0, y1]) * [(n - 1) / (x1 - x0), -(n - 1) / (y1 - y0)]
        cv2.fillPoly(inside, [np.round(corners).astype(int)], 1)
        return float((seen[inside > 0] > 0).mean())


def angle_to_street(survey, car):
    return line_angle(car["heading"], survey.streets.heading(survey.streets.nearest(np.array([car["x"], car["y"]]))))


def riding_along(survey: Survey, cars, image: Image):
    """Split cars into (standing, riding along). A car that drives beside the camera looks like one new car after the other:
    each seen in one photo only, along the street, a few metres further in the next photo, on ground the image shows."""
    beside = [bool(len(c["photos"]) == 1 and angle_to_street(survey, c) < np.radians(18) and c["offset"] < 4.5) for c in cars]
    lone = [c for c, b in zip(cars, beside) if b and image.ground_share(c) > 0.6]
    index, riding = Places(lone), set()

    def steps(c):
        """(other car, photos in between, distance) for the lone cars around c"""
        for o in index.near(c["x"], c["y"], 45):
            d = np.hypot(o["x"] - c["x"], o["y"] - c["y"])
            if o is not c and d > 4:
                yield o, abs(o["photos"][0] - c["photos"][0]), d

    for c in lone:
        for o, apart, _ in steps(c):
            if 1 <= apart <= 2 and abs(survey.times[o["photos"][0]] - survey.times[c["photos"][0]]) < 12:
                riding |= {id(c), id(o)}
    for c, b in zip(cars, beside):          # the same car once more, where the image has a gap under it
        if b and id(c) not in riding and sum(apart == 1 and id(o) in riding for o, apart, _ in steps(c)) >= 2:
            riding.add(id(c))
    return [c for c in cars if id(c) not in riding], [c for c in cars if id(c) in riding]


def row_heading(car, index):
    """Common direction of the cars around on the same side of the street, or None when they do not agree."""
    row = [o for o in index.near(car["x"], car["y"], 14) if o is not car and o["row"] == car["row"]]
    if len(row) < 2:
        return None
    total = sum(o["match"] * len(o["photos"]) * np.exp(2j * o["heading"]) for o in row)
    weight = sum(o["match"] * len(o["photos"]) for o in row)
    return float(np.angle(total) / 2) if abs(total) / weight > 0.6 else None


def without_doubles(cars):
    """Best car first; one that stands in a better one is left out."""
    out, index = [], Places()
    for car in sorted(cars, key=lambda c: -(len(c["photos"]) * c["match"])):
        if not any(overlap(o, car) > 0.2 for o in index.near(car["x"], car["y"], 6)):
            out.append(car)
            index.add(car)
    return sorted(out, key=lambda c: (c["edge"], c["y"]))


def uncovered(survey: Survey, n, around):
    """(number of vehicles close to photo n, those of them that none of the cars `around` covers)."""
    photo, total, out = survey.photos[n], 0, []
    for v in survey.vehicles(n):
        if np.percentile(v["lateral"], 15) < MIN_LATERAL_M and np.median(v["range"]) < 2.5 or np.median(v["range"]) < 1:
            continue
        near, place = survey.nearest_foot(v)
        if near > COMPLETE_RANGE_M or survey.streets.nearest_in_visit(place, photo["time"]) is None:
            continue
        total += 1
        view, covered = car_view(survey, n, v["side"], v["mask"]), 0.0
        for car in around:
            i = outline(body_of(car), view)
            if i is not None:
                covered = max(covered, (i & view.mask).sum() / max(1, view.mask.sum()))
        if covered < 0.45:
            out.append(dict(photo=n, side=v["side"], mask=v["mask"], range=float(near), x=place[0], y=place[1],
                            covered=float(covered), low=v["low"], cut=v["cut"]))
    return total, out


def group_gaps(found):
    """Uncovered vehicles within 3 m of each other are one place."""
    groups, index = [], Places()
    for v in sorted(found, key=lambda v: v["range"]):
        here = index.near(v["x"], v["y"], 3)
        if here:
            here[0]["group"].append(v)
        else:
            groups.append([v])
            index.add(dict(x=v["x"], y=v["y"], group=groups[-1]))
    return groups


def fit_gap(survey: Survey, group):
    """A car for a place that the first round missed; the street gives only the directions to try first."""
    streets = survey.streets
    j = streets.nearest(np.array([group[0]["x"], group[0]["y"]]))
    h = streets.direction(j)
    seen = []
    for v in group:
        across = (np.array([v["x"], v["y"]]) - survey.centres[v["photo"]]) @ np.array([-h[1], h[0]])
        seen.append(dict(v, edge=int(streets.edge_of[j]), segment=j, street_side=1 if across > 0 else -1))
    seen.sort(key=lambda s: (s["low"] > 0.1, s["range"]))
    along, offset = streets.along(np.array([seen[0]["x"], seen[0]["y"]]), j)
    car = fit_track(survey, dict(sightings=seen, start=along - 0.5, end=along + 0.5, offset=offset * seen[0]["street_side"]))
    return dict(car, without=photos_without(survey, car))


def add_second_round(cars, found):
    """Add the cars of the second round that match well and stand free."""
    cars, index = list(cars), Places(cars)
    for car in sorted(found, key=lambda c: -len(c["photos"]) * c["match"]):
        free = max((overlap(o, car) for o in index.near(car["x"], car["y"], 7)), default=0) < 0.3
        if car["without"] <= len(car["photos"]) and car["match"] > 0.5 and free:
            cars.append(dict(car, second_round=True))
            index.add(cars[-1])
    return cars
