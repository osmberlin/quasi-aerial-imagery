"""Follow cars along a street: a sighting is the stretch of the street edge that the near side of one car covers in one
photo; sightings of several photos that cover the same stretch belong to one car."""
import numpy as np

from survey import Survey

MAX_RANGE_M = 13.0          # from the camera
MIN_LATERAL_M = 0.7         # closer than this it is the rider, the bike or the helmet
MIN_CAR_M = 0.8             # a shorter stretch is widened to this
MIN_SHARED = 0.4            # share of the shorter stretch that two sightings of one car have in common


def sightings(survey: Survey, n: int, max_offset: float):
    """Cars of photo n beside their street, near sides at most `max_offset` metres from the edge line."""
    photo, streets, out = survey.photos[n], survey.streets, []
    for v in survey.vehicles(n):
        if np.percentile(v["lateral"], 15) < MIN_LATERAL_M or np.median(v["range"]) < 1:
            continue
        j = streets.nearest_in_visit(survey.nearest_foot(v)[1], photo["time"])
        if j is None or abs(streets.direction(j) @ np.array(photo["axis"])) <= 0.8:
            continue
        place = np.array([streets.along(p, j) for p in v["ground"]])
        cam_along, cam_across = streets.along(survey.centres[n], j)
        side = 1 if np.median(place[:, 1]) > 0 else -1
        lateral = side * (place[:, 1] - cam_across)
        if np.median(lateral) < 0:
            lateral = -lateral
        near = np.percentile(lateral, 15)
        near_side = np.abs(lateral - near) < max(0.6, 0.2 * abs(near))
        if near_side.sum() < 3:
            continue
        a, b = np.percentile(place[near_side, 0], [3, 97])
        widen = max(0, MIN_CAR_M - (b - a)) / 2
        s = dict(photo=n, side=v["side"], mask=v["mask"], edge=int(streets.edge_of[j]), segment=j, street_side=side,
                 start=a - widen, end=b + widen, offset=float(side * np.median(place[near_side, 1])),
                 range=float(np.hypot((a + b) / 2 - cam_along, near)), cut=v["cut"], low=v["low"])
        if s["range"] <= MAX_RANGE_M and -3 < s["offset"] <= max_offset:
            out.append(s)
    return out


def tracks(found):
    """Group sightings to cars. The clearest sighting of a car comes first and defines its place."""
    by_side = {}
    for s in sorted(found, key=lambda s: (s["cut"], s["range"])):
        best = None
        cars = by_side.setdefault((s["edge"], s["street_side"]), [])
        for car in cars:
            if any(o["photo"] == s["photo"] for o in car["sightings"]) or \
                    abs(s["offset"] - car["offset"]) > 1.8 + 0.1 * max(0, s["range"] - 8):
                continue
            shared = (min(s["end"], car["end"]) - max(s["start"], car["start"])) / \
                min(s["end"] - s["start"], car["end"] - car["start"])
            if shared > MIN_SHARED and (best is None or shared > best[0]):
                best = (shared, car)
        if best:
            best[1]["sightings"].append(s)
        else:
            cars.append(dict(start=s["start"], end=s["end"], offset=s["offset"], sightings=[s]))
    return [car for cars in by_side.values() for car in cars]
