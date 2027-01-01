"""Lay a simple car body on the ground so that its outline matches the vehicle masks of all photos that show the car."""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry import car_body, line_angle, nelder_mead, overlap
from survey import FIT_STEP, MASK_STEP, Survey, shrink
from views import FOCAL, HORIZON, WIDTH, view_axes

USUAL_LENGTH, USUAL_HEIGHT = 4.35, 1.5
MAX_PHOTOS = 5          # a car is fitted to its clearest views only


@dataclass
class View:
    """One side view with the mask of the car; `others` are vehicles that may hide it."""
    mask: np.ndarray
    others: np.ndarray
    centre: np.ndarray
    height: float
    ahead: np.ndarray
    right: np.ndarray


def car_view(survey: Survey, n, side, k):
    masks, _ = survey.masks(n, side)
    own, others = masks[k].astype(np.uint8), np.zeros_like(masks[k], np.uint8)
    for q in range(len(masks)):
        if q != k and (masks[q] & own).sum() < 0.5 * own.sum():
            others |= masks[q]
    return View(shrink(own), shrink(others) & ~shrink(own), np.array(survey.photos[n]["centre"]),
                survey.photos[n]["height"], *view_axes(survey.photos[n], side))


def outline(body, view):
    """The car body as a filled shape in the view, or None when it does not fit into it."""
    p = body.copy()
    p[:, :2] -= view.centre[:2]
    p[:, 2] -= view.height
    a, b = p @ view.ahead, p @ view.right
    az, dist = np.arctan2(b, a), np.hypot(a, b)
    if dist.min() < 0.3 or np.ptp(az) > 2.8 or np.abs(az).max() > 2.4:
        return None
    x = (az * FOCAL + WIDTH / 2) / MASK_STEP / FIT_STEP
    y = (-p[:, 2] / dist * FOCAL + HORIZON) / MASK_STEP / FIT_STEP
    hull = cv2.convexHull(np.column_stack([x, y]).astype(np.float32))
    image = np.zeros(view.mask.shape, np.uint8)
    cv2.fillConvexPoly(image, np.round(hull * 8).astype(np.int32), 1, shift=3)
    return image > 0


def agreement(body, view):
    """Intersection over union of outline and mask; what another vehicle may hide does not count against it."""
    i = outline(body, view)
    return 0 if i is None else (i & view.mask).sum() / max(1, ((i & ~view.others) | view.mask).sum())


def cost(v, views, weights):
    """0 for a perfect match; unusual lengths and heights cost a little."""
    length, height = v[3], v[4]
    if not 3 < length < 7.5 or not 1.2 < height < 3.2:
        return 9.0
    body = car_body(*v)
    total = 0
    for view, w in zip(views, weights):
        total += w * (1 - agreement(body, view))
    return total / sum(weights) + 0.02 * ((length - USUAL_LENGTH) / 0.45) ** 2 * (1 if length < USUAL_LENGTH else 0.5) \
        + 0.01 * ((height - USUAL_HEIGHT) / 0.25) ** 2


def fit_track(survey: Survey, track):
    """A tracked car -> car dict. `photos` are all photos that show it, `views` the ones used for the fit."""
    streets = survey.streets
    used = sorted(track["sightings"], key=lambda s: (s["low"] > 0.1, s["range"]))[:MAX_PHOTOS]
    views = [car_view(survey, s["photo"], s["side"], s["mask"]) for s in used]
    weights = [(0.4 if s["low"] > 0.1 or s["cut"] else 1) / (1 + s["range"] / 8) for s in used]
    j = used[0]["segment"]
    h = streets.direction(j)
    across = np.array([-h[1], h[0]]) * used[0]["street_side"]
    near_side = streets.start[j] + h * ((track["start"] + track["end"]) / 2 - streets.before[j]) + across * track["offset"]

    # coarse search: twelve directions, three places along the street, with the near side where the masks put it
    tries = []
    for q in range(12):
        heading = np.arctan2(h[1], h[0]) + q * np.pi / 6
        turn = heading - np.arctan2(h[1], h[0])
        half_depth = abs(np.sin(turn)) * 2.1 + abs(np.cos(turn)) * 0.9
        for shift in (-1, 0, 1):
            p = near_side + across * half_depth + h * shift
            tries.append((cost([*p, heading, 4.3, 1.5], views, weights), p, heading))
    best = None
    for _, p, heading in sorted(tries, key=lambda t: t[0])[:4]:
        v, c = nelder_mead(lambda v: cost(v, views, weights), [*p, heading, 4.3, 1.5], [0.5, 0.5, 0.2, 0.4, 0.2], 120)
        if best is None or c < best[1]:
            best = (v, c)
    v = best[0]
    edge = streets.edges[used[0]["edge"]]
    misses = [1 - agreement(car_body(*v), view) for view in views]
    photos = sorted({s["photo"] for s in track["sightings"]})
    return dict(x=v[0], y=v[1], heading=v[2], length=v[3], height=v[4], match=float(1 - np.average(misses, weights=weights)),
                offset=track["offset"], range=used[0]["range"], edge=edge["id"], street=edge["name"], photos=photos,
                views=[[s["photo"], s["side"], s["mask"]] for s in used])


def refit(survey: Survey, car, neighbours, row_heading):
    """Fit once more: a car shares the direction of its row and does not stand inside its neighbours."""
    views, weights = [], []
    for n, side, k in car["views"]:
        view = car_view(survey, n, side, k)
        dist = np.hypot(*(survey.centres[n] - [car["x"], car["y"]]))
        at_border = view.mask[-1].any() or view.mask[:, 0].any() or view.mask[:, -1].any()
        views.append(view)
        weights.append(1 / (1 + dist / 8) * (0.4 if at_border else 1))

    def penalised(v):
        c = cost(v, views, weights)
        if row_heading is not None:
            c += 0.05 * min(1, (line_angle(v[2], row_heading) / np.radians(15)) ** 2)
        here = dict(x=v[0], y=v[1], heading=v[2], length=v[3])
        for o in neighbours:
            c += 0.8 * overlap(here, o)
        return c

    best = None
    for heading in [car["heading"]] + ([row_heading] if row_heading is not None else []):
        for off in (0, 0.7, -0.7):
            start = [car["x"] + off * np.cos(heading + np.pi / 2), car["y"] + off * np.sin(heading + np.pi / 2),
                     heading, car["length"], car["height"]]
            v, c = nelder_mead(penalised, start, [0.5, 0.5, 0.15, 0.3, 0.2], 100)
            if best is None or c < best[1]:
                best = (v, c)
    v = best[0]
    return dict(car, x=v[0], y=v[1], heading=v[2], length=v[3], height=v[4], match=float(1 - cost(v, views, weights)))
