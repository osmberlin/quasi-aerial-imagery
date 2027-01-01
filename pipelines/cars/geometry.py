"""Plain geometry of the car layer: the simple car body, its footprint, overlap, a place index and a small optimiser.

A car is a dict with `x`, `y` (centre, map metres), `heading` (radians, along the car), `length` and `height`.
"""
import cv2
import numpy as np

CAR_WIDTH = 1.8     # fixed: one side view says little about the width


def car_body(x, y, heading, length, height):
    """Corners (12, 3) of a car as three boxes' outlines: sill, shoulder and a shorter roof (long for vans over 1.75 m)."""
    c, s = np.cos(heading), np.sin(heading)
    van = height > 1.75
    corners = []
    for z, back, front, half in ((0.25, -0.5, 0.5, 0.5), (0.85, -0.5, 0.5, 0.5),
                                 (height, -0.42 if van else -0.36, 0.45 if van else 0.24, 0.42)):
        for u in (back * length, front * length):
            for v in (-half * CAR_WIDTH, half * CAR_WIDTH):
                corners.append((x + u * c - v * s, y + u * s + v * c, z))
    return np.array(corners)


def footprint(car):
    """The four ground corners of a car in order around it (4, 2), float32."""
    sill = car_body(car["x"], car["y"], car["heading"], car["length"], 1.5)[:4, :2]
    return sill[[0, 1, 3, 2]].astype(np.float32)


def overlap(a, b):
    """Shared area of two footprints as a share of the smaller one."""
    p, q = footprint(a), footprint(b)
    return cv2.intersectConvexConvex(p, q)[0] / min(cv2.contourArea(p), cv2.contourArea(q))


def line_angle(a, b):
    """Angle between two lines without direction, 0 to pi/2."""
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


class Places:
    """Things with `x` and `y`, found by distance; kept in cells of 8 m."""
    CELL = 8

    def __init__(self, items=()):
        self.cells = {}
        for item in items:
            self.add(item)

    def add(self, item):
        self.cells.setdefault((int(item["x"] // self.CELL), int(item["y"] // self.CELL)), []).append(item)

    def near(self, x, y, distance):
        n = int(distance // self.CELL) + 1
        a, b = int(x // self.CELL), int(y // self.CELL)
        return [item for i in range(a - n, a + n + 1) for j in range(b - n, b + n + 1)
                for item in self.cells.get((i, j), ()) if np.hypot(item["x"] - x, item["y"] - y) < distance]

    def __iter__(self):
        return (item for cell in self.cells.values() for item in cell)


def nelder_mead(f, start, steps, iterations, tolerance=5e-4):
    """Minimum of `f` near `start` by the simplex method. Returns (point, value)."""
    start = np.array(start, float)
    simplex = [start] + [start + np.eye(len(start))[i] * steps[i] for i in range(len(start))]
    values = [f(p) for p in simplex]
    for _ in range(iterations):
        order = np.argsort(values)
        simplex, values = [simplex[i] for i in order], [values[i] for i in order]
        if values[-1] - values[0] < tolerance:
            break
        middle = np.mean(simplex[:-1], axis=0)
        mirrored = 2 * middle - simplex[-1]
        fm = f(mirrored)
        if fm < values[0]:
            further = 3 * middle - 2 * simplex[-1]
            ff = f(further)
            simplex[-1], values[-1] = (further, ff) if ff < fm else (mirrored, fm)
        elif fm < values[-2]:
            simplex[-1], values[-1] = mirrored, fm
        else:
            closer = (middle + simplex[-1]) / 2
            fc = f(closer)
            if fc < values[-1]:
                simplex[-1], values[-1] = closer, fc
            else:
                simplex = [simplex[0]] + [(p + simplex[0]) / 2 for p in simplex[1:]]
                values = [values[0]] + [f(p) for p in simplex[1:]]
    best = int(np.argmin(values))
    return simplex[best], values[best]
