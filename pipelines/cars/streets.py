"""Street edges as line segments: nearest street of a point, position along and across it, and the visit chosen for it.

An edge is a dict: `id`, `name`, `line` (points in map metres) and, when a visit was chosen, `window` (first and last
second of that visit). Edges whose id starts with "path" are not streets: they are the way of the camera where it rode away
from any street, for instance over a car park.
"""
import numpy as np

STREET_FIRST_M = 9.0        # a street this close goes before the path of the camera
OTHER_STREET_M = 25.0       # how far a car may be from the street that lends it a visit


def without_repeats(line):
    """A line without points that repeat the one before: a segment of length zero has no direction."""
    return [p for k, p in enumerate(line) if k == 0 or list(p) != list(line[k - 1])]


class Streets:
    def __init__(self, edges):
        self.edges = edges
        self.start = np.array([p for e in edges for p in e["line"][:-1]], float).reshape(-1, 2)
        self.step = np.array([p for e in edges for p in e["line"][1:]], float).reshape(-1, 2) - self.start
        self.length = np.linalg.norm(self.step, axis=1)
        if not self.length.all():
            raise ValueError("a street line repeats a point, see without_repeats()")
        self.edge_of = np.array([k for k, e in enumerate(edges) for _ in e["line"][:-1]], int)
        lengths = [np.linalg.norm(np.diff(np.array(e["line"], float), axis=0), axis=1) for e in edges]
        self.before = np.concatenate([np.concatenate([[0], np.cumsum(s)[:-1]]) for s in lengths])   # metres before a segment
        self.edge_length = np.array([s.sum() for s in lengths])
        self.is_path = np.array([str(edges[k]["id"]).startswith("path") for k in self.edge_of], bool)
        self.window = np.array([edges[k].get("window", [np.inf, -np.inf]) for k in self.edge_of], float)

    def distances(self, p):
        """Distance of a point to every segment, and how far along each (0 to 1) its foot lies."""
        u = np.clip(((p - self.start) * self.step).sum(1) / np.maximum(self.length ** 2, 1e-9), 0, 1)
        return np.linalg.norm(self.start + u[:, None] * self.step - p, axis=1), u

    def nearest(self, p):
        """Nearest segment; the path of the camera only where no street is close."""
        d, _ = self.distances(p)
        street = np.where(self.is_path, np.inf, d)
        return int(street.argmin() if street.min() <= STREET_FIRST_M else d.argmin())

    def nearest_in_visit(self, p, time):
        """Nearest segment, or None when a photo taken at `time` does not belong to the visit chosen for that street."""
        d, _ = self.distances(p)
        open_now = (self.window[:, 0] <= time) & (time <= self.window[:, 1])
        street = np.where(self.is_path, np.inf, d)
        j = int(street.argmin() if street.min() <= STREET_FIRST_M else np.where(self.is_path & ~open_now, np.inf, d).argmin())
        if not np.isfinite(self.window[j, 0]):          # a street without photos of its own: take the next one with a visit
            j = int(np.where(open_now, np.where(self.is_path, d + STREET_FIRST_M, d), np.inf).argmin())
            return j if open_now[j] and d[j] < OTHER_STREET_M else None
        return j if open_now[j] else None

    def direction(self, j):
        return self.step[j] / self.length[j]

    def heading(self, j):
        return np.arctan2(self.step[j][1], self.step[j][0])

    def along(self, p, j):
        """Metres along the edge of segment j, and across it (left positive)."""
        h, r = self.direction(j), p - self.start[j]
        return self.before[j] + r @ h, r @ np.array([-h[1], h[0]])

    def side(self, p):
        """(edge number, left of it?) of the nearest street: cars with the same side can stand in one row."""
        j = self.nearest(p)
        h, r = self.step[j], p - self.start[j]
        return [int(self.edge_of[j]), bool(h[0] * r[1] - h[1] * r[0] > 0)]
