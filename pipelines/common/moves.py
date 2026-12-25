"""The placement of one ground model that align_models.py writes to shifts.json, for everything that has to sit on the
aligned mosaic (traffic signs): x -> y = centre + shift + scale * R(rotation, counter-clockwise) (x - centre), in metres
of the map CRS, applied to positions after the GPS fit of the model. With a field (--reference-field) then y -> y + F(y).
"""
from __future__ import annotations

import math

import numpy as np


class Field:
    """A smooth displacement on a grid of points: bilinear between them, the value of the edge outside."""

    def __init__(self, origin, step, dx, dy, **_):
        self.origin, self.step = np.asarray(origin, float), float(step)
        self.d = np.stack([np.asarray(dx, float), np.asarray(dy, float)], 2)   # [north, east, (dx, dy)]

    def _cell(self, xy):
        n = np.array(self.d.shape[1::-1])
        p = np.clip((np.asarray(xy, float) - self.origin) / self.step, 0, n - 1)
        i = np.minimum(p.astype(int), np.maximum(n - 2, 0))
        j = np.minimum(i + 1, n - 1)
        u, v = np.moveaxis(p - i, -1, 0)[..., None]
        a, b, c, d = (self.d[r[..., 1], q[..., 0]] for r in (i, j) for q in (i, j))
        return u, v, a, b, c, d

    def __call__(self, xy):
        u, v, a, b, c, d = self._cell(xy)
        return (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * c + u * d)

    def inverse(self, xy):
        """x with x + F(x) = xy. F changes by 1 % at most, so every round gains two digits."""
        xy = np.asarray(xy, float)
        x = xy - self(xy)
        for _ in range(8):
            new = xy - self(x)
            done = np.abs(new - x).max(initial=0) < 1e-5
            x = new
            if done:
                break
        return x

    def turn(self, xy) -> np.ndarray:
        """Rotation (..., 2, 2) that the field gives to directions at xy."""
        xy = np.asarray(xy, float)
        east, north = ((self(xy + e) - self(xy - e)) / 20 for e in (np.array([10.0, 0]), np.array([0, 10.0])))
        a = (east[..., 1] - north[..., 0]) / 2
        return np.moveaxis(np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]), (0, 1), (-2, -1))


class ModelMove:
    def __init__(self, shift=(0.0, 0.0), centre=(0.0, 0.0), rotation_deg=0.0, scale=1.0, field: Field | None = None):
        self.shift, self.centre = np.asarray(shift, float), np.asarray(centre, float)
        self.angle, self.scale = math.radians(rotation_deg), float(scale)
        c, s = math.cos(self.angle), math.sin(self.angle)
        self.rot = np.array([[c, -s], [s, c]])
        self.field = field
        self.rigid = rotation_deg == 0 and scale == 1 and field is None  # a shift only: results stay exactly those of the shift

    @classmethod
    def from_entry(cls, entry: dict | None) -> "ModelMove":
        """One entry of shifts.json["models"]: `transform` when present (--method similarity), else `shift`; then `field`."""
        entry = entry or {}
        field = Field(**entry["field"]) if entry.get("field") else None
        return cls(**(entry.get("transform") or {"shift": entry.get("shift", (0.0, 0.0))}), field=field)

    def __call__(self, xy):
        xy = np.asarray(xy, float)
        if self.rigid:
            return xy + self.shift
        y = self.centre + self.shift + self.scale * (xy - self.centre) @ self.rot.T
        return y if self.field is None else y + self.field(y)

    def inverse(self, xy):
        xy = np.asarray(xy, float)
        if self.rigid:
            return xy - self.shift
        if self.field is not None:
            xy = self.field.inverse(xy)
        return self.centre + (xy - self.centre - self.shift) @ self.rot / self.scale

    def turn(self, xy) -> np.ndarray:
        """Rotation of directions at xy (positions before the placement): (2, 2) without a field, else (..., 2, 2)."""
        if self.field is None:
            return self.rot
        xy = np.asarray(xy, float)
        return self.field.turn(self.centre + self.shift + self.scale * (xy - self.centre) @ self.rot.T) @ self.rot
