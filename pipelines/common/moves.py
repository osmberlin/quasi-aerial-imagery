"""The placement of one ground model that align_models.py writes to shifts.json, for everything that has to sit on the
aligned mosaic (traffic signs): x -> centre + shift + scale * R(rotation, counter-clockwise) (x - centre), in metres of
the map CRS, applied to positions after the GPS fit of the model.
"""
from __future__ import annotations

import math

import numpy as np


class ModelMove:
    def __init__(self, shift=(0.0, 0.0), centre=(0.0, 0.0), rotation_deg=0.0, scale=1.0):
        self.shift, self.centre = np.asarray(shift, float), np.asarray(centre, float)
        self.angle, self.scale = math.radians(rotation_deg), float(scale)
        c, s = math.cos(self.angle), math.sin(self.angle)
        self.rot = np.array([[c, -s], [s, c]])
        self.rigid = rotation_deg == 0 and scale == 1      # a shift only: results stay exactly those of the shift

    @classmethod
    def from_entry(cls, entry: dict | None) -> "ModelMove":
        """One entry of shifts.json["models"]: `transform` when present (--method similarity), else `shift`."""
        entry = entry or {}
        return cls(**entry["transform"]) if entry.get("transform") else cls(entry.get("shift", (0.0, 0.0)))

    def __call__(self, xy):
        xy = np.asarray(xy, float)
        if self.rigid:
            return xy + self.shift
        return self.centre + self.shift + self.scale * (xy - self.centre) @ self.rot.T

    def inverse(self, xy):
        xy = np.asarray(xy, float)
        if self.rigid:
            return xy - self.shift
        return self.centre + (xy - self.centre - self.shift) @ self.rot / self.scale
