"""Side views of a 360° photo: what a person sees who looks at right angles to the street, 170° wide and from 27° above to
66° below the horizon. The view is cylindrical, so a car close to the camera keeps its shape better than in a flat picture.

A photo is a dict of photos.json (see select_photos.py): `centre` (x, y, z in map coordinates), `rotation` (camera ray ->
map direction), `convention` (axes of the camera frame) and `axis` (direction of the street, unit vector in the map).
"""
import hashlib
import json

import cv2
import numpy as np

SIDES = ("left", "right")
WIDTH, FIELD_DEG = 1536, 170.0
FOCAL = WIDTH / np.radians(FIELD_DEG)                 # pixels per radian and per unit of tan(elevation)
HORIZON = int(FOCAL * np.tan(np.radians(27)))         # row of the horizon
HEIGHT = HORIZON + int(FOCAL * np.tan(np.radians(66)))


def view_key(photo):
    """Short name for what the side views of a photo look like: another street axis, pose or view size gives another key."""
    shape = [WIDTH, HEIGHT, FIELD_DEG, photo["convention"], np.round(photo["axis"], 6).tolist(), np.round(photo["rotation"], 6).tolist()]
    return hashlib.sha256(json.dumps(shape).encode()).hexdigest()[:10]


def view_axes(photo, side):
    """(ahead, right) of a side view as unit vectors in the map: `ahead` points away from the street axis."""
    a = np.array([*photo["axis"], 0.0])
    ahead = np.array([-a[1], a[0], 0.0]) * (1 if side == "left" else -1)
    return ahead, np.cross(ahead, [0, 0, 1.0])


def view_rays(photo, side, col, row):
    """Map directions of view pixels (not normalised; the horizontal part has length 1)."""
    ahead, right = view_axes(photo, side)
    az = (np.asarray(col) + 0.5 - WIDTH / 2) / FOCAL
    down = (np.asarray(row) + 0.5 - HORIZON) / FOCAL
    return np.cos(az)[..., None] * ahead + np.sin(az)[..., None] * right - down[..., None] * np.array([0, 0, 1.0])


def render_view(erp, photo, side):
    """The side view (HEIGHT x WIDTH) cut from an equirectangular photo."""
    col, row = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    d = (view_rays(photo, side, col, row) @ np.array(photo["rotation"])).astype(np.float32)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    h, w = erp.shape[:2]
    sy = -1 if "y-up" in photo["convention"] else 1
    sz = -1 if "z-backward" in photo["convention"] else 1
    x = (np.arctan2(d[..., 0], sz * d[..., 2]) / 2 / np.pi + 0.5) * w - 0.5
    y = (np.arcsin(np.clip(sy * d[..., 1], -1, 1)) / np.pi + 0.5) * h - 0.5
    return cv2.remap(erp, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
