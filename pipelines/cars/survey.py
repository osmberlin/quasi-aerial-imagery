"""The chosen photos with their streets and vehicle masks (photos.json of select_photos.py, masks of detect_vehicles.py)."""
import json
from pathlib import Path

import cv2
import numpy as np

from streets import Streets
from views import HEIGHT, SIDES, WIDTH, view_axes, view_rays

MASK_STEP = 2       # masks are stored at half the size of the view ...
FIT_STEP = 4        # ... and compared with the car body at a quarter of that
MIN_SCORE = 0.4     # a detection counts from here
MIN_PIXELS = 60


def camera_of(name):
    """Camera of a photo: its file name up to the first underscore."""
    return name.split("_")[0]


def pack_masks(masks):
    """Masks of a view (n, HEIGHT, WIDTH) as stored: every second pixel, eight to a byte."""
    return np.packbits(masks[:, ::MASK_STEP, ::MASK_STEP], axis=-1)


def shrink(mask):
    size = (WIDTH // MASK_STEP // FIT_STEP, HEIGHT // MASK_STEP // FIT_STEP)
    return cv2.resize(mask * 255, size, interpolation=cv2.INTER_AREA) > 127


class Survey:
    def __init__(self, photos_json):
        self.folder = Path(photos_json).resolve().parent
        data = json.loads(Path(photos_json).read_text())
        self.photos, self.crs = data["photos"], data["crs"]
        self.streets = Streets(data["edges"])
        self.edge_by_id = {e["id"]: e for e in data["edges"]}
        self.centres = np.array([p["centre"][:2] for p in self.photos])
        self.times = np.array([p["time"] for p in self.photos])
        self._any = {}

    def mask_files(self):
        return [self.folder / f"{p['masks']}{side}.npz" for p in self.photos for side in SIDES]

    def masks(self, n, side):
        """(masks (k, rows, columns) of 0 and 1, scores) of one side view."""
        z = np.load(self.folder / f"{self.photos[n]['masks']}{side}.npz")
        if not len(z["s"]):
            return np.zeros((0, HEIGHT // MASK_STEP, WIDTH // MASK_STEP), np.uint8), z["s"]
        return np.unpackbits(z["m"], axis=-1)[..., :WIDTH // MASK_STEP], z["s"]

    def any_vehicle(self, n, side):
        """Where a side view shows any vehicle, at the size used for fitting."""
        if len(self._any) > 400:
            self._any.clear()
        if (n, side) not in self._any:
            self._any[n, side] = shrink(self.masks(n, side)[0].any(0).astype(np.uint8))
        return self._any[n, side]

    def vehicles(self, n):
        """Every vehicle of a photo whose foot can be laid on the ground: a dict per mask, best score first.

        `ground` are the map positions of its lowest pixels (one per column), `range` their distance from the camera and
        `lateral` the part of it at right angles to the street. A mask that mostly repeats a better one is left out.
        """
        photo = self.photos[n]
        centre = np.array(photo["centre"])
        for side in SIDES:
            masks, scores = self.masks(n, side)
            ahead, _ = view_axes(photo, side)
            kept = []
            for k in np.argsort(-scores):
                m = masks[k]
                size = int(m.sum())
                if scores[k] < MIN_SCORE or size < MIN_PIXELS or \
                        any((m & masks[q]).sum() > 0.6 * min(size, masks[q].sum()) for q in kept):
                    continue
                kept.append(k)
                cols = np.flatnonzero(m.any(0))
                rows = m.shape[0] - 1 - m[::-1].argmax(0)[cols]
                at_bottom = rows >= m.shape[0] - 2
                d = view_rays(photo, side, cols * 2 + 0.5, rows * 2 + 0.5)
                good = (d[:, 2] < -0.03) & ~at_bottom
                if good.sum() < 4:
                    continue
                ground = centre[:2] + d[good, :2] * (photo["height"] / -d[good, 2])[:, None]
                yield dict(photo=n, side=side, mask=int(k), score=float(scores[k]), pixels=size, ground=ground,
                           range=np.linalg.norm(ground - centre[:2], axis=1), lateral=(ground - centre[:2]) @ ahead[:2],
                           cut=bool(cols.min() < 2 or cols.max() > m.shape[1] - 3), low=float(at_bottom.mean()))

    def nearest_foot(self, v):
        """(distance, position) of the part of a vehicle's foot that is closest to the camera."""
        near = np.percentile(v["range"], 20)
        return near, np.median(v["ground"][v["range"] <= near + 0.8], axis=0)
