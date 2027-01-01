#!/usr/bin/env python3
"""Find every vehicle in the two side views of the chosen photos with RF-DETR-Seg -> masks/<photo>_<time>_<side>.npz.

    detect_vehicles.py photos.json --weights rf-detr-seg-large.pt [--device mps|cuda|cpu] [--limit N]

Runs in an environment of its own (requirements-detect.txt). Resumable: photos with both files are skipped. Each file holds
`m` (masks at half size, eight pixels to a byte), `s` (scores) and `c` (COCO classes). Run it under common/guarded_run.sh.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from survey import pack_masks
from views import HEIGHT, SIDES, WIDTH, render_view

VEHICLES = (3, 6, 8)        # COCO: car, bus, truck
MIN_SCORE = 0.3             # kept in the file; find_cars.py counts from survey.MIN_SCORE
RESOLUTION = 504            # of the model (D-184)


def vehicles_only(found):
    """A detection result of the model -> arrays for one npz file."""
    keep = np.array([c in VEHICLES for c in found.class_id], bool) if len(found) else np.zeros(0, bool)
    if not keep.any():
        return dict(m=pack_masks(np.zeros((0, HEIGHT, WIDTH), bool)), s=np.zeros(0, np.float32), c=np.zeros(0, int))
    return dict(m=pack_masks(found.mask[keep]), s=found.confidence[keep], c=found.class_id[keep])


def save(file, arrays):
    """Write through a second name, so that a stopped run leaves no half file."""
    tmp = file.with_name(file.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, file)


def photo_file(photo):
    frames = Path(photo["section"]) / "ingest" / "frames"
    return next((f for end in (".jpg", ".JPG") if (f := frames / (photo["name"] + end)).exists()), None)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("photos_json", type=Path)
    a.add_argument("--weights", required=True, type=Path)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    a.add_argument("--readers", type=int, default=2, help="threads that read photos and cut the views")
    o = a.parse_args()
    if not o.weights.exists():
        sys.exit(f"{o.weights} is missing: third-party/fetch.sh vehicles")
    folder = o.photos_json.resolve().parent
    target = lambda p, side: folder / f"{p['masks']}{side}.npz"
    todo = [p for p in json.loads(o.photos_json.read_text())["photos"] if not all(target(p, s).exists() for s in SIDES)]
    todo = sorted(todo, key=lambda p: (p["section"], p["name"]))[:o.limit]
    print(f"{len(todo)} photos to do", flush=True)
    if not todo:
        return

    import torch
    from PIL import Image
    from rfdetr import RFDETRSegLarge
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = RFDETRSegLarge(pretrain_weights=str(o.weights), device=o.device, resolution=RESOLUTION)
    ready = queue.Queue(4)

    def read(part):
        try:
            for p in part:
                try:
                    file = photo_file(p)
                    erp = cv2.imread(str(file)) if file else None
                    ready.put((p, "no readable photo" if erp is None else {s: render_view(erp, p, s) for s in SIDES}))
                except Exception as error:      # one bad photo must neither end the run nor leave the main loop waiting
                    ready.put((p, repr(error)))
        finally:
            ready.put(None)

    for k in range(o.readers):
        threading.Thread(target=read, args=(todo[k::o.readers],), daemon=True).start()
    t0, done, failed, ended = time.time(), 0, [], 0
    while ended < o.readers:
        item = ready.get()
        if item is None:
            ended += 1
            continue
        photo, views = item
        if isinstance(views, str):
            failed.append(f"{photo['section']}: {photo['name']}: {views}")
            continue
        for side in SIDES:
            file = target(photo, side)
            file.parent.mkdir(parents=True, exist_ok=True)
            rgb = Image.fromarray(views[side][..., ::-1].copy())
            save(file, vehicles_only(model.predict(rgb, threshold=MIN_SCORE)))
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(todo)}, {(time.time() - t0) / done:.2f} s per photo", flush=True)
        if done % 250 == 0 and o.device == "mps":
            torch.mps.empty_cache()
    print(f"{done} photos done, {len(failed)} failed", *failed, sep="\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
