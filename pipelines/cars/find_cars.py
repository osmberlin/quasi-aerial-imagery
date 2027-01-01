#!/usr/bin/env python3
"""Parked cars of a survey: photos.json + vehicle masks -> cars.json, one car body per car.

Stages, each in its own file below --out, each skipped when its file is newer than the one before it. When the photo list, the
image or the masks are others than in the last run (inputs in settings.json), all stages run again:
  fits.json        cars followed from photo to photo, one fitted body each
  merged.json      one car per place, checked against the photos that should show it
  riding.json      cars that drove beside the camera, taken out
  straight-<k>.json  three passes in which rows share a direction and cars do not overlap
  first.json       the cars of the first round
  gaps-first.json  vehicles that no footprint covers
  cars.json        with the second round for these gaps: the result
  gaps.json        what is still not covered: read it, it says what the layer misses

    find_cars.py photos.json --image finished.tif --out FOLDER [--jobs 3] [--max-offset 13]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import places
from fit import fit_track, refit
from follow import sightings, tracks
from geometry import Places
from survey import Survey

PASSES = 3
_survey = None


def _open(photos_json):
    global _survey
    cv2.setNumThreads(1)
    _survey = Survey(photos_json)


def _work(job):
    function, args = job
    return function(_survey, *args)


class Workers:
    """Runs function(survey, ...) for many arguments, in this process (--jobs 1) or in several."""

    def __init__(self, photos_json, jobs):
        self.pool = ProcessPoolExecutor(jobs, initializer=_open, initargs=(photos_json,)) if jobs > 1 else None
        if not self.pool:
            _open(photos_json)

    def map(self, function, arguments, chunk=8):
        jobs = [(function, a) for a in arguments]
        return list(self.pool.map(_work, jobs, chunksize=chunk) if self.pool else map(_work, jobs))

    def close(self):
        if self.pool:
            self.pool.shutdown()


class Stages:
    """Files of finished stages. A stage counts as done when its file is at least as new as all stages before it."""

    def __init__(self, folder, newest_input):
        self.folder, self.newest = folder, newest_input

    def run(self, name, make):
        file, t0 = self.folder / name, time.time()
        if file.exists() and file.stat().st_mtime >= self.newest:
            data = json.loads(file.read_text())
            print(f"{name}: kept", flush=True)
        else:
            data = json.loads(json.dumps(make()))       # the same numbers as after a restart
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, file)
            print(f"{name}: {len(data)} entries, {time.time() - t0:.0f} s", flush=True)
        self.newest = file.stat().st_mtime
        return data


def inputs(survey, photos_json, image_path):
    """Path, size and date of what the stages are made from; the masks as number, bytes and newest date."""
    files = survey.mask_files()
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} of {len(files)} mask files are missing, for instance {missing[0]}: run detect_vehicles.py first")
    masks = [f.stat() for f in files]
    seen = {k: [str(Path(f).resolve()), Path(f).stat().st_size, Path(f).stat().st_mtime] for k, f in (("photos", photos_json), ("image", image_path))}
    return dict(seen, masks=[len(masks), sum(s.st_size for s in masks), max(s.st_mtime for s in masks)])


def find_cars(photos_json, image_path, out, jobs=1, max_offset=13.0):
    survey = Survey(photos_json)
    image = places.Image(image_path, survey.crs)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(max_offset=max_offset, inputs=inputs(survey, photos_json, image_path))
    note = out / "settings.json"
    before = json.loads(note.read_text()) if note.exists() else None
    if before and before["max_offset"] != max_offset:
        sys.exit(f"{out} holds a run with --max-offset {before['max_offset']}: choose another folder")
    if before != settings:          # stages older than this file are not kept
        note.write_text(json.dumps(settings, indent=1))
    workers, stages = Workers(photos_json, jobs), Stages(out, note.stat().st_mtime)
    every_photo = range(len(survey.photos))

    def fits():
        found = [s for part in workers.map(sightings, [(n, max_offset) for n in every_photo]) for s in part]
        cars = tracks(found)
        print(f"{len(found)} sightings of {len(cars)} cars", flush=True)
        return workers.map(fit_track, [(c,) for c in cars], 4)

    def merged():
        cars = sorted(fitted, key=lambda c: (c["edge"], c["x"]))
        without = workers.map(places.photos_without, [(c,) for c in cars], 40)
        cars, same, dropped = places.merge([dict(c, without=w) for c, w in zip(cars, without)])
        print(f"same place {same}, more photos without than with it {dropped}", flush=True)
        return cars

    def straight():
        index = Places(cars)
        args = [(c, [o for o in index.near(c["x"], c["y"], 7) if o is not c], places.row_heading(c, index)) for c in cars]
        return workers.map(refit, args, 6)

    def first():
        return [dict(c, ground_share=image.ground_share(c), certain=places.is_certain(c)) for c in places.without_doubles(cars)]

    def gaps():
        index = Places(cars)
        around = [[c for c in index.near(*survey.centres[n], 22)] for n in every_photo]
        parts = workers.map(places.uncovered, [(n, around[n]) for n in every_photo])
        groups = places.group_gaps([v for _, found in parts for v in found])
        print(f"{sum(len(f) for _, f in parts)} of {sum(t for t, _ in parts)} vehicles near the camera have no footprint, "
              f"at {len(groups)} places", flush=True)
        return groups

    def second():
        rode = {}
        for c in riding:
            for n in c["photos"]:
                rode.setdefault(n, []).append((c["x"], c["y"]))
        groups = [[v for v in g if all(np.hypot(v["x"] - x, v["y"] - y) >= 6 for x, y in rode.get(v["photo"], ()))]
                  for g in missed]
        found = workers.map(places.fit_gap, [(g,) for g in groups if g], 1)
        return [c if "certain" in c else dict(c, ground_share=image.ground_share(c), certain=places.is_certain(c))
                for c in places.add_second_round(cars, found)]

    fitted = stages.run("fits.json", fits)
    cars = stages.run("merged.json", merged)
    standing, rides = places.riding_along(survey, cars, image)
    riding = stages.run("riding.json", lambda: rides)
    cars = [dict(c, row=survey.streets.side(np.array([c["x"], c["y"]]))) for c in standing]
    for k in range(1, PASSES + 1):
        cars = stages.run(f"straight-{k}.json", straight)
    cars = stages.run("first.json", first)
    missed = stages.run("gaps-first.json", gaps)
    cars = stages.run("cars.json", second)
    stages.run("gaps.json", gaps)
    workers.close()
    print(f"{len(cars)} cars, {sum(c['certain'] for c in cars)} certain, {len(riding)} sightings of cars riding along removed")
    return cars


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("photos_json")
    a.add_argument("--image", required=True, help="finished ground image (GeoTIFF, same CRS): tells ground from gaps")
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--jobs", type=int, default=3)
    a.add_argument("--max-offset", type=float, default=13.0, help="near side of a car at most this far from the edge line, m")
    o = a.parse_args()
    find_cars(o.photos_json, o.image, o.out, o.jobs, o.max_offset)
