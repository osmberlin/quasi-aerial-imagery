#!/usr/bin/env python3
"""Choose the photos for the car layer: one visit per street edge -> photos.json.

Cars of several days on top of each other cannot be counted, so every street shows one visit only. A visit is a group of
photos beside the street without a pause of 20 minutes. Chosen is (D-187) one that covers at least 70 % of the edge, then one
on a Sunday between 6 and 16 h, when most cars are parked at home, then the better cover. Photos away from any street (a
car park) are kept when they belong to the visit of the nearest street; their own way takes the place of the street.

    select_photos.py --sections sections.txt --edges streets.geojson --camera-height 1.9 --out FOLDER/photos.json

--sections lists the section folders, one per line, in the order in which their mosaics were stacked: where a photo is in
several sections, the last one counts. A path may be relative to the list. Each section holds ingest/photos.csv, the COLMAP
models under scene/colmap/run/sparse and aligned/shifts.json. --edges are street centre lines (WGS84 LineStrings with the
properties `id` and `name`), cut at junctions.

An existing photos.json is kept when it was made from the same settings, streets, poses and placements (`made_from` in it).
Masks are named after the view they belong to, so a changed street or pose asks for new ones.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from streets import Streets, without_repeats
from survey import camera_of
from views import view_key

BESIDE_M = 12.0             # a photo this close to an edge line was taken on that street
AWAY_M = 45.0               # ... up to here it still belongs to the visit of that street
PAUSE_S = 1200
MARGIN_S = 45               # a visit's window is this much longer at both ends
GOOD_COVER = 0.7
SUNDAY_HOURS = range(6, 16)
RIDE_GAP_S = 8              # photos of one ride follow each other faster than this


def cover(places, length):
    """Share of an edge (probed every 4 m) that has a photo within 8 m along it."""
    probes = np.arange(2, max(length, 3), 4)
    return min(1, sum(np.any(np.abs(np.asarray(places) - q) <= 8) for q in probes) / max(1, len(probes)))


def split_visits(beside):
    """(time, metres along, photo) of one edge -> visits, cut where nobody took a photo for PAUSE_S."""
    visits = []
    for a in sorted(beside):
        if visits and a[0] - visits[-1][-1][0] < PAUSE_S:
            visits[-1].append(a)
        else:
            visits.append([a])
    return visits


def best_visit(visits, length, zone):
    """(visit, share of the edge it covers, on a Sunday in the preferred hours?)"""
    best = None
    for v in visits:
        share = cover([a[1] for a in v], length)
        begin = datetime.fromtimestamp(v[0][0], zone)
        sunday = begin.weekday() == 6 and begin.hour in SUNDAY_HOURS
        key = (share >= GOOD_COVER, sunday, round(float(share), 1), len(v))
        if best is None or key > best[0]:
            best = (key, v, share, sunday)
    return best[1:]


def choose(photos, edges, zone):
    """Gives every edge the `window` of its chosen visit and returns the photos of these visits, in order of time."""
    streets = Streets(edges)
    beside = [[] for _ in edges]
    for i, p in enumerate(photos):
        d, u = streets.distances(np.array(p["centre"][:2]))
        j = int(d.argmin())
        p["edge"], p["off"] = int(streets.edge_of[j]), float(d[j])
        if d[j] <= BESIDE_M:
            p["axis"] = streets.direction(j).tolist()
            beside[p["edge"]].append((p["time"], streets.before[j] + u[j] * streets.length[j], i))
    for k, edge in enumerate(edges):
        if beside[k]:
            visit, share, sunday = best_visit(split_visits(beside[k]), streets.edge_length[k], zone)
            edge.update(window=[visit[0][0] - MARGIN_S, visit[-1][0] + MARGIN_S], cover=float(share), sunday=bool(sunday))
    return [p for p in photos if p["off"] <= AWAY_M and "window" in edges[p["edge"]]
            and edges[p["edge"]]["window"][0] <= p["time"] <= edges[p["edge"]]["window"][1]]


def add_paths(photos):
    """Photos away from any street get the direction of the ride as axis. Returns the way of these rides as edges."""
    photos.sort(key=lambda p: (camera_of(p["name"]), p["time"]))
    follows = [False] + [0 < b["time"] - a["time"] < RIDE_GAP_S for a, b in zip(photos, photos[1:])] + [False]
    rides = []
    for i, p in enumerate(photos):
        if "axis" in p:
            continue
        if rides and i - rides[-1][-1] == 1 and p["time"] - photos[i - 1]["time"] < RIDE_GAP_S:
            rides[-1].append(i)
        else:
            rides.append([i])
    paths = []
    for k, ride in enumerate(rides):
        first, last = ride[0] - follows[ride[0]], ride[-1] + follows[ride[-1] + 1]      # with its neighbours on the street
        way = [photos[i]["centre"][:2] for i in range(first, last + 1)]
        for i in ride:
            step = np.subtract(way[min(i - first + 1, len(way) - 1)], way[max(i - first - 1, 0)])
            size = np.linalg.norm(step)
            photos[i]["axis"] = (step / size).tolist() if size > 0.3 else [1.0, 0.0]
        for q, (a, b) in enumerate(zip(way, way[1:])):
            if 0.5 < np.linalg.norm(np.subtract(b, a)) < 25:
                paths.append(dict(id=f"path-{k}-{q}", name=None, line=[a, b],
                                  window=[photos[first]["time"] - 5, photos[last]["time"] + 5]))
    return paths


def load_photos(sections, crs, cache):
    """All photos with a pose, in order of time; each from the topmost section and there from its largest model."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "signs"))
    from v2.poses import load_section
    every = {}
    for s in sections:
        models, crs, convention = load_section(s, s.name, "sparse", crs, cache)
        here = {}
        for m in models:
            for name, i in m.index.items():
                if m.times[i] and (name not in here or here[name]["size"] < len(m.frames)):
                    here[name] = dict(name=name, time=float(m.times[i]), section=str(s), convention=convention[m.name],
                                      centre=m.centres[i].tolist(), rotation=m.rots[i].tolist(), size=len(m.frames))
        if not here:
            print(f"WARNING: no photo with a pose and a capture time in {s}", flush=True)
        every.update({(n, round(p["time"])): p for n, p in here.items()})
    return sorted(every.values(), key=lambda p: p["time"]), crs


def load_edges(geojson, crs):
    from pyproj import Transformer
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    edges = [dict(id=str(f["properties"]["id"]), name=f["properties"].get("name"),
                  line=without_repeats([list(to_map.transform(*q[:2])) for q in f["geometry"]["coordinates"]]))
             for f in json.loads(Path(geojson).read_text())["features"]]
    return [e for e in edges if len(e["line"]) > 1]


def made_from(sections, edges, **settings):
    """Everything photos.json depends on: the settings, the street file by content, the files of a section by size and date."""
    stamps = {}
    for s in sections:
        files = [s / "ingest/photos.csv", s / "aligned/shifts.json", s / "models/gps_residual.json",
                 *sorted((s / "scene/colmap/run/sparse").glob("*/txt/images.txt"))]
        stamps[str(s)] = [[str(f.relative_to(s)), f.stat().st_size, int(f.stat().st_mtime)] for f in files if f.exists()]
    return dict(settings, edges=hashlib.sha256(Path(edges).read_bytes()).hexdigest(), sections=stamps)


def camera_heights(text):
    """"1.9" -> the same height for all; "8979=1.805,6340=1.95" -> per camera (photo name up to the first _)."""
    if "=" not in text:
        return lambda name: float(text)
    table = {k: float(v) for k, v in (part.split("=") for part in text.split(","))}
    return lambda name: table[camera_of(name)]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--sections", required=True, type=Path)
    a.add_argument("--edges", required=True, type=Path)
    a.add_argument("--camera-height", required=True, help='metres, or per camera: "8979=1.805,6340=1.95"')
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--crs", help="default: UTM zone of the first section")
    a.add_argument("--timezone", default="Europe/Berlin", help="for the preferred hours")
    a.add_argument("--cache", type=Path, help="folder that keeps the camera poses (default: poses/ beside --out)")
    o = a.parse_args()
    o.out.parent.mkdir(parents=True, exist_ok=True)
    sections = [(o.sections.parent / line.strip()).resolve() for line in o.sections.read_text().splitlines() if line.strip()]
    missing = [str(s) for s in sections if not (s / "ingest" / "photos.csv").exists()]
    if missing:
        sys.exit(f"no ingest/photos.csv in {missing}")
    source = made_from(sections, o.edges, camera_height=o.camera_height, crs=o.crs, timezone=o.timezone)
    if o.out.exists() and json.loads(o.out.read_text()).get("made_from") == source:
        print(f"{o.out}: kept, made from the same settings and files")
        return
    photos, crs = load_photos(sections, o.crs, o.cache or o.out.parent / "poses")
    edges, height = load_edges(o.edges, crs), camera_heights(o.camera_height)
    chosen = choose(photos, edges, ZoneInfo(o.timezone))
    if not chosen:
        sys.exit(f"none of {len(photos)} photos with a pose belongs to one of {len(edges)} streets: check --sections, --edges and --crs")
    away = sum("axis" not in p for p in chosen)
    paths = add_paths(chosen)
    for p in chosen:
        p["height"] = height(p["name"])
        p["masks"] = f"masks/{p['name']}_{p['time']:.0f}_{view_key(p)}_"
        for k in ("size", "edge", "off"):
            del p[k]
    tmp = o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(made_from=source, crs=crs, timezone=o.timezone, edges=edges + paths, photos=chosen)))
    os.replace(tmp, o.out)
    seen = [e for e in edges if "window" in e]
    print(f"{len(chosen)} of {len(photos)} photos, {away} of them away from a street; {len(seen)} of {len(edges)} edges have a "
          f"visit, {sum(e['sunday'] for e in seen)} of them on a Sunday in the preferred hours")


if __name__ == "__main__":
    main()
