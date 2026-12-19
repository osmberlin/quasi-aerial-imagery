#!/usr/bin/env python3
"""Split a large city-wide set of 360 photos into processing sections that follow the street network.

Each section later goes through COLMAP and ground rendering (about 2.5 h per 1,200 photos), so a
section must be a connected piece of street with roughly 1,000-1,500 photos, and passes of
different days on the same street must land in the same section. Square tiles do not do that: they
cut streets at arbitrary places and mix unrelated streets. So the sections are grown along the OSM
street graph instead.

Steps: clip OSM streets to the municipal boundary and split them into segments at junctions
(long segments also at artificial nodes); drop photos that are too slow, too dark or too blurry;
match every remaining photo to the nearest segment whose direction agrees with the travel heading;
grow sections segment by segment (same street name first, then busiest segment) up to a target
photo count; merge small leftovers into a neighbour; list photos of neighbouring segments within
--overlap metres of the shared junction as overlap photos so that COLMAP sees the section
borders from both sides.

Inputs are only read. Needs numpy, scipy and pyproj (no shapely). Run it with the pipelines venv.
Output in --out DIR: sections.csv (one row per photo and section, role core or overlap),
sections.geojson (one MultiLineString per section) and summary.json (counts and size statistics).
sections.csv holds photo paths and positions: keep it out of git.

Usage:
  make_sections.py --photos exif.csv --streets hw.geojsonseq --boundary loerrach.geojson \\
      --out DIR [--target 1300 --max 1600 --max-merge 1900 --min 300 --overlap 30 --focus LAT,LON,RADIUS_M]

exif.csv is an exiftool CSV with the columns SourceFile, SerialNumber,
DateTimeOriginal, SubSecTimeOriginal, GPSLatitude, GPSLongitude, ExposureTime and ISO.
"""

import argparse
import calendar
import csv
import heapq
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

ROAD_TYPES = {
    "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
    "primary_link", "secondary_link", "tertiary_link",
}
SNAP_M = 0.5            # coordinates closer than this are the same graph node
SPLIT_LEN_M = 500.0     # long segments are cut at vertices after this length (artificial nodes)
CHUNK_M = 10.0          # streets are cut into chunks of at most this length for matching
MATCH_M = 15.0          # photo to street distance
HEADING_TOL_DEG = 45.0
MIN_SPEED_KMH = 3.0
MAX_ISO = 1600
MAX_EXPOSURE_S = 1 / 250
TRACK_GAP_S = 10.0
BRIDGE_M = 150.0        # photo segments may be linked across unphotographed streets up to this length
ORPHAN_M = 50.0         # unmatched photos join the section of the nearest matched photo within this


def fail(msg):
    print(f"make_sections: error: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------

def parse_time(date_time, subsec):
    """Epoch seconds from 'YYYY:MM:DD HH:MM:SS' plus a sub-second field (spaces mean 0)."""
    t = calendar.timegm(time.strptime(date_time.strip(), "%Y:%m:%d %H:%M:%S"))
    digits = (subsec or "").replace(" ", "0").strip()
    if digits.isdigit():
        t += int(digits) / 10 ** len(digits)
    return t


def read_photos(path, drops):
    """Rows with GPS, deduplicated by serial + capture time. Counts dropped rows in `drops`."""
    rows, seen = [], set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            drops["input"] += 1
            try:
                lat, lon = float(r["GPSLatitude"]), float(r["GPSLongitude"])
                t = parse_time(r["DateTimeOriginal"], r["SubSecTimeOriginal"])
            except (ValueError, KeyError, TypeError):
                drops["no_gps_or_time"] += 1
                continue
            key = (r["SerialNumber"], r["DateTimeOriginal"], (r["SubSecTimeOriginal"] or "").replace(" ", "0"))
            if key in seen:
                drops["duplicate"] += 1
                continue
            seen.add(key)
            try:
                iso = float(r["ISO"])
            except ValueError:
                iso = 0.0
            try:
                exp = float(r["ExposureTime"])
            except ValueError:
                exp = 0.0
            rows.append({"path": r["SourceFile"], "serial": r["SerialNumber"],
                         "time_text": r["DateTimeOriginal"], "t": t, "lat": lat, "lon": lon,
                         "iso": iso, "exp": exp})
    return rows


def read_boundary(path):
    """Polygon rings as a list of (N, 2) lon/lat arrays; outer rings and holes together (even-odd)."""
    with open(path) as f:
        d = json.load(f)
    geom = d["features"][0]["geometry"] if d["type"] == "FeatureCollection" else (
        d["geometry"] if d["type"] == "Feature" else d)
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [np.asarray(ring, dtype=float)[:, :2] for poly in polys for ring in poly]


def points_in_rings(px, py, rings):
    """Even-odd ray casting for many points against all rings (projected coordinates)."""
    inside = np.zeros(len(px), dtype=bool)
    for ring in rings:
        x0, y0 = ring[:-1, 0], ring[:-1, 1]
        x1, y1 = ring[1:, 0], ring[1:, 1]
        for ax, ay, bx, by in zip(x0, y0, x1, y1):
            if ay == by:
                continue
            crosses = (ay > py) != (by > py)
            xi = ax + (py - ay) * (bx - ax) / (by - ay)
            inside ^= crosses & (px < xi)
    return inside


def read_ways(path):
    """Road LineStrings as (lon/lat array, name, highway, osm id)."""
    ways = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip("\x1e\n\r \t")
            if not line:
                continue
            ft = json.loads(line)
            g, p = ft.get("geometry") or {}, ft.get("properties") or {}
            if g.get("type") != "LineString" or p.get("highway") not in ROAD_TYPES:
                continue
            c = np.asarray(g["coordinates"], dtype=float)[:, :2]
            if len(c) < 2:
                continue
            ways.append((c, p.get("name") or "", p["highway"], p.get("@id", i)))
    return ways


# ---------------------------------------------------------------------------------------------
# Street graph
# ---------------------------------------------------------------------------------------------

def polyline_midpoint(xy):
    seg = np.hypot(*np.diff(xy, axis=0).T)
    half = seg.sum() / 2
    cum = np.cumsum(seg)
    i = int(np.searchsorted(cum, half))
    i = min(i, len(seg) - 1)
    f = (half - (cum[i] - seg[i])) / seg[i] if seg[i] > 0 else 0
    return xy[i] + f * (xy[i + 1] - xy[i])


def build_graph(ways_xy, rings_xy):
    """Clip ways to the boundary, snap coordinates and split at junctions.

    Returns segments: list of dicts with node a/b (ints), name, coords (N, 2), length (m);
    and node coordinates array.
    """
    kept = []
    for xy, name, hw, oid in ways_xy:
        mid = polyline_midpoint(xy)
        kept.append((xy, name, hw, oid, mid))
    mids = np.array([k[4] for k in kept])
    inside = points_in_rings(mids[:, 0], mids[:, 1], rings_xy)
    kept = [k for k, ok in zip(kept, inside) if ok]

    # Snap vertices; drop consecutive duplicates.
    snapped = []
    use = Counter()
    for xy, name, hw, oid, _ in kept:
        keys = [(int(round(x / SNAP_M)), int(round(y / SNAP_M))) for x, y in xy]
        out_keys, out_xy = [keys[0]], [xy[0]]
        for k, p in zip(keys[1:], xy[1:]):
            if k != out_keys[-1]:
                out_keys.append(k)
                out_xy.append(p)
        if len(out_keys) < 2:
            continue
        snapped.append((out_keys, np.asarray(out_xy), name, hw))
        for k in out_keys:
            use[k] += 1

    # Junction: shared by two or more way vertices, or a way end.
    junction = {k for k, c in use.items() if c >= 2}
    for keys, _, _, _ in snapped:
        junction.add(keys[0])
        junction.add(keys[-1])

    node_id, node_xy = {}, []

    def nid(key, p):
        if key not in node_id:
            node_id[key] = len(node_xy)
            node_xy.append(p)
        return node_id[key]

    segments = []
    for keys, xy, name, hw in snapped:
        start, acc = 0, 0.0
        for i in range(1, len(keys)):
            acc += float(np.hypot(*(xy[i] - xy[i - 1])))
            last = i == len(keys) - 1
            if keys[i] in junction or last or acc >= SPLIT_LEN_M:
                pts = xy[start:i + 1]
                a, b = nid(keys[start], xy[start]), nid(keys[i], xy[i])
                segments.append({"a": a, "b": b, "name": name, "hw": hw, "xy": pts,
                                 "length": float(np.hypot(*np.diff(pts, axis=0).T).sum())})
                start, acc = i, 0.0
    return segments, np.asarray(node_xy)


def chunk_streets(segments):
    """Cut segment polylines into short chunks for photo matching."""
    p0, p1, owner = [], [], []
    for si, s in enumerate(segments):
        for a, b in zip(s["xy"][:-1], s["xy"][1:]):
            n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / CHUNK_M)))
            t = np.linspace(0, 1, n + 1)
            pts = a[None, :] + t[:, None] * (b - a)[None, :]
            p0.append(pts[:-1])
            p1.append(pts[1:])
            owner.extend([si] * n)
    return np.vstack(p0), np.vstack(p1), np.asarray(owner)


# ---------------------------------------------------------------------------------------------
# Photos: filter and match
# ---------------------------------------------------------------------------------------------

def track_features(photos, xy):
    """Speed (m/s) and heading (rad) per photo from the time neighbours of the same camera.

    A neighbour is the previous/next photo of the same serial with a gap of at most TRACK_GAP_S.
    Photos without any neighbour get NaN for both.
    """
    n = len(photos)
    speed = np.full(n, np.nan)
    heading = np.full(n, np.nan)
    by_cam = defaultdict(list)
    for i, p in enumerate(photos):
        by_cam[p["serial"]].append(i)
    for idx in by_cam.values():
        idx.sort(key=lambda i: photos[i]["t"])
        for pos, i in enumerate(idx):
            prev = idx[pos - 1] if pos > 0 else None
            nxt = idx[pos + 1] if pos + 1 < len(idx) else None
            if prev is not None and photos[i]["t"] - photos[prev]["t"] > TRACK_GAP_S:
                prev = None
            if nxt is not None and photos[nxt]["t"] - photos[i]["t"] > TRACK_GAP_S:
                nxt = None
            if prev is not None and nxt is not None:
                a, b = prev, nxt
            elif prev is not None:
                a, b = prev, i
            elif nxt is not None:
                a, b = i, nxt
            else:
                continue
            dt = photos[b]["t"] - photos[a]["t"]
            d = xy[b] - xy[a]
            if dt > 0:
                speed[i] = float(np.hypot(*d)) / dt
            if np.hypot(*d) > 0.5:
                heading[i] = math.atan2(d[1], d[0])
    return speed, heading


def match_photos(xy, heading, p0, p1, owner):
    """Nearest segment within MATCH_M, preferring chunks whose direction agrees with the heading.

    Returns (segment index or -1 per photo, kind per photo: 0 unmatched, 1 heading match, 2 fallback).
    """
    mid = (p0 + p1) / 2
    tree = cKDTree(mid)
    k = 32
    dist_mid, idx = tree.query(xy, k=k, distance_upper_bound=MATCH_M + CHUNK_M / 2 + 1)
    valid = idx < len(mid)
    idx = np.where(valid, idx, 0)
    a, b = p0[idx], p1[idx]                       # (N, k, 2)
    ab = b - a
    ap = xy[:, None, :] - a
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
    d = np.hypot(*(xy[:, None, :] - (a + t[..., None] * ab)).transpose(2, 0, 1))
    d = np.where(valid, d, np.inf)
    ang = np.arctan2(ab[..., 1], ab[..., 0])
    diff = np.abs(((heading[:, None] - ang + math.pi / 2) % math.pi) - math.pi / 2)
    ok_dir = np.nan_to_num(diff, nan=math.pi) <= math.radians(HEADING_TOL_DEG)

    d_dir = np.where(ok_dir, d, np.inf)
    best_dir = d_dir.argmin(1)
    best_any = d.argmin(1)
    rows = np.arange(len(xy))
    has_dir = d_dir[rows, best_dir] <= MATCH_M
    has_any = d[rows, best_any] <= MATCH_M
    pick = np.where(has_dir, best_dir, best_any)
    seg = np.where(has_dir | has_any, owner[idx[rows, pick]], -1)
    kind = np.where(has_dir, 1, np.where(has_any, 2, 0))
    return seg, kind


# ---------------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------------

def grow_sections(segments, photos_per_seg, adjacency, target, max_photos):
    """Greedy growth. Returns section id per segment (-1 for segments without photos)."""
    n = len(segments)
    section = np.full(n, -1, dtype=int)
    candidates = [i for i in range(n) if photos_per_seg[i] > 0]
    order = sorted(candidates, key=lambda i: -photos_per_seg[i])
    next_id = 0
    for seed in order:
        if section[seed] != -1:
            continue
        sid = next_id
        next_id += 1
        section[seed] = sid
        total = photos_per_seg[seed]
        heap = []
        counter = 0

        def push_neighbours(s):
            nonlocal counter
            for nb in adjacency[s]:
                if section[nb] == -1 and photos_per_seg[nb] > 0:
                    same = segments[nb]["name"] != "" and segments[nb]["name"] == segments[s]["name"]
                    counter += 1
                    heapq.heappush(heap, (not same, -photos_per_seg[nb], counter, nb))

        push_neighbours(seed)
        while total < target and heap:
            _, _, _, nb = heapq.heappop(heap)
            if section[nb] != -1 or total + photos_per_seg[nb] > max_photos:
                continue
            section[nb] = sid
            total += photos_per_seg[nb]
            push_neighbours(nb)
    return section


def merge_small(section, photos_per_seg, adjacency, min_photos, max_photos):
    """Merge sections below min_photos into the neighbouring section with the fewest photos."""
    while True:
        ids = sorted({int(s) for s in section if s >= 0})
        size = {s: int(photos_per_seg[section == s].sum()) for s in ids}
        small = sorted((s for s in ids if size[s] < min_photos), key=lambda s: size[s])
        merged = False
        for s in small:
            neigh = set()
            for seg in np.where(section == s)[0]:
                for nb in adjacency[seg]:
                    if section[nb] not in (-1, s):
                        neigh.add(int(section[nb]))
            for t in sorted(neigh, key=lambda t: size[t]):
                if size[s] + size[t] <= max_photos:
                    section[section == s] = t
                    merged = True
                    break
            if merged:
                break
        if not merged:
            return section


def find_bridges(segments, adjacency, pps):
    """Links between photo segments across short chains of segments without photos.

    A gap (private road, filtered frames, GPS drop-out) would otherwise cut a street in two
    unconnected pieces. Returns {(s, t): [zero-photo segments on the shortest chain]} for photo
    segments s, t that do not share a node but are linked by a chain of at most BRIDGE_M metres.
    """
    bridges = {}
    for s in np.where(pps > 0)[0]:
        s = int(s)
        best = {s: 0.0}
        parent = {s: None}
        heap = [(0.0, s)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > best.get(u, math.inf):
                continue
            if u != s and pps[u] > 0:
                continue                         # do not walk through photo segments
            for nb in adjacency[u]:
                nd = d + (segments[nb]["length"] if pps[nb] == 0 else 0.0)
                if nd <= BRIDGE_M and nd < best.get(nb, math.inf):
                    best[nb] = nd
                    parent[nb] = u
                    heapq.heappush(heap, (nd, nb))
        for t in best:
            if t != s and pps[t] > 0 and t not in adjacency[s]:
                chain, u = [], parent[t]
                while u is not None and u != s:
                    chain.append(u)
                    u = parent[u]
                bridges[(s, t)] = chain
    return bridges


def components(section_segments, adjacency):
    """Number of connected components of a set of segments (adjacency = shared node)."""
    rest = set(section_segments)
    comps = 0
    while rest:
        comps += 1
        stack = [rest.pop()]
        while stack:
            s = stack.pop()
            for nb in adjacency[s]:
                if nb in rest:
                    rest.remove(nb)
                    stack.append(nb)
    return comps


# ---------------------------------------------------------------------------------------------

def stats(values):
    if not values:
        return None
    return {"min": round(float(min(values)), 2), "median": round(float(statistics.median(values)), 2),
            "max": round(float(max(values)), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", required=True, help="exiftool CSV")
    ap.add_argument("--streets", required=True, help="OSM highways as GeoJSON sequence")
    ap.add_argument("--boundary", required=True, help="municipal boundary GeoJSON")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--target", type=int, default=1300, help="target core photos per section")
    ap.add_argument("--max", type=int, default=1600, help="maximum core photos per section")
    ap.add_argument("--max-merge", type=int, default=1900,
                    help="limit used by the second merge pass for small sections that cannot join within --max")
    ap.add_argument("--min", type=int, default=300, help="sections below this are merged")
    ap.add_argument("--overlap", type=float, default=30.0, help="overlap distance in metres")
    ap.add_argument("--focus", help="LAT,LON,RADIUS_M: also report which sections cover this area")
    args = ap.parse_args()
    for p in (args.photos, args.streets, args.boundary):
        if not os.path.isfile(p):
            fail(f"not a file: {p}")
    os.makedirs(args.out, exist_ok=True)

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)

    def project(arr):
        x, y = to_utm.transform(arr[:, 0], arr[:, 1])
        return np.column_stack([x, y])

    # 1. Streets and graph.
    rings_xy = [project(r) for r in read_boundary(args.boundary)]
    ways = [(project(c), nm, hw, oid) for c, nm, hw, oid in read_ways(args.streets)]
    segments, node_xy = build_graph(ways, rings_xy)
    if not segments:
        fail("no streets inside the boundary")
    by_node = defaultdict(list)
    for i, s in enumerate(segments):
        by_node[s["a"]].append(i)
        if s["b"] != s["a"]:
            by_node[s["b"]].append(i)
    adjacency = [set() for _ in segments]
    for segs in by_node.values():
        for i in segs:
            adjacency[i].update(j for j in segs if j != i)
    p0, p1, owner = chunk_streets(segments)
    print(f"streets: {len(ways)} road ways read, {len(segments)} segments, "
          f"{sum(s['length'] for s in segments) / 1000:.1f} km", file=sys.stderr)

    # 2. Photos and filters.
    drops = Counter()
    photos = read_photos(args.photos, drops)
    xy = project(np.array([[p["lon"], p["lat"]] for p in photos]))
    speed, heading = track_features(photos, xy)
    keep = np.ones(len(photos), dtype=bool)
    for i, p in enumerate(photos):
        if speed[i] < MIN_SPEED_KMH / 3.6:     # NaN speed (isolated frame) is kept
            reason = "slower_than_3kmh"
        elif p["iso"] > MAX_ISO:
            reason = "iso_above_1600"
        elif p["exp"] > MAX_EXPOSURE_S:
            reason = "exposure_longer_than_1_250s"
        else:
            continue
        keep[i] = False
        drops[reason] += 1
    kidx = np.where(keep)[0]
    seg_of, kind = match_photos(xy[kidx], heading[kidx], p0, p1, owner)
    matched = seg_of >= 0
    print(f"photos: {len(photos)} with GPS, {len(kidx)} after filters, {int(matched.sum())} matched",
          file=sys.stderr)

    # Unmatched photos join the nearest matched photo within ORPHAN_M, else are dropped.
    photo_seg = np.full(len(photos), -1)
    photo_seg[kidx[matched]] = seg_of[matched]
    orphan = kidx[~matched]
    orphan_assigned = 0
    if len(orphan) and matched.any():
        tree = cKDTree(xy[kidx[matched]])
        d, j = tree.query(xy[orphan], distance_upper_bound=ORPHAN_M)
        ok = np.isfinite(d)
        photo_seg[orphan[ok]] = seg_of[matched][j[ok]]
        orphan_assigned = int(ok.sum())
    drops["unmatched_no_street_within_50m"] = len(orphan) - orphan_assigned

    # 3. Sections. Orphans already count for their segment, so the size limits hold for core rows.
    pps = np.bincount(photo_seg[photo_seg >= 0], minlength=len(segments))
    bridges = find_bridges(segments, adjacency, pps)
    adj_photo = [{nb for nb in adjacency[i] if pps[nb] > 0} for i in range(len(segments))]
    for (a, b) in bridges:
        adj_photo[a].add(b)
        adj_photo[b].add(a)
    section = grow_sections(segments, pps, adj_photo, args.target, args.max)
    section = merge_small(section, pps, adj_photo, args.min, args.max)
    # Second pass: a small section whose neighbours are all near the maximum would stay alone.
    # Allow it to join the smallest neighbour up to --max-merge (a deviation from a hard --max).
    section = merge_small(section, pps, adj_photo, args.min, args.max_merge)
    # Compact ids in creation order (largest seed first).
    old = sorted({int(s) for s in section if s >= 0})
    remap = {o: i for i, o in enumerate(old)}
    section = np.array([remap.get(int(s), -1) if s >= 0 else -1 for s in section])
    n_sections = len(old)
    sec_name = [f"S{i + 1:03d}" for i in range(n_sections)]

    # 4. Rows: core and overlap.
    rows = []   # (photo index, section index, segment index, role)
    for i in np.where(photo_seg >= 0)[0]:
        s = int(photo_seg[i])
        rows.append((i, int(section[s]), s, "core"))
    near = defaultdict(list)        # (segment, node) -> photos within overlap distance of the node
    for i in np.where(photo_seg >= 0)[0]:
        s = int(photo_seg[i])
        for node in {segments[s]["a"], segments[s]["b"]}:
            if np.hypot(*(xy[i] - node_xy[node])) <= args.overlap:
                near[(s, node)].append(int(i))
    overlap_seen = set()
    for (h, node), plist in near.items():
        for g in by_node[node]:
            if g == h or section[g] < 0 or section[g] == section[h]:
                continue
            for i in plist:
                if (i, int(section[g])) not in overlap_seen:
                    overlap_seen.add((i, int(section[g])))
                    rows.append((i, int(section[g]), h, "overlap"))
    rows.sort(key=lambda r: (r[1], r[3] != "core", photos[r[0]]["serial"], photos[r[0]]["t"]))

    with open(os.path.join(args.out, "sections.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_path", "serial", "capture_time", "lat", "lon", "section_id", "segment_id", "role"])
        for i, sec, seg, role in rows:
            p = photos[i]
            w.writerow([p["path"], p["serial"], p["time_text"], f"{p['lat']:.7f}", f"{p['lon']:.7f}",
                        sec_name[sec], seg, role])

    # 5. GeoJSON and summary.
    core_count = Counter(r[1] for r in rows if r[3] == "core")
    over_count = Counter(r[1] for r in rows if r[3] == "overlap")
    features, km, sizes, comps_per_section = [], [], [], {}
    for s in range(n_sections):
        segs = [i for i in range(len(segments)) if section[i] == s]
        photo_segs = set(segs)
        for (a, b), chain in bridges.items():
            if a in photo_segs and b in photo_segs:
                segs.extend(c for c in chain if c not in photo_segs)
                photo_segs.update(chain)
        segs = sorted(set(segs))
        comps_per_section[sec_name[s]] = components(segs, adjacency)
        lines = []
        for i in segs:
            lon, lat = to_wgs.transform(segments[i]["xy"][:, 0], segments[i]["xy"][:, 1])
            lines.append([[round(float(a), 6), round(float(b), 6)] for a, b in zip(lon, lat)])
        names = Counter()
        for i in segs:
            if segments[i]["name"]:
                names[segments[i]["name"]] += int(pps[i])
        street_km = sum(segments[i]["length"] for i in segs) / 1000
        km.append(street_km)
        sizes.append(core_count[s])
        features.append({"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": lines},
                         "properties": {"id": sec_name[s], "photos_core": core_count[s],
                                        "photos_overlap": over_count[s], "street_km": round(street_km, 2),
                                        "names": [n for n, _ in names.most_common(5)]}})
    with open(os.path.join(args.out, "sections.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False)

    summary = {
        "photos_in": drops["input"],
        "dropped": {k: v for k, v in drops.items() if k != "input"},
        "photos_after_filters": int(len(kidx)),
        "matched_heading": int((kind == 1).sum()),
        "matched_fallback_any_heading": int((kind == 2).sum()),
        "unmatched_joined_nearest_photo_within_50m": orphan_assigned,
        "photos_in_sections_core": int(sum(core_count.values())),
        "overlap_rows": int(sum(over_count.values())),
        "street_segments": len(segments),
        "street_km_total": round(sum(s["length"] for s in segments) / 1000, 1),
        "sections": n_sections,
        "photos_per_section": stats(sizes),
        "km_per_section": stats(km),
        # For each small section: its size and the sizes of the graph neighbours (merge blocked if > max).
        "sections_below_min": {
            sec_name[s]: {"photos": sizes[s], "neighbour_sections": {
                sec_name[t]: sizes[t] for t in sorted({int(section[nb]) for seg in np.where(section == s)[0]
                                                       for nb in adj_photo[seg] if section[nb] not in (-1, s)})}}
            for s in range(n_sections) if sizes[s] < args.min},
        "sections_above_max": {sec_name[s]: sizes[s] for s in range(n_sections) if sizes[s] > args.max},
        "sections_not_connected": {k: v for k, v in comps_per_section.items() if v != 1},
        "params": {"target": args.target, "max": args.max, "max_merge": args.max_merge, "min": args.min, "overlap_m": args.overlap},
    }
    if args.focus:
        lat, lon, rad = (float(v) for v in args.focus.split(","))
        cx, cy = to_utm.transform(lon, lat)
        in_area = [i for i in range(len(photos)) if photo_seg[i] >= 0 and np.hypot(*(xy[i] - (cx, cy))) <= rad]
        c = Counter(sec_name[int(section[photo_seg[i]])] for i in in_area)
        summary["focus"] = {"photos": len(in_area), "by_section": dict(c.most_common())}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
