"""Frames in which the rider's own shadow lies on the ground, for `render_ground_ortho.py --own-shadow`.

    own_shadow.py PATCHES FRAMES OUT.json --crs EPSG:25832 [--height 1.95]

PATCHES: folder of `render_ground_ortho.py --export-patches` (without frame offsets), FRAMES: the photos (EXIF time with
offset to UTC). The sun's direction at that time and place says where the shadow must lie; a frame is listed only when
that strip is really darker than the ground on both sides of it, so clouds and shaded streets change nothing.
OUT.json: {frame name: [direction of the shadow (degrees clockwise from north), length (m), brightness strip / sides]}.
Directions are true north; the difference to grid north (below 2 degrees inside a UTM zone) is ignored.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HALF_WIDTH, LOW_HALF_WIDTH, LOW_PART = 0.5, 1.2, 0.6   # rider; bicycle seen from the side, up to this share of the length


def sun(unix_s: float, lat: float, lon: float) -> tuple[float, float]:
    """Azimuth (clockwise from north) and elevation of the sun in degrees; low-precision almanac formula, about 0.1 degrees."""
    d = unix_s / 86400 + 2440587.5 - 2451545.0
    g = math.radians((357.529 + 0.98560028 * d) % 360)
    ecl = math.radians((280.459 + 0.98564736 * d) % 360 + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    tilt = math.radians(23.439 - 3.6e-7 * d)
    ra, dec = math.atan2(math.cos(tilt) * math.sin(ecl), math.cos(ecl)), math.asin(math.sin(tilt) * math.sin(ecl))
    hour = math.radians(((18.697374558 + 24.06570982441908 * d) % 24) * 15 + lon) - ra
    la = math.radians(lat)
    el = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(hour))
    az = math.atan2(-math.sin(hour), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(hour))
    return math.degrees(az) % 360, math.degrees(el)


def along_across(rel: np.ndarray, direction_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance along the shadow and signed distance across it for positions (n, 2: east, north) relative to the camera."""
    a = math.radians(direction_deg)
    return rel[..., 0] * math.sin(a) + rel[..., 1] * math.cos(a), rel[..., 0] * math.cos(a) - rel[..., 1] * math.sin(a)


def in_shadow(rel: np.ndarray, direction_deg: float, length: float) -> np.ndarray:
    """Cells that the shadow of rider and bicycle can cover, with some margin."""
    t, s = along_across(rel, direction_deg)
    wide = np.where(t <= LOW_PART * length, LOW_HALF_WIDTH, HALF_WIDTH)
    return (t > -0.5) & (t < length + 0.3) & (np.abs(s) < wide)


def brightness_ratio(lum: np.ndarray, ok: np.ndarray, rel: np.ndarray, direction_deg: float, length: float) -> float | None:
    """Median brightness of the middle of the expected upper body and head against the ground on both sides."""
    t, s = along_across(rel, direction_deg)
    part = ok & (t > 0.55 * length) & (t < 0.9 * length)
    core = lum[part & (np.abs(s) < 0.2)]
    left, right = lum[part & (s < -0.9) & (s > -1.8)], lum[part & (s > 0.9) & (s < 1.8)]
    if min(len(core), len(left), len(right)) < 30:
        return None
    # the darker side counts: at the edge of a building's shadow one side is dark as well
    return float(np.median(core) / max(min(np.median(left), np.median(right)), 1.0))


def capture_times(frames: Path) -> dict[str, float]:
    """{name: unix time} of the photos whose EXIF holds the time and its offset to UTC."""
    raw = subprocess.check_output(["exiftool", "-j", "-n", "-DateTimeOriginal", "-OffsetTimeOriginal", str(frames)])
    out = {}
    for e in json.loads(raw):
        if e.get("DateTimeOriginal") and e.get("OffsetTimeOriginal"):
            try:
                out[Path(e["SourceFile"]).name] = datetime.strptime(
                    str(e["DateTimeOriginal"])[:19] + str(e["OffsetTimeOriginal"]).replace("Z", "+00:00"), "%Y:%m:%d %H:%M:%S%z").timestamp()
            except ValueError:
                pass
    return out


def main() -> int:
    from pyproj import Transformer
    from render_ground_ortho import read_patch_index

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patches", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--crs", required=True)
    ap.add_argument("--height", type=float, default=1.95, help="camera height; the shadow is taken 0.1 m longer (m)")
    ap.add_argument("--max-ratio", type=float, default=0.7, help="strip / sides below this: the shadow is there")
    ap.add_argument("--max-length", type=float, default=10.0, help="longer shadows are cut here (m)")
    args = ap.parse_args()
    index, times = read_patch_index(args.patches), capture_times(args.frames)
    to_ll = Transformer.from_crs(args.crs, "EPSG:4326", always_xy=True)
    todo = [(n, e, *to_ll.transform(*e["cam"][:2])) for n, e in index["frames"].items() if n in times]

    def look(item):
        name, e, lon, lat = item
        az, el = sun(times[name], lat, lon)
        if el < 3:
            return None
        length = min((args.height + 0.1) / math.tan(math.radians(el)), args.max_length)
        with np.load(args.patches / f"{Path(name).stem}.npz") as z:
            lum, ok = z["patch"].mean(-1), z["ok"]
        gsd = index["gsd"]
        x = index["e0"] + (e["x0"] + np.arange(e["w"]) + 0.5) * gsd - e["cam"][0]
        y = index["n1"] - (e["y0"] + np.arange(e["h"]) + 0.5) * gsd - e["cam"][1]
        rel = np.stack(np.meshgrid(x, y), -1)
        r = brightness_ratio(lum, ok, rel, az + 180, length)
        return None if r is None or r >= args.max_ratio else (name, [round((az + 180) % 360, 1), round(length, 2), round(r, 2)])

    with ThreadPoolExecutor(2) as pool:
        found = dict(x for x in pool.map(look, todo) if x)
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    tmp.write_text(json.dumps(found)); tmp.replace(args.output)
    print(f"own shadow in {len(found)} of {len(index['frames'])} frames ({len(todo)} with a capture time)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
