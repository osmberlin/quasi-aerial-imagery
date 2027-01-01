#!/usr/bin/env python3
"""cars.json -> GeoJSON (WGS84) for survey_tiles.py --cars, the viewer or any GIS.

    export_geojson.py photos.json cars.json cars.geojson

One polygon per car: `certain` (seen in two photos or more, outline matches), `driving` (only where it may have been driving,
see may_drive), `seen` (time of its first photo), `street`, `photos` (number) and `photo_names`. One point per street in the
middle of the edge with the time of the visit it shows (`visit`), since neighbouring streets can be from different days.
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from pyproj import Transformer

from geometry import footprint, line_angle
from select_photos import MARGIN_S
from streets import Streets

WEEKDAYS = ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")       # German, like the viewer and the layer


def when(seconds, zone):
    t = datetime.fromtimestamp(seconds, zone)
    return f"{WEEKDAYS[t.weekday()]} {t:%d.%m.} {t.hour}:{t:%M}"


def may_drive(car, streets):
    """Seen in one photo only, along the street, near its middle, and the image shows open ground there. Right in about 17 of
    30 cases (R-315), so it marks a car and never removes one."""
    if len(car["photos"]) > 1 or car["ground_share"] < 0.95 or abs(car["offset"]) >= 2.7:
        return False
    j = streets.nearest(np.array([car["x"], car["y"]]))
    return not streets.is_path[j] and bool(line_angle(car["heading"], streets.heading(j)) < np.radians(25))


def ring(points):
    """Closed ring, counter-clockwise as RFC 7946 wants it."""
    turn = sum((points[k][0] - points[k - 1][0]) * (points[k][1] + points[k - 1][1]) for k in range(len(points)))
    points = points[::-1] if turn > 0 else points
    return points + points[:1]


def to_geojson(survey, cars):
    zone = ZoneInfo(survey.get("timezone", "Europe/Berlin"))
    to_wgs = Transformer.from_crs(survey["crs"], "EPSG:4326", always_xy=True)
    streets, photos, features = Streets(survey["edges"]), survey["photos"], []
    for k, car in enumerate(cars, 1):
        corners = [[round(v, 8) for v in to_wgs.transform(float(x), float(y))] for x, y in footprint(car)]
        features.append(dict(
            type="Feature", geometry=dict(type="Polygon", coordinates=[ring(corners)]),
            properties=dict(id=k, photos=len(car["photos"]), certain=car["certain"],
                            **({"driving": True} if may_drive(car, streets) else {}),
                            seen=when(min(photos[n]["time"] for n in car["photos"]), zone), street=car["street"] or "",
                            photo_names=[photos[n]["name"] for n in car["photos"]])))
    for edge in survey["edges"]:
        if "window" not in edge or edge["id"].startswith("path"):
            continue
        line = np.array(edge["line"])
        at = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        middle = [float(np.interp(at[-1] / 2, at, line[:, i])) for i in (0, 1)]
        features.append(dict(
            type="Feature", geometry=dict(type="Point", coordinates=[round(v, 7) for v in to_wgs.transform(*middle)]),
            properties=dict(visit=when(edge["window"][0] + MARGIN_S, zone), edge=edge["id"], street=edge["name"] or "")))
    return dict(type="FeatureCollection", features=features)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    layer = to_geojson(json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()))
    out, text = Path(sys.argv[3]), json.dumps(layer, ensure_ascii=False)
    if not out.exists() or out.read_text() != text:         # an unchanged layer keeps its date: the PMTiles stay valid
        out.write_text(text)
    print(f"{sum('certain' in f['properties'] for f in layer['features'])} cars, "
          f"{sum('driving' in f['properties'] for f in layer['features'])} may have been driving, "
          f"{sum('visit' in f['properties'] for f in layer['features'])} streets")
