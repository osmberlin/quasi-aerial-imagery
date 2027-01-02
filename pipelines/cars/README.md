# Parked cars (optional)

ERP photos + COLMAP poses + street lines → a layer with one footprint per parked car, above the finished ground image. It is
a **help for a person who counts** parked cars, not a count (D-185). Example and short legend: [main README](../../README.md#parked-cars). The step is off: nothing else calls it, and without it the
chain and the ground image are the same.

```bash
third-party/fetch.sh vehicles                      # weights, 145 MB, Apache 2.0
uv venv --python 3.12 pipelines/cars/.venv
uv pip install --python pipelines/cars/.venv/bin/python -r pipelines/cars/requirements-detect.txt

CAMERA_HEIGHTS=1.9 pipelines/cars/run_cars.sh sections.txt streets.geojson town.tif data/<capture>/cars
```

`sections.txt` lists the section folders, `streets.geojson` holds street centre lines cut at junctions (`id`, `name`), `town.tif`
is the finished image, in the CRS of the photos. `run_cars.sh --help` lists the settings. A stopped run goes on with the same
command; another camera height, CRS, time zone, street file, pose or image makes again what depends on it. The GeoJSON is
written every time (seconds), the PMTiles only when the layer or the image changed, and then from the start.

**State:** the steps give the layer of R-315 on its stored detections (R-317, R-318). The detection and `run_cars.sh` as a
whole have not run on real photos in this form yet. The times below come from the exploratory scripts of R-315.

| Script | In → out | Time for Lörrach (18,409 photos, old scripts, R-315) |
|---|---|---|
| [`run_cars.sh`](run_cars.sh) | all steps below, heavy ones under the watchdog, then the PMTiles with [`survey_tiles.py --cars`](../5-export/README.md) | |
| [`select_photos.py`](select_photos.py) | sections + streets → `photos.json`: the photos of one visit per street | not measured |
| [`detect_vehicles.py`](detect_vehicles.py) | photos → `masks/`: every vehicle as a mask in two side views; own environment | 79 min, 0.28 s per photo, 1.8 GB |
| [`find_cars.py`](find_cars.py) | photos + masks + image → `run/cars.json` and `run/gaps.json` | 50 min with 3 processes |
| [`export_geojson.py`](export_geojson.py) | → `cars.geojson` in WGS84, one polygon per car and the time of the visit per street | seconds |

The modules behind them: [`views.py`](views.py) (side views), [`streets.py`](streets.py), [`geometry.py`](geometry.py),
[`survey.py`](survey.py) (photos and masks), [`follow.py`](follow.py), [`fit.py`](fit.py), [`places.py`](places.py).

## How it works

1. **One visit per street (D-187).** Cars of several days cannot be counted together. Each street gets the visit that covers it,
   a Sunday before other days. Photos away from a street, for instance on a car park, use the way of the ride instead.
2. **Separate the cars in the photo (D-183, D-184).** RF-DETR-Seg Large looks at one cylindrical view of 170° per side of the
   street. On the ground, touching cars can no longer be told apart.
3. **Follow.** The near side of a car covers a stretch of the street edge; photos whose stretches overlap show the same car.
4. **Fit.** A simple car body, 1.8 m wide, is laid on the ground so that its outline matches the masks of up to five photos.
   What another vehicle may hide does not count.
5. **One car per place.** Fits at one place are merged, unless one photo shows both as two cars. A place that more
   photos show empty than occupied is dropped. Three more passes give a row one direction and take cars out of each other.
6. **Cars that ride along** with the camera are removed.
7. **Complete check.** Every vehicle within 13 m of a camera must lie under a footprint. What does not gets a second fit;
   what is still missing stands in `run/gaps.json`.

## The layer

| Property | Meaning | Colour in the PMTiles |
|---|---|---|
| `certain: true` | two photos or more, outline matches the masks by more than 65 % | blue |
| `certain: false` | one photo only or a poor match: look at the photo | orange |
| `driving: true` | one photo, along the street near its middle, and the image shows open ground | white outline |
| `visit` (point per street) | when the photos of this street were taken | label from zoom 18 |

`photo_names` names the photos that show the car. The [viewer](../../viewer/README.md) reads the same GeoJSON and shows the
polygons, not the points.

## Limits

Checked by eye on random samples in Lörrach (R-314, R-315); positions were never measured against anything outside the photos.
As a count, the method was within ±1 on 90 % of 21 street sides with 3 or more cars; a simple raster on the ground reached
86 % there, with a smaller summed error. The gain is in long and perpendicular rows ([learnings](../../docs/learnings.md#parked-cars)).

- Of about 44 certain footprints 2 were wrong, of about 10 uncertain ones about half (wrong, double or empty).
- 3.8 % of the vehicles near the camera have no footprint: driving cars, vans and campers larger than the car body,
  partly hidden cars, now and then a plain parked car.
- Driving cars cannot be told apart for sure: the white outline was right in about 17 of 30 cases, and a car that waits at a
  crossing can be blue.
- Cars on private ground are in the layer. Whether they count is for the person to decide.
- The ground is taken at the height of the street. Cars on a raised forecourt or in a garage are placed too near or too far.
- `photo_names`, `run/` and `masks/` lead to photos with people and number plates: publish the PMTiles, not these files.

## Tests

`pipelines/.venv/bin/python -m pytest -q pipelines/cars/tests`: geometry, choice of the visit, and a made-up street whose cars
must come back at their places. The detection model itself is not run there.
