# 4. Ground: project, align and blend

The ground image is not rasterised from a 3D model. For every output cell (2 cm by default) the
renderer looks up the pixel that sees it in the full-resolution source frames, assuming the ground
lies one camera height below the cameras. Then frames are aligned to each other and blended.
Why it is done this way: [docs/learnings.md#ground-rendering](../../docs/learnings.md#ground-rendering);
what did not work: [docs/failed-explorations.md](../../docs/failed-explorations.md).

| Script | What |
|---|---|
| [`render_ground_ortho.py`](render_ground_ortho.py) | the renderer: COLMAP model + frames + masks → RGBA GeoTIFF and a `.json` report. Blends `nearest` (sharp), `median` (clean, a little blurred), `twoband` (nearest detail on a smooth base, softer seams). Optional side files: `.labels.tif`, `.source.tif` (which frame), `.disagreement.tif` |
| [`calibrate_camera_height.py`](calibrate_camera_height.py) | camera height from the images: the height at which neighbouring frames show the same paving at the same place |
| [`coregister_frames.py`](coregister_frames.py) | per-frame ground offsets from optical flow between overlapping frames (`--export-patches` of the renderer in, `--frame-offsets` out); `--method verified` for photos several metres apart, see below |
| [`coregister_verified.py`](coregister_verified.py) | the method behind `--method verified` |
| [`own_shadow.py`](own_shadow.py) | which frames show the rider's own shadow, and where, from capture time, GPS and heading; the renderer prefers other frames there (`--own-shadow`, D-160) |
| [`merge_tiles.py`](merge_tiles.py) | merges tiles rendered with `--bbox` (and their side files); streams through `gdalbuildvrt` for large mosaics |
| [`car_layer.py`](car_layer.py) | car footprints where almost every frame labels a cell as vehicle |

## The standard ground product: `scene_ground.sh`

[`../scene_ground.sh`](../scene_ground.sh) chains these after `run_scene.sh` (D-099):

1. semantic labels per frame (skipped with `LABELS=<existing folder>`),
2. a base mosaic with labels,
3. co-registration of the frames on the ground with vehicles and people excluded (`ROUNDS`, 2; `COREG=verified ROUNDS=1` for
   photos several metres apart),
4. the ground without cars: `ground_nearest.tif` and `ground_twoband.tif` (the deliverable),
5. the car layer `cars.tif`,
6. in Berlin: kerb and marking metrics and a registration against the Straßenbefahrung ([`../evaluate/`](../evaluate/)).

```bash
LABELS=<labels> RENDER_MASK_DIR=<per-frame masks> \
  RENDER_ARGS="--strip 10 --max-range 12 --wall-range 6" \
  pipelines/scene_ground.sh <scene> <frames> <camera height in m> <out>
```

Every frame is decoded once per set of frame offsets: `scene_ground.sh` first exports a small patch per frame on the
ground grid (`--export-patches`, `--export-part K/N` for several processes; `patches-*`, about 1.6 MB per frame at 5 cm,
deleted after use), and tiles and co-registration read the patches (`--patches`). The label rules (`--exclude-groups`,
`--wall-range`) are applied when a patch is read, so one export serves renders with different rules. `--batch FILE` renders
many tiles in one process. `GPS_CACHE` keeps the EXIF positions of a frame folder.

`coregister_frames.py --method verified --labels <labels>` is for photos about 5 m apart, where the optical flow finds
almost nothing. It keeps the whole correlation surface of six blocks per photo pair, solves shift, heading, height and tilt
errors of all photos together, and corrects a photo only if that also raises the likelihood of blocks its solution did not
see (`--min-gain`). All photos of one camera (file name up to the first `_`) can share a height correction if it wins on
held-out blocks; the info file reports the height per camera (pass `--camera-height`). Read it from a model with that camera
alone: where two cameras cover one street, the renderer's ground mixes their heights. One round is enough. `--control` measures the false-match rate on displaced pairs. It writes six values
per photo (`--frame-offsets` takes 2, 3 or 6). 2,200 photos take under a minute and 0.9 GB with 3 threads.

Renders run in a grid of square tiles of about `TILE_M` metres (50) and are merged; tiles without track are skipped, a tile with its `.json` is kept on a restart, and each tile renders `TILE_MARGIN` metres (2) more than it keeps. `JOBS` tiles run side by side (default 1, 3 gives the same pixels 1.6 times faster on a free 24 GB Mac, R-221). Memory grows with the
tile area, not with the number of frames: on a 630 x 690 m route, 16 tiles peaked at 8 GB, 40 tiles
stayed under 7 GB (R-214). Each tile runs under the watchdog with `MAX_RSS_MB` (3500 by default).

Useful renderer options (pass them through `RENDER_ARGS`):

- `--strip M` — how far beside the track to render (default 4 m, `--max-range` 6 m); with `--max-range` larger than the
  strip the nearest frame still wins near the track, so the centre stays sharp.
- `--wall-range M` (needs labels) — pixels not labelled as ground are used only within M metres, so
  walls and hedges do not stretch into rays (walked captures: `--max-range 15 --wall-range 6`, D-120).
- `--camera-heights 8979=1.805,6340=1.95` — height above ground of single cameras (photo name up to the first `_`);
  `--camera-height` holds for the rest. Needed when cameras at different heights cover one street: the ground between
  photos is a mean over the three nearest cameras. `coregister_frames.py --method verified` measures the heights. Patches
  record them, so export and render need the same ones, and the co-registration reads them from there.
- `--samples N` — average N x N points per cell (default 1: the centre only). At 5 cm the photo is much finer than a cell
  near the camera, so one point gives speckled asphalt; 3 removes about half of it and gives the co-registration more to
  compare. Points on masked areas are left out, and vehicles are not mixed with ground. Patches record the value, so
  export and render need the same one.
- `--gsd` — pixel size; `scene_ground.sh` reads `GSD` (default 0.02).
- `--crs` — scene CRS; default is the UTM zone at the median GPS position (`ORTHO_CRS` also works).

`render_ground_ortho.py --help` lists every option; several (`--ground-dem`, `--ground-model`,
`--line-tiles`, `--raise-groups`, `--object-regions`) belong to experiments that are documented in the
logs but are not part of the standard product.

## Tests

```bash
pipelines/.venv/bin/python -m pytest -q pipelines/4-ground/tests
```
