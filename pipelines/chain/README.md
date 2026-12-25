# chain: many street sections, unattended

Turns the photos of a survey, split into street sections, into an aligned ground mosaic, a car layer and a traffic-sign
layer per section. It only calls the pipeline steps; each step is described in its own README.

| File | What it does |
|---|---|
| [supervise.py](supervise.py) | runs the steps of many sections, two or three side by side, within memory and disk limits |
| [section_step.sh](section_step.sh) | one step of one section; can be called by hand |
| [usable_models.py](usable_models.py) | which COLMAP models are rendered: at least 20 images and not collapsed against GPS |
| [stage_photos.py](stage_photos.py) | links the source photos of a section into one folder |
| [archive.sh](archive.sh) | moves finished work folders to another disk, checks them, leaves symlinks |

Steps: `ingest poses labels ground align signs archive`. Each leaves `<section>/<step>.done`. Delete the marker to repeat
a step; an interrupted step continues.

```bash
nohup caffeinate -i pipelines/.venv/bin/python pipelines/chain/supervise.py <config.sh> S002 S001 >> supervise.log 2>&1 &
```

The config is a small zsh file with the paths of the survey (see the header of `section_step.sh`); it stays outside git.
`REFERENCE` names the orthophoto to align with: `lgl` (Baden-Württemberg, default), `ign` (France, not yet run with real data)
or `none`; without one the mosaic stays at the accuracy of GPS (D-165).
While it runs, `sections/state.json` shows the state, `sections/ALERT.txt` collects everything that needs a person, and the
files `STOP`, `STOP_NOW` and `DAY` in `sections/` steer it (see `supervise.py --help`).

The `poses` step needs the environment of [`../3-poses/global/`](../3-poses/global/README.md) (D-159). `ground` aligns the
photos with `--method verified` (D-161) and averages 3 x 3 points per cell (D-163); `CAMERA_HEIGHTS` in the config gives single
cameras their own height (D-164). `align` fits the models to each other (D-158) and lays a smooth displacement against the
orthophoto over them (D-162). The signs follow the same placement.

Order that saves time: the models are checked before the labels step, so frames that end in no usable model are not
segmented.

## A video in place of a photo series

The header of `section_step.sh` lists the settings. Example, a bike ride filmed as time-lapse with a
GoPro MAX 2, one frame every 2 m:

```bash
DS=<run folder>                 # holds sections/<id>/
VIDEO=<capture>.360             # ingest thins it to SPACING metres and writes photos.csv as for photos
SPACING=2
MASK=<helmet mask>.png
CRS=EPSG:25832
CAMERA_HEIGHT=1.90
POSES=mapper                    # the global solver bent a part of this ride (2026-12-25)
PLATES=1
REFERENCE=ign
SKIP_STEPS="archive"
SKY_FROM_LABELS=1               # clouds gave two thirds of the matches
RIG_ARGS="--rim-px 30"          # a passenger on the back seat
```

`supervise.py` plans by the photo table and refuses a config with `VIDEO` or `SKIP_STEPS`; call the steps by hand:

```bash
for s in ingest poses labels ground align signs; do pipelines/chain/section_step.sh <config.sh> <section id> $s || break; done
```

`PLATES=1` finds licence plates in the photos and adds them to the per-frame masks, so the renderer takes the place from
another photo or leaves a hole. The photos stay as they are: features, labels and signs still see all of them. The search
runs in the photos because the detector misses most plates in the finished image, where they are stretched. It also misses
some in the photos, so look at the finished image before publishing it. Switched on
later, delete `labels.done`, `ground.done` and `align.done`; the images rendered before are set aside and made again.
