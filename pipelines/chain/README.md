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
