# Traffic signs, positions v2

[`locate_v2.py`](locate_v2.py) turns the detections of [`detect_classify.py`](detect_classify.py) into one layer for a
whole survey: one point per physical sign with its uncertainty, and a table of the photos that show it. It does not
replace [`locate_signs.py`](locate_signs.py) yet; both read the same detection files (with and without `schema: 2`).

```sh
# from pipelines/signs; one or more section folders
../.venv/bin/python -I locate_v2.py --out OUT --weights ../../third-party/panoramax-signs SECTION_DIR [SECTION_DIR ...]
../.venv/bin/python -m pytest -q tests/test_locate_v2.py
```

Read per section: `signs/run/det/`, `scene/colmap/run/<--models>/<k>/txt`, `ingest/photos.csv`, `aligned/shifts.json`.

| Option | Meaning |
|---|---|
| `--models` | model folder below `scene/colmap/run/`, default `sparse` |
| `--cache` | folder for parsed poses (npz); worth it when the models lie on a slow disk |
| `--placement` | `auto` (default): signs of sections with a field in `shifts.json` stay on it, signs of sections without one keep the placement of their present mosaic. `present`: all keep it. `adjusted`: all get the new shifts. Merging always uses the new shifts |
| `--keep-shifts` | same as `--placement present` |
| `--no-check` | skip the cross validation and the repeat test |
| `--jobs` | processes, default 2 |
| `--epoch` | year of the photos, for the plate motion |

## Method

1. **Rays.** Every box becomes a ray from the camera of its COLMAP model. Boxes of the same sign in overlapping views of
   one photo become one entry. Boxes below confidence 0.30 (`det_low`) and boxes without a sure class are weak: they
   may join a sign but never start one. The class rule is D-136; all named classes stay as votes. Photos that COLMAP
   put on a wrong spot (the position jumps or stands still while GPS moves on) are left out.
2. **Signs of one model.** Rays of any class are intersected pairwise and the best supported points are taken first. The
   class is a soft cost, so one misread photo does not split a sign. Each photo gives a sign at most one box and each box
   goes to at most one sign (Hungarian assignment per photo). Two signs above each other stay two. Two faces back to
   back are told apart by viewing direction and by the width of the boxes. Groups of few rays that disagree on the
   class are taken for chance crossings and split.
3. **Position.** Robust least squares over all rays, with 1.5 mrad per ray, 4 cm per camera position and 5 cm shared by
   the rays of one sign. The sign size is a fourth unknown with a weak prior (learned per class from well seen signs),
   which places signs seen once or from nearly one direction.
   **Ghosts.** Rays of two far signs can cross in front of both. A place is dropped when it was seen from more than 12 m
   only and photos of the same ride (15 min) pass clearly closer, look at the face and have no box there, or when at least
   three such photos outnumber the ones that show it by 0.6 to 1. A crossing lies in front of the true signs, so it comes
   out too small for its class: then one such photo is enough. When at most five boxes give less than 0.6 of the size of a class
   with one size, none is needed if every box also points (0.5°) at one of at least two other signs of the class further
   away; if not, the sign stays and is marked `doubtful`. Photos in
   which one lens gave no picture (`<section>/dead_lens.json`, written by `common/dead_lens.py`) do not count for what lies on
   that side. Signs with more than 8 clear boxes are never dropped. One sign that
   got two entries (same class and height, less than 0.4 m apart, boxes on each other in common photos) is folded.
4. **Between models.** See "Shifts". Then signs of different models that agree in class, facing, height and position
   are merged and their estimates combined.
5. **Photos.** Photos within 2 to 20 m, less than 60° off the face and with a predicted box of 30 px or more, but without
   a box, are listed as `expected_not_seen`.

## Shifts

Models are tied by photos that are in both, by the links in `shifts.json` and by constellations of at least two
agreeing signs on different poles. One robust adjustment gives each model a shift, a small rotation and a small scale.

- **Scale matters more than shift.** Models that share photos differ by up to 5 % in scale. A shift alone leaves
  0.26 m (median) between them, a shift with rotation and scale 0.05 m.
- **GPS offset.** GPS gives WGS 84 of today, the map is ETRS89; plate motion makes that (-0.72, -0.65) m in 2026. The
  anchored models show (-0.90, -1.06) m together. Models without an anchor get this offset; in `shifts.json` they stay
  at zero.
- **Models with a field** (`align_models.py --reference-field`) already sit on the reference and on the mosaic. They
  stay there (0.1 m, or 0.3 m when the field has evidence on less than half of the ground); GPS and links do not
  pull on them, the other models come to them.
- **Sections without a field** get the GPS offset too, about 1.4 m away from the mosaic made with their present
  `shifts.json`. By default their signs are written on that mosaic and the shift that was not applied is part of
  `sigma_m` and the covariance. A sign seen in both kinds of section is written on the field.

`tie_points.json` holds the tie points (`a` and `b` before any shift, `weight`, `residual_m`) and the shift, rotation and
scale of each model. `align_models.py --method similarity --tie-points` can read it; the section chain does not use it.

## Output

`signs.geojson` (EPSG:4326). Names of the present layer keep their meaning. New or changed:

| Property | Meaning |
|---|---|
| `sigma_m` | horizontal standard deviation per axis, with the uncertainty of the place: 0.2 m where the field of the model has evidence of its own, 0.5 m where it has none (held-out markings, R-280), 0.35 to 0.65 m for models without a field |
| `placement` | `field`, `present` or `adjusted`, see `--placement` |
| `sigma_rel_m` | the same without the model's own uncertainty |
| `cov_xx`, `cov_xy`, `cov_yy` | covariance (m²) in the map CRS |
| `facing_deg`, `facing_sigma_deg` | compass direction the face looks to |
| `pole_id` | signs on one pole share it |
| `class_share`, `class_alternatives` | share of the votes for the code, and the runners-up |
| `n_photos`, `n_expected_not_seen`, `seen_share` | photos with a box, without one, and the share |
| `doubtful` | few photos show it and most that should do not, or it is far too small for its class |
| `models`, `sections` | where it was seen |

`sign_photos.csv`: `sign_id, section, model, frame, status, det_index, view_yaw, box_x1y1x2y2, erp_u, erp_v, distance_m,
viewing_angle_deg, det_conf, loose`. `status` is `seen`, `weak` or `expected_not_seen`. For the last one `erp_u` and
`erp_v` are the predicted place as a share of the image size, otherwise pixels. `loose` = 1: the box lies near the sign
but was not used for its position.

**`expected_not_seen` is an estimate, not ground truth.** Nothing here knows about cars, trees or walls in between.

`report.json`: counts, sigma, shifts, held-out check, repeat test, run time.

## Limits

- The held-out check compares models that share photos. It shows that the models fit together, not how close they are
  to the truth. No outside reference was used.
- Most of `sigma_m` is the place, not the rays. Repeats of one sign from different photos differ by 0.05 m (median).
  Well seen signs solved again from one, two or three of their boxes (S021, S035) lie inside 2 sigma in 96 to 99 % of
  the cases (86 % expected), so the part of the rays is on the safe side. A wrong match of rays is not in it.
- Logos and private signs that look like traffic signs stay in the layer, with a wrong code.
- Some chance crossings remain, mostly where no photo passes close by. In turn the ghost test loses real
  signs that near photos show but the detector missed: on nine sections 79 dropped signs of 1135 were looked at: 56 rightly
  dropped, 16 real signs, 7 unclear. The size rule was set after a look at these sections, so its share of this (11 of the
  79) is not an independent test.
- A sign seen only in a misplaced photo is lost.
- Wide plates (220) can be 0.2 m off when few photos show them.
