# Traffic signs

ERP frames + COLMAP poses → a GeoJSON point layer of German traffic signs (EPSG:4326), one point per sign
with its `DE:` code. The layer stays separate from the ground image (D-135). The first run, on the
Lörrach pilot Brombach, is R-251; the class rule is D-136, merging and groups D-137.

| Script | In → out |
|---|---|
| [`run_section.sh`](run_section.sh) | one scene or section → `<section>/signs/` (the three steps below, resumable, detection under the watchdog); used as step `signs` of the Lörrach chain |
| [`detect_classify.py`](detect_classify.py) | frames → `RUN/det/<frame>.json` (one per frame, resumable) and `RUN/crops/<frame>/<i>.jpg` |
| [`locate_signs.py`](locate_signs.py) | detections + COLMAP models + GPS (+ per-model shifts) → `signs.geojson` |
| [`locate_v2.py`](locate_v2.py) | detections of many sections → one layer for the whole survey with an uncertainty per sign, and a table of the photos that show it; see [README-v2.md](README-v2.md) |
| [`overview_map.py`](overview_map.py) | layer + mosaic → `overview.svg`: each sign as its pictogram next to the street, code and id below, line to the point, a hull around each group |
| [`contact_sheet.py`](contact_sheet.py) | layer → random sample of crops as one image + CSV for a hand check; agreement of the two classifiers |
| [`merge_sections.py`](merge_sections.py) | the layers of several sections → one GeoJSON; the same sign in two overlapping sections (same code, < 3 m) becomes one point |
| [`disagree_sheet.py`](disagree_sheet.py) | detections → every crop where the two classifiers name different signs, for a hand check |

## How it works

1. **Views.** Each ERP frame is cut into 8 pinhole views (yaw every 45°, pitch 0, 72° field of view,
   1280 px). The detector runs on each view; boxes of class `sign` with confidence ≥ 0.30 are kept and
   cropped with a 10 % margin. Box centre, top and bottom are stored in ERP pixels. Boxes from 0.10 to 0.30
   are stored apart (`det_low`) and not used for the layer.
2. **Two classifiers on every crop.** The Panoramax DE classifier (`classify_de_road_signs`, 134 classes,
   mapped to `DE:` codes by a table) and the GTSIGN-220 ViT (220 classes aligned with the StVO numbers).
   **Class rule (D-136):** the Panoramax class wins when it names a code with confidence ≥ 0.5 and is not
   one of its `bad` classes. GTSIGN (≥ 0.5) is used only for classes the Panoramax model does not have
   (one-way plates 220, 626, 1000-33 and other supplementary signs) or when Panoramax names no code. A
   crop Panoramax calls `bad` is dropped unless GTSIGN is ≥ 0.8 sure of a class Panoramax lacks. In R-251
   the Panoramax classifier was right in 56 of 97 hand-checked disagreements, GTSIGN in 22.
3. **Poses.** Every COLMAP model with at least 20 frames is georeferenced the way
   [`render_ground_ortho.py`](../4-ground/render_ground_ortho.py) does it (levelled from the cameras, 2D
   similarity of the camera centres to GPS), then moved by its placement from
   [`align_models.py`](../5-export/align_models.py) (shift, rotation, scale and field, as far as present), so the points sit on the aligned mosaic.
4. **Positions.** Rays of the same class in the same model are intersected pairwise: closest approach
   ≤ 0.6 m, 1.5 to 30 m from both cameras, at least 4° apart, −1.5 to +3.5 m relative to the camera.
   Intersections within 1 m form one sign; a lone ray that passes within 2.5 m of a sign of its class joins
   it. What is left is placed by its apparent size (0.6 m sign) and kept only with a box of at least 35 px
   and a sure class.
5. **One sign, one point (D-137).** Candidates of the same code closer than 3 m are merged. Within 20 m
   they are merged when one point lies within 0.8 m (median) of all their rays and no frame shows both in
   directions more than 5° apart (then they are two signs, e.g. on both sides of a crossing). Single rays
   of weakly triangulated candidates (ray spread over 0.3 m) that pass within 1.5 m of a well triangulated
   sign of the same code move to that sign; a candidate left with rays from fewer than 2 frames is dropped.
6. **Groups.** Signs of the same code within 30 m that appear in common frames get one `group` id (the
   signs of one crossing, one parking zone entry). The overview draws a hull around each group.

Each point carries `traffic_sign`, the classifier used, both confidences, `parking_relevant`, `position`
(`triangulated` or `single-view (size)`), `intersections`, `spread_m`, `height_m` (above ground, assuming a
1.95 m camera), `group`, `group_size`, `n_frames`, `colmap_model`,
`best_crop` and the frame names.

## Detection files

`RUN/det/<frame>.json`, one per frame. Files without a `schema` field are from before schema 2 and have no `det_low`
and no `*_top5`.

| Field | Meaning |
|---|---|
| `schema` | 2 |
| `frame`, `w`, `h`, `view`, `hfov`, `s` | frame name, its size, view size (px) and field of view, seconds spent |
| `det` | boxes with confidence ≥ 0.30, each with a crop `RUN/crops/<frame>/<i>.jpg` |
| `det_low` | boxes from 0.10 to 0.30, same fields, `i` counts on; no crop file |

Per box: `i`, `yaw` (view), `box` (view px), `det_conf`, `box_h_px`, `box_w_px`, `erp_uv` (centre), `erp_v_top_bottom`,
`pnx`, `pnx_code`, `pnx_conf` (Panoramax top 1), `gtsign` (GTSIGN top 3: id, StVO numbers, probability), and
`pnx_top5`, `gtsign_top5` (`[class, code, probability]`, 4 decimals).

## Known limits (R-251)

- About 80 % of the signs are right in a hand check. Missing signs were counted only for the layer of `locate_v2.py`
  (R-284).
- Signs hung over the road on mast arms (350 at crossings, 3.8 to 5.1 m high) are placed less precisely
  (ray spread 0.7 to 1.6 m): they are seen mostly from ahead, so the rays are nearly parallel. A crossing on
  the main road in Brombach has at least 4 signs 350 (2 overhead, 2 on posts, checked in one frame); the
  layer has 6 points there, one group.
- Single-view positions come from an assumed sign size and can be 5 to 10 m off.
- No arrow variants of 283/286 (start, middle, end), 278 without the speed, and the supplementary signs
  under parking signs are rarely detected as signs of their own.

## Setup

Detection runs in its own environment (PyTorch, Ultralytics, Transformers; about 1.5 GB), the other
scripts in `pipelines/.venv`.

```bash
uv venv --python 3.12 pipelines/signs/.venv
uv pip install --python pipelines/signs/.venv/bin/python ultralytics transformers
```

Weights go into `third-party/panoramax-signs/` (never into git):

| File | Source | Licence |
|---|---|---|
| detector | `yolo11l_panoramax.pt` from Hugging Face [`Panoramax/detect_face_plate_sign`](https://huggingface.co/Panoramax/detect_face_plate_sign), set `SIGN_DETECTOR=yolo11l_panoramax.pt`. R-251 used `yolo11m_panoramax.pt` of the SGBlur blurring service, which is not published | etalab-2.0 |
| `classify_de_road_signs.pt` | Hugging Face [`Panoramax/classify_de_road_signs`](https://huggingface.co/Panoramax/classify_de_road_signs) | etalab-2.0 |
| `de_road_signs_mapping.csv` | class name → `DE:` code (columns `YOLO,traffic_sign`); the table used in R-251 is not published yet | – |
| `gtsign_vit/` (`config.json`, `model.safetensors`) | `trained_models/vit_gtsign_all_classes` of the Hugging Face dataset [`miriamcarnot/GTSIGN-220`](https://huggingface.co/datasets/miriamcarnot/GTSIGN-220) | CC BY-SA 4.0 |
| `gtsign_classes.csv` | `class_descriptions_and_stvo.csv` of the same dataset | CC BY-SA 4.0 |

Pictograms for the overview come from two other osmberlin repositories:
[strassenraumkarte](https://github.com/osmberlin/strassenraumkarte) (`style/symbols/traffic_signs/DE`) and
[osm-traffic-sign-tool](https://github.com/osmberlin/osm-traffic-sign-tool)
(`packages/internal_svgs/src/data-svgs/DE/svgs`). A sign without a pictogram is shown as its crop.

## Run

```bash
pipelines/signs/run_section.sh data/<capture>/sections/S031
pipelines/.venv/bin/python -I pipelines/signs/merge_sections.py --out data/<capture>/signs_all.geojson \
  data/<capture>/sections/S*
```

`run_section.sh --help` lists the settings. Detection stopped by the watchdog (rc 99) is retried up to 4 times, 60 s apart, and resumes where it stopped (D-139). It expects the weights in `third-party/panoramax-signs/`
and the pictograms in `third-party/sign-icons/<name>/` (copies of the two folders above).

Detection takes about 2 s per 5376 px frame with both classifiers on a busy M4 (MPS), about 3 s with the version
before schema 2 under similar load. It runs in fp16 with 4 views per call; the box coordinates are computed in fp32,
because fp16 steps of up to 1 px moved the boxes of small signs. Peak: 1.8 GB RSS, 2.5 GB Metal memory.
`SIGN_BAND=256,960` (only these rows of each view) is faster still but lost 19 of 140 boxes on 20 frames, and
`128,1024` lost 10, so the full view is the default. Crops and the frame names in the layer come from the private
frames: check a crop before you publish it.
