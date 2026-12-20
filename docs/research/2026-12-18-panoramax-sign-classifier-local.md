# Panoramax sign detector + DE classifier, run locally on our ERP frames

Date: 2026-12-18. Context: the internal Lörrach parking-survey plan, section 9 (traffic signs).
Question: can we reuse what FixMyCity built for its Panoramax instance to detect and classify German
traffic signs in the Lörrach GoPro MAX 2 frames, on the Mac, with no upload anywhere?

**Answer: yes.** The two models FixMyCity uses are small, open (etalab-2.0, Licence Ouverte 2.0),
download without login and run on Apple Silicon with PyTorch MPS through `ultralytics`. A smoke test
on 6 frames found and correctly named Haltverbot (283), eingeschränktes Haltverbot (286), Parken
(314), Wandererparkplatz (317), Einfahrt verboten (267) and Fußgängerüberweg (350). What is missing for
parking work: the arrows inside 283/286 (Anfang/Mitte/Ende), all Zusatzzeichen, 290.2 and 315 variants,
deduplication across views and frames, and triangulation. Effort estimate: 4 to 6 days (below).

**Update (same day): Panoramax's own tool Prolix already does detection, DE classification,
deduplication and positioning** (section "Prolix" below). Using it, or its `locateobject` library,
could save about 1 to 1.5 days of the estimate. That is an estimate; Prolix has not been run here.

**Update (2026-12-19): Brombach pilot.** Our own detection + triangulation on 1,105 posed pilot frames gives
131 positioned signs (103 triangulated, median spread 0.06 m), 28 of them parking-relevant, about 80 %
right in a hand check. On the same crops the Panoramax classifier beat GTSIGN-220 in hand-checked
disagreements 56 to 22; GTSIGN is kept only for classes Panoramax lacks (section "Brombach pilot").

## Sources read

| Source | What it holds |
| --- | --- |
| [FixMyBerlin/panoramax `blur-proxy/de-road-signs-mapping-notes.md`](https://github.com/FixMyBerlin/panoramax/blob/cursor/switch-de-road-signs-classifier/blur-proxy/de-road-signs-mapping-notes.md) (branch `cursor/switch-de-road-signs-classifier`) | Training-data and mapping defects of `classify_de_road_signs` |
| Same branch: `blur-proxy/classify.py`, `readme.md`, `Dockerfile`, `de_road_signs_mapping.csv`, `classifier-tests/` (README, `background.md`, `gtsrb/`, `dataset-review/results/bucket-review/findings.md`, `unmapped-analysis/analysis.md`) | Production classifier code, class → `DE:` mapping (134 rows), benchmarks |
| [FixMyBerlin/panoramax-blur](https://github.com/FixMyBerlin/panoramax-blur) (private fork of [SGBlur](https://gitlab.com/panoramax/server/sgblur)): `README.md`, `src/detect/detect.py`, `models/` | The detector (YOLO11 face/plate/sign) and how it handles 360° frames |
| [FixMyBerlin/private-issues#3405](https://github.com/FixMyBerlin/private-issues/issues/3405) with 4 comments | Same findings as the notes; model was trained on `Panoramax/classified_de_road_signs`, not GTSRB; sprite work moved to #3595 |
| Claude Docs: "Panoramax bei FixMyCity – Stand, Audit, nächste Schritte" ([link](https://claude.ai/artifact/MJEwMCP1pZ8tRtcHZ6CWwX), rev 3) | Audit; I read the summary and the sections on AI, classifier, privacy, open questions (searched the rest by keyword) |
| Hugging Face model cards and file lists: [classify_de_road_signs](https://huggingface.co/Panoramax/classify_de_road_signs), [detect_face_plate_sign](https://huggingface.co/Panoramax/detect_face_plate_sign), [detect_fr_road_signs_subsigns](https://huggingface.co/Panoramax/detect_fr_road_signs_subsigns), [detect_nl_subsigns](https://huggingface.co/Panoramax/detect_nl_subsigns), [classify_nl_subsigns](https://huggingface.co/Panoramax/classify_nl_subsigns) | Sizes, licences, gating, reported accuracy |
| [panoramax/clients/prolix](https://gitlab.com/panoramax/clients/prolix) at commit `606dbc2` (2026-12-02): `README.md`, `docs/analyzers/traffic_sign.md`, `docs/deduplication.md`, `prolix/runners/traffic_sign.py`, `pyproject.toml`, 2026 commit log | Panoramax's detection CLI: sign pipeline, models per country, triangulation |
| 2026 changelogs and commit logs of the [Panoramax GitLab group](https://gitlab.com/panoramax) (24 active repos) | Context: no 3D, point cloud or mesh work in 2026; detection work is concentrated in Prolix |
| Earlier research "Verkehrszeichen per KI aus Straßenfotos: Mapillary, infra3D und die Panoramax-Modelle" (2026-10-01, an earlier private note) | Same models, judged for Mapillary/infra3D photos in Berlin; damage-sign plates (1007-34, "Gehwegschäden"), reading text plates with OCR or a vision-language model, the CSV bug above. No model was run there |

## How FixMyCity's pipeline works

Two stages, both Ultralytics YOLO:

1. **Detector** (SGBlur `detect` service, GPU on Scaleway): one YOLO11 model with three classes
   `sign`, `plate`, `face`. Production uses `yolo11m_panoramax.pt`. A `sign` box says only "a sign is
   here". For 360° frames (width ≥ 5760) SGBlur runs three passes on the raw ERP: imgsz 1024, imgsz
   2048, then the middle half of the height split into left/right halves at imgsz 4096. Detections
   below 0.30 are dropped; signs are kept only at ≥ 0.6, box height extended by 25 %.
2. **Classifier** (`blur-proxy/classify.py`, CPU on the VPS): crops each sign box from the blurred
   image, runs `Panoramax/classify_de_road_signs` (YOLO classification, 134 classes), takes top-1 and
   maps the class name to `DE:<Zeichennummer>` through the local `de_road_signs_mapping.csv`. Writes
   `osm|traffic_sign=DE:…` plus `classification_model` / `classification_confidence` as Panoramax
   annotation qualifiers.

Known quality (from FixMyCity's own checks): classifier model card reports 0.986 top-1 accuracy on its
validation split; 12/12 on a GTSRB subset; detector sign precision 91 % in a 100-image manual review on
their instance (recall not measured reliably). The audit doc notes that a reclassify run on 2026-09-08
wrote production annotations with the earlier NL proof-of-concept model (#3610).

Known defects (from the mapping notes and #3405), relevant ones for us:

- No Zusatzzeichen classes at all (only `parking:disabled` → `DE:314,1044-10` as a combined class).
  That row is unquoted in the CSV, so `csv.DictReader` in `classify.py` reads it as `DE:314` and drops
  `1044-10` (checked with Python's `csv` module; found first in the 2026-10-01 research below). Quote
  the value when we reuse the CSV.
- `oneway` mixes 353 and mislabelled 209-30; 220 (Einbahnstraße) is not a class.
- Left/right swap of 209/209-10 in the upstream NL CSV (fixed in FixMyCity's CSV, use theirs).
- `bad*` classes (~2k training crops) absorb detector false positives: useful as a reject class.
- `hazard:other`, `no_car_bicycle`, `bicycle:priority` are mixed buckets with no single DE code.

## Prolix: Panoramax's detection and positioning tool

[Prolix](https://gitlab.com/panoramax/clients/prolix) (MIT, Python, `ultralytics`) is the Panoramax
team's CLI for object detection on Panoramax pictures. In 2026 it gained most of what we planned to
build (from its commit log):

| Date | Change |
| --- | --- |
| 2026-12-01 | Reads sign numbers on French signs |
| 2026-11-27 | Debug-pictures mode for re-annotation |
| 2026-11-24 | Generic runner for any YOLO model from Hugging Face or a local file |
| 2026-11-19 | Zone detection (e.g. zone signs) and text on signs (BLIP model `akniele/blip_read_sign_codes`) |
| 2026-11-14 | Road damage analyzer (potholes, cracks) |
| 2026-11-12 | Positioning moved from Amsterdam's `tisgrade` to the [`locateobject`](https://pypi.org/project/locateobject/) library (0.2.1 on PyPI, no licence field) |
| 2026-10-09 | Annotation boxes scaled to the original picture size |
| 2026-09-22 | Support for NL, DE and BE signs, update to YOLO26 |
| 2026-05-13 | Documentation of the traffic sign analyzer |

Pipeline, as documented and in `prolix/runners/traffic_sign.py`:

1. `run-model-traffic-signs --country DE`: detector `yolo11l_panoramax.pt` from
   `Panoramax/detect_face_plate_sign`, then classifier `Panoramax/classify_de_road_signs` (the same
   one tested here). Optional: numbers on signs (BLIP), zone classification
   (`akniele/classify_sign_zones`). Output: `annotations_traffic_signs.geojson`, one feature per sign
   per picture.
2. `analyze-traffic-signs`: one bearing line per detection, its length from the plausible distance range
   given the box size; intersections between lines of the same sign class, filtered by angle and size;
   DBSCAN clusters; leftover single lines kept if confidence ≥ 0.7. Output: `tfsigns.geojson`, one point
   per sign with `traffic_sign_code`, confidence, estimated size, azimuth, `nb_pictures_visible`,
   `position_accuracy` (high/average/low) and the best picture.
3. Stated accuracy: about 1 m with RTK-positioned pictures, 5–10 m with 5 m GPS error.

Limits for our use:

- Sub-sign (Zusatzzeichen) detection runs only for `FR`; for DE the runner prints that sub-signs are not
  supported. The zone and number readers are shared across countries and untested on German signs.
- Input must look like a `panoramax_cli download` folder: JPEGs named by picture ID plus a `meta/`
  folder with one STAC item JSON per picture (read with `pystac`). For our frames we would write these
  items ourselves from EXIF or, better, from COLMAP poses (position, azimuth, image size). Not tried.
- It runs the detector on the whole picture, not on pinhole views; whether that finds the small signs
  in our 7680×3840 ERPs as well as the 8-view cut is not measured.
- Positioning uses GPS positions and headings; with our COLMAP poses (centimetre-level relative
  accuracy) the rays should intersect more tightly, but that is an assumption.

Two ways to use it: run Prolix as is on synthetic STAC items (least code, ERP detection as Prolix does
it), or keep our pinhole-view detection and call only `locateobject` for the triangulation step.

## GTSIGN-220: a second, StVO-aligned classifier (added 2026-12-19)

[GTSIGN-220](https://huggingface.co/datasets/miriamcarnot/GTSIGN-220) (ScaDS.AI, Universität Leipzig;
paper at IEEE IV 2026) is a classification dataset of 75,541 German sign crops from Mapillary, 220
classes named by StVO number, CC BY-SA 4.0. It ships trained models, among them
`trained_models/vit_gtsign_all_classes` (ViT-base 224 px, 344 MB, no login; reported eval accuracy
0.973, macro precision 0.911, recall 0.930 on its own test split).

It covers most gaps of `classify_de_road_signs` for parking: 290.2, 310/311, 314.1/314.2, 315 variants
(one class), 325.1/325.2, and Zusatzzeichen 1020-30, 1022-10, 1040-32/33, 1042-3x, 1044-10/11/12,
1044-30 (Bewohner), 1053-31 (Parkschein), 1053-34, 1053-38/39, 1060-31. Arrow variants of 283/286/314
are merged into one class each, as in the Panoramax model; 317 has no class.

Test on the same 20 crops (`imagery/2026-09-loerrach-max2/signs-test/gtsign_vit_results.csv`, script
`signs-test/scripts/gtsign_vit.py`, MPS, 0.09 s per crop; class IDs from `class_descriptions_and_stvo.csv`,
`LABEL_n` = `Class_ID` n, consistent on all clear signs): 283 ×3, 286, 314, 267 ×3, 209 ×2 and 350 correct
at 0.80–0.999; the "Radfahrer frei" plate correct as 1022-10 at 0.996 (Panoramax model: `bad`); the white
direction plate as 458 Planskizze (plausible). The 317 Wandererparkplatz became 315 at 0.41/0.51 (no 317
class). There is no reject class: non-signs and tiny blurred discs got 0.08–0.31, so a threshold near
0.6 separates them in this sample. One reviewer, 20 crops; not a measurement of accuracy.

Use: run both classifiers on each crop; GTSIGN for parking classes and Zusatzzeichen, Panoramax
`bad*` as a reject signal. Licence: dataset CC BY-SA 4.0 with Mapillary attribution; the weights are
a derivative, so ShareAlike should be assumed for anything trained on it.

## Models for local use

| Role | Model | Where | Size | Licence | Login |
| --- | --- | --- | --- | --- | --- |
| Detector (used) | `yolo11m_panoramax.pt` (YOLO11m, sign/plate/face) | `models/` in private repo FixMyBerlin/panoramax-blur (`gh api …/contents/models/yolo11m_panoramax.pt -H "Accept: application/vnd.github.raw"`) | 41 MB | repo MIT; weights from SGBlur upstream, provenance unclear (audit doc) | GitHub org access |
| Detector (public alternative) | `yolo11l_panoramax.pt` (imgsz 2048 training, sign mAP50 0.898) | HF `Panoramax/detect_face_plate_sign` | 52 MB | etalab-2.0 | no |
| Classifier | `classify_de_road_signs.pt` (YOLO classification, 134 classes) | HF `Panoramax/classify_de_road_signs` | 26 MB | etalab-2.0 | no |
| Mapping | `de_road_signs_mapping.csv` | FixMyBerlin/panoramax, branch above, `blur-proxy/` | 3 KB | – | GitHub org access |
| Sign + sub-sign detector (option) | `best.pt`, classes `panneau` / `panonceau` (French) | HF `Panoramax/detect_fr_road_signs_subsigns` | 117 MB | etalab-2.0 | no |
| NL sub-sign detector / classifier | `best.pt` | HF `Panoramax/detect_nl_subsigns`, `classify_nl_subsigns` | 117 / 32 MB | CC BY-SA 4.0 | gated (HF login + accept) |

SHA-256 of the files tested: `yolo11m_panoramax.pt` ae318d73…b22dde9, `classify_de_road_signs.pt`
f8277a37…699c7.

Runtime: Python 3.12, `ultralytics` 8.4.247, `torch` 2.16.0 with MPS (`uv pip install ultralytics
huggingface_hub`, 708 MB venv). No CUDA, ONNX or CoreML needed for a first version; `yolo export
format=coreml` is the speed option if MPS is too slow (not tested).

## How the ERP frames are cut

SGBlur's way (raw ERP, three passes) works but sees signs distorted near the edges and at 1024/2048 px
small signs vanish. For triangulation we need a bearing per detection anyway, so the test cuts each
7680×3840 ERP into **8 pinhole views**: yaw 0, 45, …, 315°, pitch 0, horizontal FOV 72°, 1536×1536 px
(about 21 px per degree, the same as the ERP; views overlap by 27°). Pitch 0 keeps signs at 2–3 m
height in view (vertical FOV ±36°); the helmet stays below. Bearing of a detection = view yaw +
atan(x offset / focal length), relative to the ERP centre column; with the COLMAP pose that gives a ray
in the world frame.

## Smoke test (2026-12-18)

Script: `imagery/2026-09-loerrach-max2/signs-test/scripts/signs_smoke.py` (outside git;
copy into `pipelines/` when this is built). Frames: 6 copies from SONNE (`2026-09-27_Lörrach_01`:
GSAC7719, GSAC7799, GSAD7879, rural; `…_02`: GSAG8313, GSAH8353, GSAH8393, town). Output:
`imagery/2026-09-loerrach-max2/signs-test/out*/<frame>/{result.json,crops/}`, contact sheets
`crops_sheet.jpg`, `crops_sheet2.jpg`, sub-sign test `subsigns/`. Device MPS, detector conf ≥ 0.30.

| Frame | Sign boxes (8 views) | of these ≥ 0.6 | SGBlur raw passes, boxes | Classes (my visual check) |
| --- | --- | --- | --- | --- |
| GSAC7719 | 0 | 0 | 0 | rural, no sign visible at small size |
| GSAC7799 | 2 | 1 | 1 | same 317 Wandererparkplatz in 2 views, correct |
| GSAD7879 | 3 | 1 | 2 | window → `bad` (correct reject); 2 tiny red discs (21–22 px) → `bad:round`, `no:other` |
| GSAG8313 | 2 | 1 | 4 | 283 with arrow → `no_stop` correct; white direction plate → `bad` |
| GSAH8353 | 10 | 7 | 16 | 350, 283 (twice, same sign in 2 views), 267 ×3 (duplicates), 209-10 ×2 (same sign), `Radfahrer frei` Zusatzzeichen → `bad`, 205 cut by crop → `bad` |
| GSAH8393 | 3 | 2 | 5 | 286 correct, 314 correct (22 px high), one blurred disc → `no:other` |

Every sign I could identify by eye got the right main class (11 of 11 distinct crops, small sample, one
reviewer, no ground truth list of missed signs). Timing per frame on MPS (after warm-up): projection
0.4–1.2 s (uncached numpy remap), detection of 8 views 2.1–3.6 s, classification about 0.03 s per crop;
SGBlur-style passes on the raw ERP 3.0–4.1 s. Peak RSS 1.17 GB for the whole run.

Sub-sign test: the FR `panneau/panonceau` detector found the "Radfahrer frei" plate under 209-10 as
`panonceau` (0.93) in one view and only weakly (0.59, overlapping a `panneau` box) in the other, plus
false `panneau` boxes. It can locate Zusatzzeichen; it cannot read them.

## Parking-relevant classes

| StVO | Meaning | Classifier class | Status |
| --- | --- | --- | --- |
| 283 (-10/-20/-30) | Absolutes Haltverbot (Anfang/Ende/Mitte) | `no_stop` | class works; arrow variant not distinguished |
| 286 (-10/-20/-30) | Eingeschränktes Haltverbot | `no_parking` | same |
| 290.1 / 290.2 | Eingeschränktes Haltverbotszone Beginn / Ende | `zone:no_parking` (290.1 only) | 290.2 has no class |
| 314 (-10/-20/-30) | Parken | `parking` | works; arrows not distinguished |
| 314 + 1044-10 | Parken Schwerbehinderte | `parking:disabled` | combined class |
| 315 (variants by position) | Parken auf Gehwegen | `parking:sidewalk`, `parking:perpendicular` (both → `DE:315`) | variant (halb/ganz, längs/quer) lost |
| 314.1 / 314.2 | Parkraumbewirtschaftungszone | – | no class |
| 325.1 / 325.2 | Verkehrsberuhigter Bereich | – | no class |
| 1040-30, 1042-33, 1044-x, 1020-x, 1053-x, 1052-x … | Zusatzzeichen: times, "mit Parkschein", Anwohner, vehicle types, Seitenstreifen | – | **no Zusatzzeichen classes at all** |

For a parking survey the Zusatzzeichen carry most of the meaning (times, Parkschein, Anwohner).

## Local setup steps

1. Venv outside git: `uv venv --python 3.12 && uv pip install ultralytics huggingface_hub` (~0.7 GB).
2. Weights into `<workspace>/third-party/panoramax-signs/`: `classify_de_road_signs.pt` (HF, no
   login), `yolo11m_panoramax.pt` (FixMyBerlin/panoramax-blur, or public `yolo11l` from HF), FixMyCity's
   `de_road_signs_mapping.csv`; record SHA-256.
3. Frames → 8 pinhole views at pitch 0 (precompute the remap grids once per resolution).
4. Detector on each view, keep `sign` boxes ≥ 0.30 for recall, mark ≥ 0.6.
5. Crop with 10 % margin; also a second crop extended 2–3 box heights downward for Zusatzzeichen.
6. Classifier top-1 + top-5; drop `bad*`, map through the CSV; keep the crop file for review.
7. Merge duplicates: same sign in overlapping views (bearing within ~2°) and in consecutive frames.
8. Triangulate per sign from ≥ 2 frames with COLMAP poses; output GeoJSON points (type, confidence,
   frame names, crop paths) under `imagery/2026-09-loerrach-max2/signs/`.
9. Review page: crops per sign on a map, for manual correction of type and Zusatzzeichen.

## Speed for all frames

Measured about 3–4 s per frame unoptimised (≈ 40–50 h for 47,000 frames). Caching remap grids, batching
the 8 views and FP16 should bring this to about 1–1.5 s (≈ 13–20 h, two night runs); CoreML export may
halve it again. These are estimates, not measured. RAM ≈ 1.2 GB, so it can run beside other jobs.

## Effort estimate

| Step | Days |
| --- | --- |
| Pipeline script (views, detect, classify, crops, JSON), cached remap, batch | 1 |
| Dedup across views and frames, triangulation with COLMAP poses, GeoJSON | 1.5–2 |
| Arrow variants for 283/286/314 (small extra classifier or left/right/both rule on the crop) | 0.5–1 |
| Zusatzzeichen: locate (FR sub-sign detector or crop below) + read (OCR or manual review page) | 1–2 |
| Evaluation on the pilot (ground truth for 1–2 streets, precision/recall) + review page | 1 |
| **Total** | **4–6 days** (3 days without Zusatzzeichen and arrows) |

This matches plan section 9 (3–5 days) plus the Zusatzzeichen work the plan did not count.

With Prolix or `locateobject` the dedup and triangulation row shrinks to about 0.5–1 day (writing STAC
items from COLMAP poses, checking the output on the pilot). Total then about **3–5 days** (2 days
without Zusatzzeichen and arrows). Not yet verified by a run.

## Brombach pilot: a positioned sign layer (2026-12-19)

Run on the Lörrach pilot `imagery/2026-09-loerrach-max2/pilot-brombach/` (5376 px ERP frames). Outputs
are under `pilot-brombach/signs/` (outside git). The scripts are public in the quasi-aerial-imagery
repository, `pipelines/signs/` (commit `4711605`, D-136; the run is R-251 there). The weights were copied to
`third-party/panoramax-signs/` (with `SHA256SUMS`). The sign crops shown in the review sheets show no
people; the owner allows publishing them where useful.

**Pipeline** (`quasi-aerial-imagery/pipelines/signs/`):

1. `detect_classify.py`: 8 pinhole views per frame (yaw step 45°, pitch 0, hfov 72°, 1280 px), detector
   `yolo11m_panoramax` (class `sign`, conf ≥ 0.30), crop + 10 % margin, then **both** classifiers on every
   crop: Panoramax `classify_de_road_signs` (top-1, CSV read with `csv.reader`, so the unquoted
   `DE:314,1044-10` row is no longer cut) and GTSIGN-220 ViT (top-3). Box centre and top/bottom are
   stored in ERP pixels. One JSON per frame, resumable.
2. `locate_signs.py`: camera poses from the 8 relaxed COLMAP models with ≥ 20 frames
   (`scene/colmap/run/sparse-relax/<k>`, 1,105 frames), georeferenced exactly as
   `render_ground_ortho.py` does (levelling from the cameras, 2D similarity of camera centres to GPS in
   EPSG:25832; median GPS residual 0.3–2.4 m per model), plus the shift of model `m<k>` from
   `relax/aligned/shifts.json` (checked: aligned GeoTIFF origin = rendered origin + shift). Rays of the same
   class and model are intersected pairwise (closest approach ≤ 0.6 m, 1.5–30 m range, ≥ 4° apart,
   −1.5…+3.5 m height), intersections clustered (1 m), lone rays attached to a sign they pass within
   2.5 m of, the rest placed by apparent size (0.6 m sign) and kept only if the box is ≥ 35 px and the
   class is sure. Signs of the same code closer than 3 m are merged (overlapping models).
3. `contact_sheet.py`, `disagree_sheet.py`, `overview_map.py`: review material in `signs/review/`. The overview
   (`review/overview.svg`) shows each sign as its pictogram outside the street space, code and id below,
   and a line to the point; pictograms from osmberlin/strassenraumkarte and osm-traffic-sign-tool (87 of 130
   signs), the crop otherwise.

**Class rule** (chosen after the hand check below): the Panoramax class wins when it names a DE code
with confidence ≥ 0.5 and is not `bad`; GTSIGN (≥ 0.5) takes over only for classes the Panoramax model
does not have (220 one-way plates, 626, 1000-33 and other Zusatzzeichen) or when Panoramax has no code.
A `bad` crop is dropped unless GTSIGN is ≥ 0.8 sure of a class Panoramax lacks.

**Results** (`signs/signs_brombach.geojson`, EPSG:4326, properties: `traffic_sign`, classifier, confidences,
`position`, `n_frames`, `colmap_model`, `best_crop`, frames):

| Measure | Value | How |
| --- | --- | --- |
| Frames processed | 1,105 posed frames (of 1,246) | `run/det/*.json` |
| Time | 3,012 s for 1,105 frames = 2.7 s/frame incl. both classifiers | MPS, `nice -n 10`, frames read over USB 2 from SONNE for most of the run |
| Sign detections | 1,776 | all views, conf ≥ 0.30 |
| Signs in the layer | 131 (103 triangulated, 28 single-view) | `locate_signs.py` |
| Triangulation spread | median 0.06 m, p90 0.44 m | median distance of pair intersections to the sign position |
| Frames per sign | 1: 24, 2: 16, 3: 19, 4: 13, 5: 7, ≥ 6: 52 | |
| Parking-relevant | 28 of 131 (21 %): 286 ×15, 314 ×6 (one 314-50), 283 ×5, 290.1 ×1, 315 ×1 | codes 283/286/290/314/315/325 and parking Zusatzzeichen; no parking Zusatzzeichen was located |
| Most frequent | 350 ×19, 286 ×15, 267 ×10, 205 ×10, 250 ×7, 262 ×6, 274-30 ×6 | |
| Hand check, final rule | 38 of 48 right, 7 wrong, 3 unclear (79–85 %) | random sample `review/sheet_4.jpg`; samples 0–3 were used to tune the rules, so this is not a clean hold-out |
| Comparison with OSM | 2 `traffic_sign` nodes in the box: 274-30 found 6.4 m away, 278-30 found 4.6 m away (as `DE:278`, the Panoramax model has no speed on 278) | Overpass, `signs/osm_traffic_sign.json`; the box has no other sign nodes, so recall cannot be measured against OSM |

**GTSIGN vs Panoramax on the same crops** (1,776 detections; GTSIGN accepts at ≥ 0.5, Panoramax when it
names a code and is not `bad`): both agree 1,210, disagree 97, only Panoramax accepts 230, only GTSIGN
72, both reject 167. Hand check of all 97 disagreements (`review/disagree.jpg`): **Panoramax right 56,
GTSIGN right 22, unclear or both wrong 19.** GTSIGN errs systematically on 151 Bahnübergang → 145,
317 Wandererparkplatz → 356, 125 Gegenverkehr → 120/101-15, 123 Arbeitsstelle → 101-15, 136 Kinder →
301, 290.1 → 286, "30" → 262/274-60, and calls red warning lamps 267 with high confidence. Panoramax errs
on one-way plates (220 → 331.1), on 9 t ↔ 259, and has no class for Zusatzzeichen or 626.
So **GTSIGN is not the better classifier on its own; it is a useful second opinion and fills the
classes Panoramax lacks.**

**Update (same day, D-137): one point per sign, groups.** Same-code candidates are merged when one
point explains their rays and no frame sees both in different directions; weak rays move to well
triangulated signs; signs of one code seen in common frames form a `group` (hull in `review/overview.svg`);
each point has `height_m`. The layer now has 123 signs (99 triangulated), 26 parking-relevant; 350 stays at
18. One frame at the main-road crossing (`6340_GSAC5446`) shows at least 4 signs 350 there: 2 on mast arms
over the road, 2 on posts; the layer has 6 points in one group there. The weakly placed 350s are mostly the
overhead ones (3.8–5.1 m high, seen from ahead, ray spread 0.7–1.6 m). So the 350 over-count is smaller
than first thought; R-251's "over-counted (19 points)" needs a correction row.

**Known defects of the layer**

- 350 is still over-counted (19 points on a few crossings): signs hung across the road and seen from far
  off give rays that do not meet within 0.6 m.
- Single-view positions come from an assumed sign size and can be 5–10 m off; some points lie outside
  the mosaic (`review/overview.jpg`).
- Code variants are not resolved: 278 without speed, 286/283 without arrow (Anfang/Mitte/Ende),
  Zusatzzeichen under parking signs are mostly not detected as separate signs.
- Accuracy against surveyed positions is not measured; the two OSM nodes are the only outside check.

## Open questions

1. Zusatzzeichen: OCR (e.g. a local VLM on the crop) or manual review of crops? Training a DE
   Zusatzzeichen classifier needs labelled data FixMyCity does not have yet.
2. Use FixMyBerlin's `yolo11m` (private repo, provenance unclear) or the public `yolo11l` from HF?
   Not compared yet.
3. Contribute back: our crops could extend `classified_de_road_signs` (Zusatzzeichen, 290.2, arrows), but
   crops come from non-public photos; owner decision.
4. Is the 2026-09-08 reclassify with the PoC model (audit doc, #3610) relevant for us? No: we only reuse
   the models, not FixMyCity's annotations.
5. This test produced numbers but has no row in `docs/log/RESULTS.md` yet (this task allowed only this
   note); add one when the pipeline is built.
6. More than the asked 2–3 frames were copied (6), because the first 3 were rural with almost no signs.
7. Prolix as a whole, or only `locateobject`? First test: run `analyze-traffic-signs` on one pilot
   street with synthetic STAC items and compare the sign points with a manual check on the DOP20.
8. `locateobject` has no licence field on PyPI; check its source repository before building on it.
