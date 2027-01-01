# Which models and libraries stand in the way of commercial use?

Date: 2027-01-01. Reading only: nothing was run. Not legal advice. "Read" means that the licence text or model card
was opened for this note; everything else is marked.

## Answer

- **One hard blocker in the core chain:** the Mask2Former weights trained on Mapillary Vistas. They label every photo, and
  Meta licenses them CC BY-NC 4.0 (read: [model zoo](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)).
- **`ultralytics` (AGPL-3.0 or a paid licence)** is used for the signs step and for blurring persons in photos. The ground
  image does not need it: `SKIP_STEPS="signs"` leaves it out.
- **The number plate weights (`PLATES=1`) have no clear licence.**
- COLMAP with SIFT, max2sphere and RF-DETR-Seg (parked cars, optional) are fine.
- No ready model with a permissive licence was found that has all Vistas classes. The chain does not need all of them.

The images themselves are less affected than the use of the weights: a mosaic holds pixels of our photos, not content of a
model. That is an interpretation, not a statement of the licences.

## What the chain needs from the labels

| Needed | Used for | Without it |
|---|---|---|
| vehicle, person | left out of the render (`scene_ground.sh`) | cars and people smear into the image |
| ground or not (road, sidewalk, kerb, marking, terrain together) | `--wall-range`, `coregister_verified.py`, `rig_zone_mask.py` | holes far from the camera, fewer cells for the alignment |
| lane marking as a class of its own | anchor patches in `align_models.py` | models hang on photo links and GPS only; the loss is not measured |
| rider, ego vehicle | `rig_zone_mask.py` | bags and passengers may stay visible; the static helmet mask still works |
| kerb as a class of its own | evaluation only | no kerb comparison |
| sky | only with `SKY_FROM_LABELS=1` | – |

The signs step does not read these labels.

## Licences

| Part | Code | Weights | Remark |
|---|---|---|---|
| Mask2Former Vistas | MIT | **CC BY-NC 4.0** (read) | same statement for Meta's other Mask2Former weights |
| ultralytics, `yolo11n.pt` | **AGPL-3.0** or Enterprise | the vendor claims AGPL for trained models too ([read](https://www.ultralytics.com/license)) | open: whether an unmodified batch job in a hosted service triggers section 13 |
| Panoramax sign detector and classifier | run with ultralytics | tagged etalab-2.0 (read), fine-tuned from YOLO | ask Panoramax how the two fit together; ONNX removes the library, not this question |
| `yolo11m_panoramax.pt` | – | unpublished, no licence to point to | use the published `yolo11l_panoramax.pt` |
| GTSIGN ViT | – | CC BY-SA 4.0 (read) | name the source |
| Number plates, `open-image-models` | MIT | **unclear** ([read](https://github.com/ankandrew/open-image-models/issues/22)) | trained with a fork of a GPL-3.0 project |
| CenterFace (`deface`) | MIT | MIT (read) | training data probably WIDER FACE, which is non-commercial; not confirmed |
| COLMAP, max2sphere | BSD; Apache-2.0 | – | check the libraries linked into COLMAP before shipping a binary |
| RF-DETR-Seg, all sizes | Apache-2.0 | Apache-2.0 ([read](https://github.com/roboflow/rf-detr#license)) | some sizes of the plain detector have another licence |
| Icons of `osm-traffic-sign-tool` | AGPL-3.0 | – | drawn into the overview map; the strassenraumkarte set is Apache-2.0 |

An MIT or Apache tag on a checkpoint trained on Cityscapes or ADE20K does not remove the terms of that data. Cityscapes names
trained models as an example of a derivative ([read](https://www.cityscapes-dataset.com/license/)).

## Candidates for the labels

| Candidate | Licence | Gives | Gap |
|---|---|---|---|
| [EoMT-L, COCO panoptic](https://huggingface.co/tue-mps/coco_panoptic_eomt_large_640) | MIT tag (read) | road, pavement, gravel, dirt, grass, sky, person, vehicles | no marking, kerb or rider |
| RF-DETR-Seg Large | Apache-2.0 | vehicles, persons; 0.26 s per photo here (R-313) | no ground |
| [SAM 3](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | own licence, commercial use not excluded (read) | any class by text | access on request, 3.4 GB, no proven path on a Mac |
| own model on a permissive backbone | ours | what we label | labels by hand; labels made by the Vistas model may carry its terms along |

Lane markings could come from the finished mosaic instead: bright, thin shapes inside the road. Not tried.

## Proposal

1. Before commercial use: EoMT for the ground, RF-DETR-Seg for vehicles and persons, markings from the mosaic. SAM 3 is plan B.
2. Until that is validated, the Vistas model stays the default for our own non-commercial images.
3. Persons in photos: RF-DETR instead of `yolo11n.pt`.
4. Plates: a written answer from the author, or an own detector. Signs: off for paid work until the question to Panoramax is answered.

## First test

40 photos of Lörrach that have Vistas labels, the five views of the `fast` preset, EoMT-L. Vistas is the comparison, not the
truth, so the ten largest disagreements are looked at. Thresholds, set before the run:

- at least 95 % of the Vistas ground is ground,
- at least 90 % of the Vistas vehicle and person pixels are vehicle or person,
- at most 2 % of the Vistas ground is called vehicle or person,
- at most 5 s per photo and 4 GB.

If only the second fails, RF-DETR-Seg supplies these classes. If the first fails: SAM 3 or an own model.
