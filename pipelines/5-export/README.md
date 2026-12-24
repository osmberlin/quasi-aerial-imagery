# 5. Export: OpenAerialMap, viewer

| Script | What |
|---|---|
| [`export_oam.sh`](export_oam.sh) | a ground image (e.g. `ground_twoband.tif` from `scene_ground.sh`) → `<out>.cog.tif` (Cloud Optimized GeoTIFF, EPSG:3857, JPEG 90 with a transparency mask) and `<out>.preview.jpg` |
| [`align_models.py`](align_models.py) | the ground images of all COLMAP models of one section → one mosaic that agrees with itself and, where road markings allow it, with a reference orthophoto |
| [`export_viewer_data.py`](export_viewer_data.py) | GeoTIFFs of one or more scenes → WebP chunks and `manifest.json` for the [viewer](../../viewer/) |

## Several models of one section

```bash
pipelines/.venv/bin/python pipelines/5-export/align_models.py --models <section>/models/m* \
  --reference <section>/ref/dop20.tif --out <section>/aligned [--method similarity] [--tie-points tie_points.json]
```

| `--method` | Each model gets |
|---|---|
| `shift` (default) | one 2D shift from marking patches against the reference and from matched overlaps (R-248) |
| `similarity` | a shift, a small rotation and a small scale, if it shares at least two photos or tie points with another model; otherwise the same shift as with `shift` |

**Why not `similarity` by default:** readers of `shifts.json` that only know `shift` (the sign layers in
[`../signs`](../signs/README.md)) are right at the centre of a model and up to 1.7 m off at its ends. Switch once they
use `transform`.

How `similarity` solves (constants at the top of the script):

- **Shared photos.** The camera centre of one photo in two models is one point. Photos on which the two models do not
  agree up to a similarity are left out; at most 10 per pair are used, with 0.15 m each. Two photos count less
  (0.4 m); a single one is not used, as nothing confirms it.
- **GPS.** The fit of a model is trusted to 1.2 m / √(number of 40 m cells with cameras), at best 0.3 m, in shift,
  rotation and scale. All models of a group share one unknown GPS offset. Long models therefore stay stiff and short
  ones follow.
- **Marking patches.** The rule is the present one (at least 3 patches within 0.8 m of their median), applied to all
  models joined by photos together. If several models contribute, the agreeing patches must also be the majority.
- **Overlaps** of the rasters are used only for pairs with fewer than 3 shared photos. For the others they are a check:
  see `residual_m` of the links.
- **Tie points** of [`../signs/locate_v2.py`](../signs/README-v2.md), kind `sign`, between two models of this section.
- A model that would need more than 6 % scale or 3° rotation is only shifted.

Missing poses or GPS positions are not an error: the model is shifted only and `notes` says why.

### shifts.json

| Field | Meaning |
|---|---|
| `models[].shift` | displacement (m) at the centre of the model; with `--method shift` valid everywhere |
| `models[].anchored_by` | marking patches of this model that were used |
| `models[].transform` | only `similarity`: `centre`, `shift`, `rotation_deg` (counter-clockwise), `scale` |
| `models[].group`, `group_anchored_by` | only `similarity`: models solved together, and their patches in total |
| `links[]` | matched overlaps; `x`, `y` (only `similarity`) is their place in model `a` |
| `ties[]` | only `similarity`: per pair the number of agreeing photos or tie points and their distance before and after |
| `method`, `notes` | only `similarity` |

A point `x` of a model, in map coordinates after its GPS fit (the georeference of `ground_twoband.tif`), moves to

```
centre + shift + scale * R(rotation_deg) * (x - centre)      R(a) = [[cos a, -sin a], [sin a, cos a]]
```

Without `transform` it moves to `x + shift`.

### Limits

- A similarity closes the gap where two models meet by turning or scaling the whole model. COLMAP models bend, so the
  far end can move away from GPS (in the tests by up to 1.7 m).
- The scale also stretches what each photo shows, although the renderer draws that at the right size from the camera
  height. At 1 % this is 5 cm at 5 m from the track. Rendering again with corrected poses would avoid it.
- Models of different sections are not tied to each other.

## OpenAerialMap

```bash
pipelines/5-export/export_oam.sh <scene>/ground/ground_twoband.tif <exports>/obernai-nord
```

Before uploading, look through the image at full zoom for people and number plates. People are
masked by a segmentation model, not by hand, so body parts can remain at the edges of masks. Then
upload the `.cog.tif` at [upload.imagery.hotosm.org](https://upload.imagery.hotosm.org/). Suggested form
values for a street-level capture: platform "other" (bike helmet / selfie stick), sensor "GoPro MAX 2",
acquisition start and end from the capture, licence CC BY 4.0, and a description that says the ground
was assumed flat and that the position is GPS-level (a metre or a few). Examples: the two items linked
from the [README](../../README.md#results).

Big outputs: a 2 cm image of a 2 km route is about 32,000 x 35,000 px and the COG about 40 MB, but the
intermediate GeoTIFFs of `scene_ground.sh` need several GB. Put the output folder on external storage
if the disk is tight.

## Viewer

```bash
pipelines/.venv/bin/python pipelines/5-export/export_viewer_data.py --scenes <scenes.json>
cd viewer && bun run dev
```

The scene list format is in the script's docstring (`--help`). Output goes to `<workspace>/data/viewer-data/`,
which `viewer/public/data` links to; see [viewer/README.md](../../viewer/README.md).

## Frames for Panoramax and Mapillary

See [1-ingest](../1-ingest/README.md#frames-for-panoramax): frames every 2-3 m, anonymised with
[`../2-masks/anonymise/`](../2-masks/anonymise/).
