# 5. Export: OpenAerialMap, viewer

| Script | What |
|---|---|
| [`export_oam.sh`](export_oam.sh) | a ground image (e.g. `ground_twoband.tif` from `scene_ground.sh`) → `<out>.cog.tif` (Cloud Optimized GeoTIFF, EPSG:3857, JPEG 90 with a transparency mask) and `<out>.preview.jpg` |
| [`align_models.py`](align_models.py) | the ground images of all COLMAP models of one section → one mosaic that agrees with itself and, where road markings allow it, with a reference orthophoto |
| [`survey_tiles.py`](survey_tiles.py) | the mosaics of all sections → one Cloud Optimized GeoTIFF and one raster PMTiles (WebP, 512 px) of the whole survey; with `--signs` also a version of both with the pictograms beside the street and a line to each sign; with `--cars` also a PMTiles with the outlines of parked cars (blue, orange when uncertain, white when they may have been driving) and the time of the visit per street (`--finished` takes a finished image and writes only the versions with drawings) |
| [`export_viewer_data.py`](export_viewer_data.py) | GeoTIFFs of one or more scenes → WebP chunks and `manifest.json` for the [viewer](../../viewer/) |

## Several models of one section

```bash
pipelines/.venv/bin/python pipelines/5-export/align_models.py --models <section>/models/m* \
  --reference <section>/ref/dop20.tif --out <section>/aligned [--method similarity] [--tie-points tie_points.json] [--reference-field]
```

Without `--reference` the models are only fitted to each other and to GPS.

| `--method` | Each model gets |
|---|---|
| `shift` (default) | one 2D shift from marking patches against the reference and from matched overlaps (R-248) |
| `similarity` | a shift, a small rotation and a small scale, if it shares at least two photos or tie points with another model; otherwise the same shift as with `shift` |

The section chain uses `similarity` (D-158). It is not the default here because a reader of `shifts.json` that only knows
`shift` is up to 1.7 m off at the ends of a model. The scripts in [`../signs`](../signs/README.md) read `transform` and `field`.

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

### `--reference-field`

One shift cannot follow the GPS error, which drifts by metres along a model of a kilometre. The option (default off) adds
a smooth displacement on top of either method, one per group of tied models ([`reference_field.py`](reference_field.py)):
all visible texture is matched in 24 m tiles, and the weak evidence of the tiles is added up along the streets, because
the error changes by only about 0.2 m per 100 m. Marking patches count as extra evidence.

- **Trust.** `good` marks the places where the match is sharp, clearly above chance, and the same from two disjoint
  halves of the tiles. Elsewhere the field follows the good places around it. A group without any good place takes the
  displacement of other groups within 150 m (`field_source: neighbours`, good to about a metre) or keeps its shift.
- **Limits.** The field bends the image by at most 1 %. It cannot repair a jump inside a model, and displacements beyond
  3.5 m (east or north) from the placement before it are not found. Ground under trees in the reference mostly stays without trust.
- Rasters, cars and signs all take the placement from `shifts.json`; rasters are resampled once.
- Try it on a finished section with another `--out`. The signs then need a new run with that `shifts.json`.

### shifts.json

| Field | Meaning |
|---|---|
| `models[].shift` | displacement (m) at the centre of the model, without the field; with `--method shift` valid everywhere |
| `models[].anchored_by` | marking patches of this model that were used |
| `models[].transform` | only `similarity`: `centre`, `shift`, `rotation_deg` (counter-clockwise), `scale` |
| `models[].group`, `group_anchored_by` | only `similarity`: models solved together, and their patches in total |
| `links[]` | matched overlaps; `x`, `y` (only `similarity`) is their place in model `a` |
| `ties[]` | only `similarity`: per pair the number of agreeing photos or tie points and their distance before and after |
| `method`, `notes` | only `similarity` |
| `models[].field` | only `--reference-field`: `origin` (x, y of the south-west grid point), `step` (m), `dx`, `dy` (m, rows from south to north, columns from west to east), `good` (1: trusted) |
| `models[].field_source`, `field_good` | only `--reference-field`: `reference`, `neighbours` or `none`; trusted share of the ground of the model |
| `reference_field[]` | only `--reference-field`: per group of models the trusted share, how much two halves of the tiles differ where they match (p50, p90), the size of the move (p50, max) and the largest gradient |

A point `x` of a model, in map coordinates after its GPS fit (the georeference of `ground_twoband.tif`), moves to

```
centre + shift + scale * R(rotation_deg) * (x - centre)      R(a) = [[cos a, -sin a], [sin a, cos a]]
```

Without `transform` it moves to `x + shift`. With `field`, the result `y` then moves to `y + F(y)`: bilinear between the
grid points, the value of the edge outside. [`../common/moves.py`](../common/moves.py) does all of this, and the inverse.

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
