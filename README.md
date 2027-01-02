# Quasi-aerial imagery from 360° street-level captures

Turn a 360° capture along a route (a GoPro MAX or MAX 2 on a bike helmet or a selfie stick) into a
top-down image of the ground that looks and works like an aerial image: georeferenced, about 2 cm per
pixel, good enough to measure path widths, and with no problem under trees or roofs, because the camera
is below them.

It is an exploration and a proof of concept that works on a laptop, not a finished tool. Background, results and the story behind
it: **[blog post on osm-verkehrswende.org](https://www.osm-verkehrswende.org/quasi-aerial-imagery/posts/2026-10-25-quasi-aerial-imagery-from-360-photos/)**.

## Results

| Capture | What | Image | In an editor |
|---|---|---|---|
| Obernai (Alsace), bike path north of the bridge, 2026-10-23 | 143 frames from the helmet at 1.90 m, about 80 x 146 m at about 2 cm | OpenAerialMap [item ef24d727](https://api.imagery.hotosm.org/browser/stac/collections/openaerialmap/items/ef24d727-3830-43be-8e87-ebe887d60e93?.language=de&.asset=asset-original); PMTiles of the whole route (2 cm, aligned to the IGN orthophoto, number plates blurred): [plain](https://tiles.osm-berlin.org/quasi-aerial-imagery/obernai_2cm.pmtiles) ([view](https://pmtiles.io/#url=https://tiles.osm-berlin.org/quasi-aerial-imagery/obernai_2cm.pmtiles&map=19/48.457137/7.489105)) | [MAID](https://osm-editor-kit.github.io/maid/maid/?map=19/48.457137/7.489105&bg=custom:https://tiles.osm-berlin.org/quasi-aerial-imagery/obernai_2cm.pmtiles&lens=none&overlays=none), [MAID (OAM, older version)](https://osm-editor-kit.github.io/maid/maid/?lens=none&photo_type=flat,panoramic&bg=oam:ef24d727-3830-43be-8e87-ebe887d60e93&overlays=none&map=19.87/48.459805/7.491292) |
| Mont Sainte-Odile (Alsace), walk on the convent terraces, 2026-10-24 | 591 frames from a selfie stick at 2.01 m, slopes and stairs, 3 cm | OpenAerialMap [item 1e7cb303](https://api.imagery.hotosm.org/browser/stac/collections/openaerialmap/items/1e7cb303-0c37-4904-81bf-374640b500af?.language=de); PMTiles (2 cm, number plate check run): [plain](https://tiles.osm-berlin.org/quasi-aerial-imagery/sainte-odile_2cm.pmtiles) ([view](https://pmtiles.io/#url=https://tiles.osm-berlin.org/quasi-aerial-imagery/sainte-odile_2cm.pmtiles&map=19/48.437788/7.405158)) | [MAID](https://osm-editor-kit.github.io/maid/maid/?map=19/48.437788/7.405158&bg=custom:https://tiles.osm-berlin.org/quasi-aerial-imagery/sainte-odile_2cm.pmtiles&lens=none&overlays=none), [MAID (OAM, older version)](https://osm-editor-kit.github.io/maid/maid/?lens=none&photo_type=flat,panoramic&bg=oam:1e7cb303-0c37-4904-81bf-374640b500af&overlays=none&map=19/48.43799/7.40507) |
| Lörrach (Baden-Württemberg), streets of the town by bike, 2026-09 | about 39,500 photos from the helmet in 35 sections, 5 cm, aligned to the official orthophoto; number plates blurred (D-179) | PMTiles: [plain](https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm.pmtiles) ([view](https://pmtiles.io/#url=https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm.pmtiles&map=19.09/47.6265493/7.6788426)), [with signs](https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm-signs.pmtiles) ([view](https://pmtiles.io/#url=https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm-signs.pmtiles&map=19.09/47.6265493/7.6788426)) | [MAID Parking](https://osm-editor-kit.github.io/maid/maid-parking/?map=20.19/47.626594/7.678790&bg=custom:https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm-signs.pmtiles&lens=none&overlays=none) |

Computing time on one laptop (Apple M4, 10 cores, 24 GB RAM), summed from the step logs of the chain:

- Obernai: about 40 min for the whole route at 5 cm (poses 2 min, labels 45 min, image 5 min, signs 30 min), then a 2 cm render.
- Mont Sainte-Odile: about 50 min at 5 cm, then 30 min for the 2 cm render.
- Lörrach (about 39,500 photos, 35 sections): about 77 hours of step time for all of them (plus two sections without a usable image and the redo of two), spread over nights and quiet days from
  2026-12-19 to 2026-12-26 with up to three steps at a time (R-302, R-303); retries are included. The whole image then
  took 20 min (R-304) and the number-plate blur about 2 hours (R-305).

Earlier tests in Berlin with photo series worked only so-so; video is the better capture.

How good it is: in Obernai a path measured 3.82 m in the image and 3.95 m and 3.98 m on site (phone
measure app), 3–4 % short (R-191, R-214). Relative measurements are good; the absolute position is GPS
level, a metre or a few, not survey grade. Details: [docs/learnings.md#accuracy](docs/learnings.md#accuracy).

## Parked cars

An optional layer marks parked cars near the street, each with a footprint on top of the image. It is found in the 360° photos,
where neighbouring cars can be told apart better than on the ground. It is a help for people who count parked cars, not a count.

Lörrach with the car layer: [MAID Parking](https://osm-editor-kit.github.io/maid/maid-parking/?map=20.19/47.626594/7.678790&bg=custom:https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm-cars.pmtiles&lens=none&overlays=none),
[PMTiles](https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm-cars.pmtiles) ([view](https://pmtiles.io/#url=https://tiles.osm-berlin.org/quasi-aerial-imagery/loerrach_5cm-cars.pmtiles&map=19.09/47.6265493/7.6788426)).

| Colour | Meaning |
|---|---|
| blue | parked car, seen in at least two photos and with a good fit |
| orange | uncertain: seen in one photo only, or a poor fit; check it in a photo |
| white outline, not filled | may have been driving |

The label on a street (from zoom 18) says when its photos were taken; each street shows the cars of one visit.
Vans, partly hidden cars and driving cars are the weak points. How it works, how to run it and how good it is:
[pipelines/cars/README.md](pipelines/cars/README.md).

## How it works

1. **Ingest** the 360° video into frames every 1–1.5 m with GPS from the camera's telemetry.
2. **Mask the helmet** (found from what stays the same in every frame), **the sky** (textured clouds
   break the reconstruction) and **people** and things riding along (a segmentation model).
3. **Reconstruct the camera positions with [COLMAP](https://colmap.github.io/)** on the full 360°
   frame, with the GPS track as a prior for scale and position.
4. **Project, align and blend:** every ground cell takes its pixel from the full-resolution frames,
   assuming flat ground one camera height below the camera; frames are aligned to each other and
   blended with soft seams; cars and people are left out.
5. **Blur number plates** in the finished image: around every car left out and wherever the plate
   detector finds one (D-179). Automatic only; it can miss some.
6. **Export** a Cloud Optimized GeoTIFF for [HOT OpenAerialMap](https://imagery.hotosm.org/), and raster
   [PMTiles](https://docs.protomaps.com/pmtiles/) (WebP tiles in one file). PMTiles need no tile server:
   any web space that answers HTTP range requests will do, a plain FTP host or S3.
   [tools/upload_pmtiles.ts](tools/upload_pmtiles.ts) uploads them over FTPS. An editor such as MAID
   then shows them as background imagery through a link (`bg=custom:<url of the .pmtiles>`).
   In JOSM the [PMTiles imagery plugin](josm-plugin/) does the same.

OpenDroneMap, which earlier attempts used, did not work for 360° street-level images; this and other
dead ends are in [docs/failed-explorations.md](docs/failed-explorations.md).

## Use it yourself

**[docs/recipe.md](docs/recipe.md)**: capture checklist, the commands for one capture end to end,
and what to do when it goes wrong. Setup and the step folders: [pipelines/README.md](pipelines/README.md).

## Repository

| Path | What |
|---|---|
| [pipelines/](pipelines/) | the steps as folders `1-ingest` … `5-export`, plus `evaluate` and `common`; `run_scene.sh` and `scene_ground.sh` chain them |
| [pipelines/chain/](pipelines/chain/) | many street sections unattended, up to an aligned mosaic; needs a reference orthophoto |
| [pipelines/signs/](pipelines/signs/) | a point layer of German traffic signs from the same photos |
| [pipelines/cars/](pipelines/cars/) | optional: one footprint per parked car above the image, see [Parked cars](#parked-cars) |
| [third-party/](third-party/) | script that fetches foreign software and model weights |
| [viewer/](viewer/) | local MapLibre app to look at results, fade them over a background map and measure |
| [tools/upload_pmtiles.ts](tools/upload_pmtiles.ts) | uploads raster PMTiles to a plain (old-style) FTP web space, so an editor such as Finch can show them as background imagery via a URL template; settings in `.env` |
| [josm-plugin/](josm-plugin/) | extra: a plugin for the editor JOSM that shows raster PMTiles; one file to download and put into a folder |
| [docs/recipe.md](docs/recipe.md) | how to capture and process |
| [docs/learnings.md](docs/learnings.md) | what we know today and why the settings are what they are |
| [docs/failed-explorations.md](docs/failed-explorations.md) | dead ends worth knowing |
| [docs/log/](docs/log/) | every decision (`D-xxx`) and every measured result (`R-xxx`), cleaned for publication |
| [AGENTS.md](AGENTS.md) | working rules for people and coding agents |

## Data and privacy

No frames, reconstructions, model weights or videos are in this repository, and none are published.
The published images were checked for people and number plates before upload; if you still find
something identifiable, please open an issue and it will be taken down.

## Licence

Code: [MIT](LICENSE), except [josm-plugin/](josm-plugin/): [GPL v2 or later](josm-plugin/LICENSE). Documentation and result images: [CC BY 4.0](LICENSE-DATA.md).

The models and libraries the pipeline uses have their own licences, and some of them exclude or restrict commercial use. For this
proof of concept that is fine. Before professional or commercial use, the licences have to be reviewed properly and some
models probably replaced; a [first overview](docs/research/2027-01-01-commercial-use-of-models.md) exists.
