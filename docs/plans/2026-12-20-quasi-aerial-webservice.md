# Concept: the quasi-aerial pipeline as a web service (2026-12-20)

Status: version 1 built and tested on the server with 48 photos (2026-12-25), not deployed; the text below is the concept of 2026-12-20. Owner's question (dictated 2026-12-20): can a web
application on our staging servers turn an uploaded 360° photo series into a quasi-aerial image,
automatically, with a job ID, a status endpoint, fixed checks with clear error messages, results
as GeoTIFF or PMTiles on S3 behind a service URL, originals deleted after the run, usable by us
and by others?

Prototype: `quasi-aerial-imagery/pipelines/auto/autoprocess.py`, tested read-only on
the Lörrach data (section 9). This is the public version; the internal version keeps the server survey and the
reconsidered alternatives (sections 2 and 10).

Legend: **[M]** measured here, **[V]** read from a file or doc, **[A]** assumption, to be checked.

> **Changed 2026-12-22 (owner, D-148): the worker runs on the Panoramax VPS, not on a staging server.**
> It has spare capacity for now. Where older text below says "staging", section 2 and D-148 win.
>
> **Built 2026-12-25, version 1.** The service (upload page, queue, worker container, deployment) lives in a private repository of its
> own; this repository stays the pipeline. Where the text below differs, this holds: photos stay on the server and only results
> go to S3; SQLite instead of Postgres; one section and one camera per job, photos only; a person releases every image before it
> becomes public, because parts of number plates were readable in an older one; no GPU for now.

## 1. Short answer

- **Yes for the job logic; compute only slowly on our existing servers.** The pipeline can run
  as a job with fixed if-then checks: the prototype rejects bad uploads before compute and grades
  finished runs, and on 15 Lörrach sections it found a collapsed model that had gone into a mosaic
  unseen (R-256, now a gate in the chain, D-141).
- **Our existing web servers have no GPU.** Segmentation on 4 CPU cores takes 16.1 s per frame,
  6.2× slower than the Mac's GPU, with the same labels (R-258) [M]. One 1,200-photo section ≈ 5.4 h
  of segmentation. Fine for street- or district-size jobs.
- **Delivery without a tile server** (owner, D-145): Maid is the only target. Maid does not read
  raster PMTiles today [V, code], but it is our software, and the Maid session estimates the change
  at 1 to 2 hours of agent work, first without the imagery offset. Then Maid reads one PMTiles file per job straight from S3 by range requests, behind a plain
  proxy or CDN for the named URL. iD is out of scope; its fallback is an OAM upload (section 6).
- **Results are public, originals are deleted, upload is our own** (owner, D-142 to D-144).
  Uploads do not go through Panoramax; its server only lends CPU to the worker (D-148).

## 2. The servers

The full server survey (hardware, load, services) is in the internal version of this plan. In short:
the web servers we already run have spare CPU but no GPU and no swap, so a worker there needs hard
memory and CPU limits. Segmentation on 4 CPU cores of such a server: 16.1 s per frame against
2.6 s on the Mac's GPU, same labels (R-258). One 1,200-photo section needs about 5.4 h of
segmentation, a city of 40,000 photos about 7.5 days. Chosen server (D-148): the VPS of
our Panoramax instance, also without a GPU.

### GPU for the segmentation step (2026-12-22, proposal, not decided)

Only segmentation clearly gains from a GPU. COLMAP mapping and rendering are CPU work and stay on the
VPS; renting a GPU while they run would waste money. Rented GPU: Scaleway `L4-1-24G` (24 GB), about
€0.79 per hour while running [V, price pages say 0.75 to 0.79].

| Segmentation only | CPU, 4 cores [M, R-258] | GPU at the Mac's speed, 2.6 s [A] | GPU at 1 s per frame [A] |
|---|---|---|---|
| 1,200 photos | 5.4 h, €0 extra | 0.9 h, about €0.70 | 0.3 h, about €0.30 |
| 40,000 photos (Lörrach) | 7.5 days, €0 extra | 29 h, about €23 | 11 h, about €9 |

Boot, model load and transfer come on top. The speed on an L4 is **not measured**; a benchmark with
the 20 frames of R-258 costs under €1. Proposal: CPU by default, GPU for large or urgent jobs.

Use an instance of its own with its own time limit, stopped through the Scaleway API (an OS shutdown
keeps billing). Photos on it are personal data: delete them after each section and keep it in the EU.

## 3. Architecture

```
 user (web page / CLI)                                       iD, Maid, QGIS
        │ 1 create job (metadata)                                  ▲ XYZ tiles
        │ 2 upload photos (resumable, direct to S3)                │
        ▼                                                          │
 API (small app, any server) ──── Postgres: jobs, checks, events   tile endpoint (TiTiler or Martin)
        │ 3 enqueue                                                 ▲ range reads
        ▼                                                          │
 worker container on the Panoramax VPS (one job at a time, cgroup-limited)
   pre-flight checks → sections → per section: ingest, masks, COLMAP, gate, labels, render,
   align → mosaic → COG (+ PMTiles) to S3 → delete originals → status done + deep link
```

- **API**: a small TanStack Start or plain Bun app (our stack), on any of our small servers. It only writes rows and hands out presigned upload URLs, so 2 cores are enough.
- **Queue**: a `job` table with `SELECT … FOR UPDATE SKIP LOCKED`; no Redis. One worker, one job at a
  time, because memory is the limit (learnings: memory and disk).
- **Worker**: one Docker image with COLMAP (CPU build), GDAL, the two Python environments and the
  model weights. It pulls the job's photos from S3 to a local volume, runs the chain, writes status
  after every step, pushes the result and deletes the local copy. It is the Lörrach chain
  (`loerrach_chain.sh`) with the Lörrach paths turned into job parameters.
- **Uploads go straight to S3** (multipart, presigned), never through the API. 1,000 photos at 8K are
  about 7 GB; Lörrach was 348 GB, which is a CLI or a disk, not a browser.

### Job API (draft)

| Call | Does |
|---|---|
| `POST /jobs` | metadata in (below), returns `job_id` and an upload session |
| `PUT` presigned multipart URLs | photos to `s3://…/uploads/<job_id>/` |
| `POST /jobs/{id}/submit` | upload complete: checks start |
| `GET /jobs/{id}` | status document (shape below) |
| `GET /jobs/{id}/log` | event list, for the status page |
| `DELETE /jobs/{id}` | cancel, delete uploads and results |

Metadata: name, **camera height in m** (required, D-076: 10 cm wrong = 5 % scale), area (optional
GeoJSON polygon, else the convex hull of the photos), ground resolution (5 cm default, 2 to 10 cm),
licence of the result, visibility (private link, organisation, public), contact. The camera is read
from EXIF, not asked.

### Status document

The prototype writes exactly this file (`<job>/status.json`, atomic replace):

```json
{ "job_id": "…", "state": "running", "step": "S003/poses",
  "checks": [ { "id": "spacing", "result": "warn", "value": 8.9, "threshold": [3, 15],
                "message": "Median 8.9 m between photos. Above 3 m the street network breaks into several models; …" } ],
  "steps": [ … ], "error": null, "result": null, "created": "…", "updated": "…" }
```

States: `created → uploading → queued → checking → rejected | accepted → running (step, section i
of n) → publishing → done | failed | cancelled`. `done` carries the deep link (viewer URL with the
map at the result) and the tile URL template. A job with warnings is still `done`; the checks say
what is weak.

## 4. The checks

Every check returns pass, warn or fail with the measured value, the threshold and a message for the
uploader. Thresholds rest on earlier runs (IDs in the prototype source). "Lörrach" says what it gave
on the real data (section 9).

### Before compute (EXIF only, about 1 min per 2,000 photos read from a USB disk [M])

| Check | Fail | Warn | Evidence | Lörrach |
|---|---|---|---|---|
| photo count | < 50 | – | R-084 | – |
| camera height given | missing or outside 1 to 3 m | – | D-076 | dusk set without height: fail |
| camera supported | Make/Model not GoPro MAX / MAX 2 | – | only these tested | MAX 2, 2 bodies |
| equirectangular | not 2:1 or `ProjectionType` ≠ equirectangular | – | ingest | pass |
| GPS present | < 80 % with GPS and time | < 95 % | – | 100 % |
| capture date | – | dates before 2020 (written before the fix, dropped) | R-181 | pass |
| GPS jumps | – | > 200 m within 5 s (no 3D fix, dropped) | R-181 | none |
| stops | – | > 30 % below 3 km/h (dropped) | R-193 | 0 to 10 % |
| spacing | median > 15 m | median > 3 m | R-108, D-134 | **warn: 8.9 to 12.3 m** |
| light | > 50 % dark (ISO > 1600 or slower than 1/250 s) | > 10 % | Lörrach plan | dusk set: fail, 100 % |
| camera bodies | – | – (info: one helmet mask per body) | R-246 | 2 |
| area | – | – (info: track km, bbox, number of sections) | plan 2026-12-18 | S017: 20.6 km, 2 sections |

Sky: there is no pre-flight test for a textured sky; the sky cut (`SKY_ELEV=16`, D-116) is always
on, and a failure shows up as "no initial pair" in COLMAP (below).

### During the run (from exit codes and logs)

| Event | Detection | Message and action |
|---|---|---|
| out of memory, disk or swap | `guarded_run.sh` exit 99, `monitor.log` | "Ran out of memory in step X." Retry once with half the threads and tile jobs, then fail |
| no initial image pair | mapper log `No good initial image pair` or no model | "The photos do not overlap enough to start a reconstruction (street too uniform, photos too far apart)." Section skipped |
| collapsed model | median GPS residual of a model > 10 m (D-141, R-256) | model left out of the mosaic, warning |
| small models | < 20 images | dropped (D-134), counted in the registration check |
| co-registration fails | render exit code | render again without it (as the chain does), warning |
| deadline or cancel | scheduler | state `queued` again, resumes at the next window |
| source file missing | count of EXIF records ≠ count of files (pre-flight `readable`) | fail before compute; in Lörrach a renamed folder made exiftool stall the chain |
| many small models | `models:` line, share of models < 20 images | warning "fragmented: stops, turns or an uneven photo interval" (S008: 18 of 35 models < 20) |
| model not anchored | `shifts.json`: `anchored_by` 0 and shift (0, 0) | warning per model: stays at its GPS offset of 2 to 5 m (S022 m0) |
| two files with the same name | ingest link collision | files renamed with camera folder (fixed in the chain, D-140) |

### After the run

| Check | Fail | Warn | Lörrach (15 finished sections) |
|---|---|---|---|
| registration: share of frames in models of ≥ 20 images, each counted once | < 25 % | < 80 % | 0 % (S034), 17 % (S036), 32 to 74 % in 9, ≥ 84 % in 5 |
| GPS residual per model | every model > 10 m | any model > 3.5 m (or > 10 m: dropped) | S031 m0 31.7 m, the rest 0.1 to 2.5 m |
| render | no model rendered | a model without image | all rendered; 1 to 3 small models without co-registration |
| alignment to a reference orthophoto | no result | < 50 % of the ground area has a marking patch to check its position | 0 to 100 %; 7 sections < 50 % |
| output | no mosaic | – | 2 to 17 MB per section at 5 cm |

**Gap found**: S034 passed every pre-flight check and gave no usable model (7 and 5 images). A
cheap predictor would be "photos per connected sequence" or a 2-minute COLMAP feature-and-match run
on a sample; the plain spacing check cannot tell. Until then the service has to say up front that
photo time-lapses above 5 m spacing give a patchy result.

## 5. Areas, sections, mosaic

- Input area: the uploader's polygon, or the hull of the photos. Lörrach used the OSM municipal
  boundary.
- Sections along the street network (`make_sections.py`, D-130): about 1,000 to 1,500 photos each,
  30 m overlap at the edges. Small jobs (< 1,500 photos) are one section.
- Per section: every COLMAP model of ≥ 20 images rendered on its own (D-134), the GPS gate (D-141),
  then alignment to a reference orthophoto where one exists (BW DOP20 now; Berlin, NRW and others
  have open DOPs; elsewhere the result stays at GPS level, 1 to 3 m).
- Mosaic: common pixel grid in the local UTM zone, `gdalbuildvrt` + `gdal_translate`, streamed
  (`merge_tiles.py`). Several jobs over the same city can be merged into one city layer later,
  newest on top.

## 6. Output and delivery

### What the editors can read today [V, code read 2026-12-20]

| | iD | Maid |
|---|---|---|
| XYZ / TMS / WMS template | yes (custom background) | yes (`module-imagery/src/custom.ts`, iD-compatible `bg=custom:` links) |
| OpenAerialMap | not built in | yes: HOT's STAC API for the list, HOT's TiTiler for tiles (`oam.ts`) |
| Raster PMTiles | no | no: `module-data-layers/src/pmtiles.ts` accepts only MVT/MLT |
| COG | no | no |

So the owner's assumption that both editors read GeoTIFFs or PMTiles from S3 does not hold today.

Answer of the Maid session (2026-12-20, from the code on `origin/main`, nothing built):
- **Raster PMTiles in Maid is a small change**: `custom.ts` recognises a `….pmtiles` template and
  builds a raster source with `url: pmtiles://…`; the protocol and range reads through the editor's
  fetch exist. About one work step plus a test fixture. Open: whether the imagery offset path
  (`offset-protocol.ts`) works on PMTiles tiles, or PMTiles backgrounds come without offset at first.
  A `bg=custom:` link then works too.
- **COG in the browser: rather not.** New dependency, needs EPSG:3857, decoding cost, many range reads
  on zoom-out over overviews; a background switch is noticeably slower than with fixed tiles.
- **An XYZ endpoint needs nothing new in Maid.** A token in the URL is redacted for `source` /
  `imagery_used` only when named `token=` or `key=` (or `/token/<value>`); a shared `bg=custom:` link
  carries it in clear text, so such a token is effectively public.
- **Discovery**: least work is an ELI-shaped JSON (name, template, coverage, zoom, attribution) that
  an app lists in `maid.config.ts` as a preset source. A STAC catalog read by the OAM code would tie
  us to HOT's STAC and TiTiler again.
- **Compression and caching**: WebP tiles, 512 px (fewer requests); fixed tiles cache per URL in the
  browser and a CDN, COG range reads cache worse. CORS with `Range` and exposed `ETag` (Maid detects a
  changed file by its ETag). A CDN in front is worth it. The Maid session's figure "WebP 25 to 35 %
  smaller than JPEG" is not measured here.

### Options

| | A: COG + TiTiler | B: raster PMTiles + Martin | C: raster PMTiles read by Maid itself |
|---|---|---|---|
| Master file | COG in the local UTM CRS, JPEG (YCbCr) q 85 with a mask, or WebP | PMTiles derived from the COG, EPSG:3857, WebP q 85, 256 px, z15 to z22 (2 cm) or z21 (5 cm) | same as B |
| Tile endpoint | TiTiler + Traefik with token, as on our existing DOP tile server [V] | Martin 2.1, which we already run elsewhere; raster PMTiles support to verify [A] | none for Maid; iD still needs A or B |
| Reprojection | on the fly, any CRS | done once when building | done once |
| Mosaic of many files | VRT or MosaicJSON over COGs | one PMTiles per city, rebuilt; or one per job | one per job, several layers |
| Caching | tiles are made per request: put a cache (Traefik/nginx/CDN) in front | fixed tiles, every range read cacheable; S3 bills each range read as a GET | browser cache only |
| Compression | JPEG ~1:10 for aerial images (DOP server: 25 MB per km² at 10 cm) [V]; WebP smaller, needs GDAL with libwebp | WebP, alpha kept; JPEG loses alpha [V, research 2026-10-16] | same |
| Other users (QGIS, GDAL) | read the COG directly via `/vsicurl` or `/vsis3` [V, cogeo.org] | QGIS reads PMTiles; GDAL's PMTiles driver is vector only [V] | – |

**Proposal (revised after the Maid answer)**: both files, with different jobs.
- **COG as the master** on S3, in the local UTM CRS: the analysis file for QGIS and GDAL, and the
  input to any later mosaic or re-tiling. Not served to editors.
- **Raster PMTiles as the delivery file**: EPSG:3857, WebP, 512 px tiles (at 5 cm and 47.6° N that is
  maxzoom 20; 2 cm would be z21), versioned names plus `latest.json`, on S3 behind a CDN and a named
  URL. Maid reads it directly after the small change above.
- **iD still needs XYZ**: put one tile endpoint in front of the PMTiles (Martin, which we already run, if it serves raster PMTiles [A], or `pmtiles serve`), or TiTiler in front of the COG.
  The same endpoint is the quick path for Maid until the PMTiles change is in.
- Size test on one Lörrach mosaic first: COG JPEG vs WebP, PMTiles WebP 512, and how each looks in
  iD and Maid.

**Owner's decision (2026-12-20, D-145), replaces the proposal above where they differ:**
- Only Maid counts for now. iD is out of scope; if iD is needed, the result goes to OAM and iD uses
  HOT's STAC and TiTiler.
- No tile server (no TiTiler, no Martin): Maid gets raster PMTiles support and reads the file from
  S3 directly. The named URL is a plain reverse proxy or CDN in front of the bucket, which passes
  range requests through. Martin stays an option should an XYZ URL be needed later; it serves
  PMTiles from a URL without a database [A, not checked for raster].
- The COG stays as the master file on S3 for QGIS and later re-tiling.

What the Maid change means [V, `module-imagery/src/custom.ts`, `offset-protocol.ts`]:
- Today a custom background is a URL template (`…/{z}/{x}/{y}.jpg`). Maid turns it into a MapLibre
  raster source; MapLibre asks for each tile by URL.
- With PMTiles there is one file and no tile URLs. The pmtiles library reads the file index and then
  each tile as a byte range of the same file. Maid already does this for vector PMTiles
  (`module-data-layers/src/pmtiles.ts`). The change: `custom.ts` recognises a `.pmtiles` URL and
  builds a raster source `pmtiles://…` with the same protocol.
- The open point is the imagery offset (the "Versatz" slider that shifts a background by a few
  metres to match the map). MapLibre cannot shift a raster layer, so Maid's `offset-protocol.ts`
  fetches the up to four tiles under each shifted tile **by URL** and draws them onto a canvas. A
  PMTiles background has no tile URLs, so that code needs a second way to get a tile (from the
  PMTiles reader). Until then a PMTiles background would show without offset. Our images are
  aligned to DOP20 already (1 to 2 m), so the offset matters less for them than for satellite
  imagery.

### Delivery rules (from the PMTiles notes of the Straßenraumkarte chat, 2026-12-19)

- The server must answer range requests (status 206) with CORS (`GET`, `HEAD`, header `range`,
  expose `etag`), and must not gzip the file on top. Test this on the first file.
- Versioned object names (`<job>/<yyyy-mm-dd>-v<n>.tif`) and a small `latest.json` that is switched
  last. Never overwrite a file that readers may be reading.
- Old versions deleted after a few days.
- Own credentials per bucket prefix; no secrets or token URLs in git.
- GitHub Pages is out: 1 GB per site, and private imagery does not belong there.

### Service URL

`https://imagery.<domain>/q/<job>/<yyyy-mm-dd>-v<n>.pmtiles` for Maid,
`https://imagery.<domain>/q/<job>/latest.json` for metadata, never a raw S3 URL. No token: results
are public (D-142).

### Discovery without OAM

OAM gave three things for free: hosting, a tile server and a list that Maid shows (by view, from
zoom 12). Without it we need a list: a static STAC catalog or an ELI-style JSON next to the files,
read by Maid's background panel. That is Maid work; iD users paste the URL.

## 7. Security and privacy

- **The originals are personal data**: faces, number plates, and the rider's own track with times.
  For other users we process on their behalf (DSGVO Art. 28 contract) and must say what we keep and
  for how long.
- **Retention**: originals deleted from S3 and the worker volume as soon as the job is `done`, and 7
  days after `failed` or `rejected` (so the uploader can retry). Frames and COLMAP data deleted with
  them. Logs keep counts, not file names or positions.
- **Results are public** (owner, D-142): public street space, no personal data in the ground image.
  Caveat to check on real output: at 5 cm, cars and people show from above; plates should be
  unreadable at that scale, and the car layer is removed where segmentation finds cars [A, check one
  Lörrach mosaic at full zoom before the first public release].
- **Originals deleted** after the job (owner, D-143); users keep their own copy for a later re-run.
- **Auth** for upload and job status only. Status URLs are unguessable IDs.
- **Quotas**: photos per job (e.g. 5,000), jobs per user and day, storage per user; one running job
  per user; larger jobs by request.
- **Upload validation**: only JPEG/.36P, size and pixel limits before decoding, EXIF read in the
  worker without network (exiftool has had code execution bugs in the past, CVE-2021-22204), file
  names never used as paths, presigned URLs that expire and are limited to the job prefix.
- **Worker isolation**: non-root, no access to the network or database of other services, only to its
  S3 prefix and the job table, read-only image, memory and CPU limits (section 2).

## 8. Other users

- Start internal (FMC colleagues), then trusted partners, then maybe open. Each step needs the
  privacy text, a licence choice for results (CC BY 4.0 or ODbL; for OSM tracing an explicit
  permission line) and quotas.
- The upload page must say what works, from the capture guide that is still valid
  (`docs/recipe.md`):
  GoPro MAX / MAX 2, time-lapse **video** at 0.5 s preferred, measured camera height, daylight,
  bike up to 15 km/h. Photo series are accepted too (D-146): the `spacing` check passes them at
  ≤ 3 m, warns up to 15 m ("expect gaps and many small models") and rejects above. Most of Lörrach's
  weak results come from photos 9 m apart, which no check after the fact can fix.

## 9. Prototype and what it showed

`quasi-aerial-imagery/pipelines/auto/autoprocess.py`, about 400 lines, `pipelines/.venv` Python
(numbers: R-257):

- `check`: pre-flight checks from EXIF. S017 (2,201 photos, read from a USB disk): accepted with a
  spacing warning in 59 s. S034 (118 photos): accepted, 4 s. `Kamera 3/dunkel` (499 photos, no camera
  height): rejected, light 100 % dark and height missing, 14 s.
- `review`: post-run checks on a finished Lörrach section, read only, 1 to 23 s each. Results for all
  15 finished sections in section 4; outputs in the (not public) imagery folder of the dataset.
- Found on the way: S031 model m0 with a 31.7 m GPS residual was in the mosaic (R-256). The Lörrach
  session now gates every model before rendering (D-141).
- Two thresholds changed after looking at real output: registration fails only below 25 % (S013 gave
  a usable mosaic from 42 %), and a collapsed model drops out instead of failing the section.
- Not built: `run` (the compute steps are the Lörrach chain; wiring them to job parameters is
  mechanical), mapping of COLMAP and guard log lines to messages, the S034 predictor.
- Not run: an end-to-end job from upload to tiles. It needs the Mac free of the Lörrach chain (the
  Lörrach session expects that in 2 to 4 days; until then no COLMAP or segmentation in parallel, the
  Mac already swaps), or the server benchmark (section 2), and the owner's OK in both cases.

## 10. What should be reconsidered

Kept in the internal version. The decisions that came out of it are D-142 to D-146.

## 11. Steps, if the owner goes ahead

1. ~~Benchmark segmentation on a staging server~~ done (R-258): 16.1 s per frame on 4 cores; the GPU
   step can stay on staging for small and medium jobs.
2. Wire the prototype's `run` to the chain steps with job parameters; end-to-end test on one small
   Lörrach section on the Mac between chain runs.
3. Size test: one Lörrach mosaic as COG (JPEG and WebP) and as raster PMTiles (WebP 512); raster
   PMTiles in Maid (Maid session); check plates and people at full zoom before anything goes public.
4. API and status page (TanStack Start), own uploads via presigned S3.
5. Worker container on the Panoramax VPS with limits; internal users only. Before that: 20-frame GPU
   benchmark (section 2). After about three months: decide where the worker moves.
6. Privacy text, quotas, licence; then partners.

## 12. Open questions for the owner

Decided 2026-12-20: own upload (D-144), originals deleted (D-143), results public without token
(D-142), Maid reads raster PMTiles, no tile server, iD out of scope (D-145), video and photos (D-146).
The project is in exploration; no end-to-end run is expected yet.

1. Deployment: the worker needs its own image and compose project on the Panoramax VPS, separate from
   the app's deploy (own repository and GitHub Actions workflow, or a second compose file in the
   pipeline repo). Which repository owns it?
2. Swap on the staging servers via a new Ansible playbook?
3. Shall the Maid session build raster PMTiles in `custom.ts`, first without offset?
4. Who are the first outside users?
