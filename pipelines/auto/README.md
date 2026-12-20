# auto: the pipeline as a job with fixed checks (prototype)

`autoprocess.py` checks a capture before any compute and grades a finished run afterwards. Each
check ends in pass, warn or fail and comes with a message the uploader can understand. After every
check the result goes to `<job>/status.json`, in the form a status endpoint of a web service would
serve it. Concept: [docs/plans/2026-12-20-quasi-aerial-webservice.md](../../docs/plans/2026-12-20-quasi-aerial-webservice.md).

Status: prototype. `check` and `review` work. `run` is not wired; the compute steps are those of the
Lörrach chain (see the concept, section 3).

## Use

Run with `pipelines/.venv/bin/python`. `exiftool` must be on the path.

```bash
# before compute: EXIF only, about 1 min per 2,000 photos from a USB disk
pipelines/.venv/bin/python pipelines/auto/autoprocess.py check --job <job-dir> --photos <photo-dir> --camera-height 1.9

# after a run: reads the COLMAP models, logs and aligned mosaic of one section
pipelines/.venv/bin/python pipelines/auto/autoprocess.py review --job <job-dir> --section-dir <section-dir>
```

`check` also takes `--sections-csv <csv> --section <id> --photo-root <dir>` for a capture already
split into sections. Nothing is written outside `--job`.

## Checks

The thresholds are constants at the top of the script, and each one cites the evidence it rests on.

| When | Check | Fail | Warn |
|---|---|---|---|
| before | `photo_count` | under 50 photos | – |
| before | `readable` | files missing from exiftool output | – |
| before | `camera_supported`, `equirectangular` | not a GoPro MAX / MAX 2, not 2:1 | – |
| before | `camera_height` | missing or outside 1 to 3 m | – |
| before | `gps_present` | under 80 % with GPS | under 95 % |
| before | `gps_jumps` | – | jumps over 200 m within 5 s |
| before | `spacing` | median over 15 m | over 3 m (D-146) |
| before | `light` | over 50 % dark or slow | over 10 % |
| before | `stops`, `capture_date` | – | over 30 % standing; before 2020 |
| after | `registration` | under 25 % of frames in a model | under 80 % |
| after | `gps_residual` | every model over 10 m | some models over 10 m (they are dropped, D-141) |
| after | `render`, `align`, `output` | render failed, no mosaic | fallbacks, under 50 % of the area anchored |

Results on the Lörrach data: R-257 in [docs/log/RESULTS.md](../../docs/log/RESULTS.md).

## Known gap

`spacing` does not predict registration. Section S034 passed the pre-flight checks and later gave
no model at all.
