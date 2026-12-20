# Plan: two-band and gain-compensation blending in the public renderer

Date: 2026-12-20. Status: plan only, nothing implemented.

## Question

A workspace inventory reported that the abandoned public attempt from 2026-10-14 holds uncommitted
working-tree changes to its `render_ground_ortho.py` (about 280 lines, 2026-10-15) with `twoband()`,
`--blend twoband`, `--twoband-scale`, `--median-k` and `--gain-compensation`, and that these are missing
from today's renderer [`pipelines/4-ground/render_ground_ortho.py`](../../pipelines/4-ground/render_ground_ortho.py).

## Finding: nothing was dropped, nothing needs porting

The inventory was wrong. The code is in this repository since its first commit and is part of the
standard product. Checked on 2026-12-20 by reading both files, without running anything:

| Old piece | Where it is now |
|---|---|
| `twoband(colour, dist, sigma)` | `render_ground_ortho.py`, `def twoband`: the 28 lines are identical (`diff` of the two function bodies is empty) |
| `--blend {nearest,median,twoband}`, `--twoband-scale 0.5`, `--median-k 5` | same options, same defaults |
| `--gain-compensation {none,global,local}` (const `global`), `--gain-scale 0.6` | same options, same defaults; the local gain field is the same arithmetic, only refactored (`wblur`/`inside` computed once instead of twice) |
| `run_scene.sh`: nearest render with `--gain-compensation local --median-k $MEDIAN_K` | [`pipelines/run_scene.sh`](../../pipelines/run_scene.sh), identical line |
| log rows of that diff (D-087 to D-090, R-105 to R-109) | all present in [DECISIONS.md](../log/DECISIONS.md) and [RESULTS.md](../log/RESULTS.md) |

Of the 506 lines of the old file, 33 do not occur verbatim in the new one. All are older variants of code
that has since grown: fixed EPSG:25833 (now the UTM zone of the scene, `--crs`), one static `--mask`
(now also `--mask-dir`, D-115), `nanmedian` (now an exact sort-based median, D-125), shorter report fields.
None of them is a feature that the new file lacks.

How the history fits together:

- D-088 / R-106 (2026-10-14): a local gain field per frame removes brightness patches; the two-band blend
  alone softened them but left frame borders visible. The gain field was adopted, two-band not yet.
- R-163 / D-099 (2026-10-15): on the co-registered, car-free mosaic two-band softens the remaining seams
  without changing geometry; two-band becomes the delivered ortho (`ground_twoband.tif`).
- D-125 / R-217 to R-221 (2026-10-29 to 31): the tile and caching rewrite kept two-band and derives it from
  the nearest render with `--twoband-output`, so it costs no second render. Only the side file
  `ground_twoband.labels.tif` was dropped, because nothing read it. R-219 measured the tile seams of the
  two-band product (ratio 1.011 with a 2 m margin), R-220 its difference to the old strips.
- [`scene_ground.sh`](../../pipelines/scene_ground.sh) step 4 renders `ground_nearest` with
  `--gain-compensation local --blend nearest --median-k 5` and `ALSO_TWOBAND=ground_twoband`; the base
  mosaic also uses `--gain-compensation local`. R-222 and R-228 ran this on the whole route.

So two-band was neither dropped on purpose nor lost: it is the default deliverable.

## What is actually missing (small)

1. **No unit test** covers `twoband()` or the gain compensation. [`pipelines/4-ground/tests`](../../pipelines/4-ground/tests)
   has only DEM levelling and frame masks.
2. **The seam and compare scripts are not in git.** R-219 (`seam.py`), R-220 (`compare_images.py`) and
   R-221 (`cmp.py`) name scripts that lived in run folders. Only `route_compare.py` is in
   [`pipelines/evaluate/`](../../pipelines/evaluate/). Without them the R-219/R-220 numbers cannot be repeated.
3. **No two-band number on the Lörrach capture.** All two-band judgements come from Berlin scenes
   (R-163 visual, R-219/R-220 against the old code), none compares two-band with nearest on a new scene.
4. The 4-ground README lists `twoband` but not `--gain-compensation`; one line would help.

## Proposed work for the end of the week

Order: 1, 2, 4 need no heavy job and touch no existing file except the README line; 3 needs a render.

1. **Tests** (new file `pipelines/4-ground/tests/test_twoband.py`): synthetic `colour`/`dist` stacks:
   (a) a single frame gives the nearest frame back unchanged; (b) two frames with a brightness step
   give a blend whose low-pass equals the distance-weighted mean and whose high-pass equals the nearest
   frame; (c) NaN/inf cells stay transparent. Gain field: a frame scaled by 1.2 against the reference gets
   a field near 1/1.2 inside, and the fallback gain outside.
2. **Restore the measuring scripts** into `pipelines/evaluate/` (new files, no change to existing ones):
   `seam_ratio.py` (step across tile edges divided by the step across neighbouring rows, rows with at
   least 300 valid cells, as R-219) and `compare_images.py` (mean abs grey difference split by a 50 cm
   Gaussian low-pass, Laplacian sharpness, phase correlation per 256 px block, as R-220). If the originals
   still exist in a run folder of the internal repository, copy them after reading them; otherwise rewrite
   from the R-219/R-220 descriptions and check that they reproduce those numbers on scene-nord
   (R-219: two-band ratio 1.011 with margin; R-220: Laplacian 30.87 vs 30.83).
3. **Measure on one Lörrach section** once the running Lörrach chain is finished (not before; it uses
   `pipelines/` and the machine for 2 to 4 more days). No new render is needed if the section already has
   `ground_nearest.tif` and `ground_twoband.tif` from `scene_ground.sh`; otherwise one `scene_ground.sh`
   run under `guarded_run.sh`. Numbers per product (nearest, two-band):
   - seam ratio over all tile edges (`seam_ratio.py`);
   - sharpness (Laplacian) and low-pass difference (`compare_images.py`) between nearest and two-band;
   - brightness step across frame borders: mean abs luminance difference of the 50 cm low-pass across
     cells where `ground_nearest.source.tif` changes frame, against cells one frame wide inside;
   - the existing DOP20 registration of the section (D-134) on both products, to show geometry is unchanged.
   Then one RESULTS row with the command, the section, the numbers and a viewer layer for each product,
   and a learnings update if the result differs from R-163.
4. README line for `--gain-compensation local` in [`pipelines/4-ground/README.md`](../../pipelines/4-ground/README.md).

No new CLI options and no default changes are proposed: current defaults stay
(`--twoband-scale 0.5`, `--median-k 5`, `--gain-compensation local` in both scripts, `--gain-scale 0.6`).
A scale sweep (0.25 / 0.5 / 1.0 m) is optional, only if step 3 shows visible seams.

## Risks

- Editing `render_ground_ortho.py` while the Lörrach chain runs would change its outputs mid-run. This plan
  does not edit it; new test and evaluate files are safe, but run tests only with the venv idle.
- Rewritten scripts may not match the originals exactly; step 2 checks them against R-219/R-220 before use.
- Two-band takes low frequencies from several frames: where co-registration failed (Lörrach model offsets,
  R-245) it may blur rather than soften. Step 3's DOP20 check covers that.
- The old repositories go to the archive disk soon. If step 2 should copy originals, find them before.

## Effort

- Tests: about 1 h.
- Measuring scripts: 1 to 2 h, plus a few minutes of CPU to reproduce R-219/R-220 on scene-nord.
- Lörrach measurement: about 1 h of work if the rasters exist; plus one `scene_ground.sh` run (tens of
  minutes per section, R-228) if they do not.
- README line: minutes.

Total about half a day, none of it a port.
