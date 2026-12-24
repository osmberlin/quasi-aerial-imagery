# Poses for all photos at once

[`global_poses.py`](global_poses.py) takes the place of COLMAP's `pose_prior_mapper` for 360° street photos with GPS.
It reads the same COLMAP database (features and matches as before) and writes COLMAP models, but solves the rotations
and positions of all photos together from the photo pairs and the GPS. The mapper adds photo after photo and stops
where the next one does not fit; this solver has no such place to stop.

```bash
uv venv --python 3.12 pipelines/3-poses/global/.venv
uv pip install --python pipelines/3-poses/global/.venv/bin/python -r pipelines/3-poses/global/requirements.txt
pipelines/3-poses/global/.venv/bin/python pipelines/3-poses/global/global_poses.py <run>/database.db <run>/sparse
```

The environment is separate because pycolmap must match the COLMAP version of the database (4.2.1).
`--help` lists the options.

## Output

`<run>/sparse/0, 1, ...`: one model per connected group of photos, largest first. `--max-images 200` splits them into parts
that share the photos of about 8 m; the renderer does not need that, and every cut shows as a seam in the mosaic. Every
model holds `z_up.json` beside the usual files: its z axis is vertical, and the file names the CRS and the origin of the
coordinates. [`render_ground_ortho.py`](../../4-ground/render_ground_ortho.py) then keeps this axis instead of levelling
the model by the plane through its cameras, which is undefined on a straight street.
`report.json`: photos placed, photos dropped with the reason, distance to GPS, size and flatness of the models.

The folder appears only when it is complete. No usable pairs: a folder with `report.json` only. With `--threads 1` two
runs give identical files; with more threads they differ by about 2 cm, because the sums in the bundle adjustment are
added in another order.

## What holds the result

- **Scale and place**: GPS, 1 m per photo (horizontal). Accuracy is that of GPS; the comparison with an orthophoto comes in
  [`5-export`](../../5-export/README.md).
- **Vertical**: the roll of the photos. The head nods by 10 to 15 degrees but rolls by about one, so the camera's right
  axis is horizontal. This corrects the tilt across the riding direction (0.4 to 2 degrees on the test sections); along a
  straight street the tilt stays about where the GPS heights put it.
- **Single photos**: dropped with fewer than 15 points, on one spot with the photo before although GPS moved on (a
  repeating facade matches one period further; COLMAP's mapper makes the same mistake), more than 10 m from their GPS (after the common offset of the
  neighbourhood), more than 45 degrees off vertical, or more than 2 m above or below the photos around them. Photos without
  GPS are left out.

## Tests

```bash
pipelines/3-poses/global/.venv/bin/python -m pytest pipelines/3-poses/global/tests
```
