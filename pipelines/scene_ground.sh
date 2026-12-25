#!/bin/zsh
# Standard ground product for a scene that run_scene.sh has reconstructed (D-099):
#   1. semantic labels per frame (Mask2Former Mapillary Vistas)
#   2. base nearest mosaic with labels (no exclusion; for the car layer and as comparison)
#   3. frame co-registration on the ground (vehicles/persons excluded, ROUNDS rounds)
#   4. ground without cars: nearest (with source map) and two-band blend
#   5. car layer from the base label vote
#   6. if REFERENCE (or Berlin WFS) is available: kerb/marking metrics and one similarity
#      registration; registered copies of the delivered rasters
# Renders run in a grid of square tiles of about TILE_M metres; tiles without track are skipped, the
# rest merged. Every render runs under common/guarded_run.sh; JOBS tiles run side by side.
#
# Usage: scene_ground.sh <scene_dir> <frames_dir> <camera_height_m> [out_dir=<scene_dir>/ground]
# Steps 1 and 3-5 use 2-masks/segment and 4-ground; step 6 uses evaluate/. Details: README.md next to this script.
# Env: GSD (output pixel size, default 0.02 m), RENDER_ARGS (extra renderer options), LABELS (existing label dir), COREG (flow; verified = correlation surfaces with a held-out check, for photos several metres apart), ROUNDS (2; 1 with COREG=verified), TILE_M (tile size, 50 m), TILE_MARGIN (metres rendered around each tile and dropped, 2), JOBS (tiles rendered side by side, 1),
#      GROUND_MODEL (npz surface, optional),
#      REFERENCE_DIR (folder with bd_bordstein.geojson / be_fahrbahnmarkierunglinie.geojson);
#      FETCH_REFERENCE=1 downloads them from the Berlin Straßenbefahrung WFS for the scene bbox
#      (only when the scene CRS is EPSG:25833 and the scene lies in Berlin; otherwise skipped),
#      ORTHO_CRS (scene CRS, e.g. EPSG:25832; default: UTM zone at the median GPS position, EPSG:25833 in Berlin),
#      RENDER_MASK_DIR (per-frame ERP masks DIR/<frame file name>.png, white = usable, see render_ground_ortho.py
#      --mask-dir; a frame without its file uses the scene's colmap/helmet_mask.png, if there is one),
#      PYTHON (default pipelines/.venv/bin/python), SEGMENT_PYTHON (default 2-masks/segment/.venv/bin/python),
#      GPS_CACHE (file that keeps the EXIF positions of the frames, default <out>/gps.json),
#      MAX_RSS_MB (3500), MIN_FREE_GB (6), MAX_SWAP_GROWTH_MB (2500): watchdog limits per render tile.
case "${1:-}" in -h|--help|"") sed -n '2,/^case /p' $0 | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;; esac
set -eu
SCENE=${1:A}; FRAMES=${2:A}; HEIGHT=$3; OUT=${4:-$SCENE/ground}; OUT=${OUT:A}
HERE=${0:A:h}; P=${PYTHON:-$HERE/.venv/bin/python}; G=$HERE/common/guarded_run.sh; R=$HERE/4-ground/render_ground_ortho.py
COREG=${COREG:-flow}; [ $COREG = verified ] && ROUNDS=${ROUNDS:-1}; ROUNDS=${ROUNDS:-2}; TILE_M=${TILE_M:-50}; TILE_MARGIN=${TILE_MARGIN:-2}; JOBS=${JOBS:-1}
[ -n "${TILES:-}" ] && { echo "TILES was replaced by TILE_M (square tiles, metres)" >&2; exit 2; }
GV=(MAX_RSS_MB=${MAX_RSS_MB:-3500} MIN_FREE_GB=${MIN_FREE_GB:-6} MAX_SWAP_GROWTH_MB=${MAX_SWAP_GROWTH_MB:-2500})
mkdir -p $OUT
export GPS_CACHE=${GPS_CACHE:-$OUT/gps.json}
LOG=$OUT/scene_ground.log
say() { echo "=== $(date '+%F %T') $*" | tee -a $LOG; }
MODEL=$SCENE/colmap/run/sparse/0
MASK=$(ls $SCENE/colmap/helmet_mask.png 2>/dev/null || true)
BASEARGS=(--model $MODEL --images $FRAMES --camera-height $HEIGHT)
[ -n "${CAMERA_HEIGHTS:-}" ] && BASEARGS+=(--camera-heights $CAMERA_HEIGHTS)  # "8979=1.805,6340=1.95": camera = photo name up to the first _
[ -n "$MASK" ] && BASEARGS+=(--mask $MASK)
[ -n "${GROUND_MODEL:-}" ] && BASEARGS+=(--ground-model ${GROUND_MODEL:A})
[ -n "${ORTHO_CRS:-}" ] && BASEARGS+=(--crs $ORTHO_CRS)
[ -n "${RENDER_MASK_DIR:-}" ] && BASEARGS+=(--mask-dir ${RENDER_MASK_DIR:A})
[ -n "${GSD:-}" ] && BASEARGS+=(--gsd $GSD)  # output pixel size in metres (renderer default 0.02)
# extra renderer options for every render, e.g. RENDER_ARGS="--strip 10 --max-range 12" for a wider strip
[ -n "${RENDER_ARGS:-}" ] && BASEARGS+=(${=RENDER_ARGS})

# 1. labels
LABELS=${LABELS:-$OUT/labels}; LABELS=${LABELS:A}
# only the frames of this model are needed; frames that have a label file are skipped
awk '!/^#/ {if (k++ % 2 == 0) print $10}' $MODEL/txt/images.txt | sort -u > $OUT/frames.txt
NMISS=0; while read -r f; do [ -f $LABELS/${f:r}.png ] || (( NMISS += 1 )); done < $OUT/frames.txt
if [ ! -f $LABELS/labels.json ] || (( NMISS )); then
  say "segmentation of $NMISS of $(wc -l < $OUT/frames.txt | tr -d ' ') frames"
  env $GV MAX_RSS_MB=7000 $G $OUT/run-seg ${SEGMENT_PYTHON:-$HERE/2-masks/segment/.venv/bin/python} $HERE/2-masks/segment/segment_frames.py $FRAMES $LABELS --names-file $OUT/frames.txt
fi

EXTOUT=$($P $R "${BASEARGS[@]}" --output $OUT/unused.tif --print-extent --print-tiles $TILE_M)
EXT=($(echo $EXTOUT | grep EXTENT | cut -d' ' -f2-))
CRS=$(echo $EXTOUT | grep '^CRS ' | cut -d' ' -f2)
TILEBOX=("${(@f)$(echo $EXTOUT | grep '^TILE ' | cut -d' ' -f2-)}")
say "extent ${EXT[*]} ($CRS), ${#TILEBOX} tiles of about $TILE_M m with track"
write_lanes() {  # write_lanes <name> <args...>: one batch file per lane with its share of neighbouring tiles
  local name=$1; shift
  print -l -- "${TILEBOX[@]}" | $P -c '
import json, sys
name, out, lanes, margin, twoband, args = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:]
boxes = [l.split() for l in sys.stdin if l.strip()]
for j in range(lanes):
    batch = []
    for t in range(len(boxes) * j // lanes, len(boxes) * (j + 1) // lanes):
        tile = f"{out}/tiles-{name}/{t + 1}"
        extra = ["--twoband-output", tile + ".twoband.tif"] if twoband else []
        batch.append([*args, *extra, "--bbox", *boxes[t], "--margin", margin, "--output", tile + ".tif"])
    json.dump(batch, open(f"{out}/tiles-{name}/lane{j + 1}.batch", "w"))
' $name $OUT $JOBS $TILE_MARGIN "${ALSO_TWOBAND:-}" "${BASEARGS[@]}" "$@"
}
render_tiled() {  # render_tiled <name> <args...>: every tile (JOBS lanes side by side), then merge; ALSO_TWOBAND=<name2> also merges the two-band blend
  local name=$1; shift
  [ -f $OUT/$name.tif ] && { [ -z "${ALSO_TWOBAND:-}" ] || [ -f $OUT/$ALSO_TWOBAND.tif ]; } && { say "$name exists"; return 0; }
  local lanes=() j p fail=0
  mkdir -p $OUT/tiles-$name; write_lanes $name "$@"
  for ((j=1; j<=JOBS; j++)); do  # one process per lane renders its tiles; a tile with its .json is finished and kept
    env $GV $G $OUT/run-$name-$j $P $R --batch $OUT/tiles-$name/lane$j.batch &
    lanes+=($!)
  done
  for p in $lanes; do wait $p || fail=1; done
  [ $fail = 0 ] || { say "$name: a tile failed (see $OUT/run-$name-*/monitor.log)"; return 1; }
  $P $HERE/4-ground/merge_tiles.py $OUT/$name.tif $OUT/tiles-$name/{1..${#TILEBOX}}.tif > /dev/null
  [ -n "${ALSO_TWOBAND:-}" ] && $P $HERE/4-ground/merge_tiles.py $OUT/$ALSO_TWOBAND.tif $OUT/tiles-$name/{1..${#TILEBOX}}.twoband.tif > /dev/null
  say "$name done"
}

# 2.-4. Every frame is decoded once per set of frame offsets and stored as a patch on the ground grid (patches-*, about
# 1.6 MB per frame at 5 cm, removed when used); tiles and co-registration read the patches.
EX=(--labels $LABELS --exclude-groups vehicle person)
export_patches() {  # export_patches <folder> <args...>: JOBS parts of the frames side by side
  local dir=$1 pids=() j p fail=0; shift
  rm -rf $dir
  for ((j=1; j<=JOBS; j++)); do
    env $GV $G $OUT/run-${dir:t}-$j $P $R "${BASEARGS[@]}" "${EX[@]}" "$@" --export-patches $dir --export-part $j/$JOBS --output $OUT/unused.tif &
    pids+=($!)
  done
  for p in $pids; do wait $p || fail=1; done
  [ $fail = 0 ] || { say "patch export failed (see $OUT/run-${dir:t}-*/)"; return 1; }
}
coregister() {  # coregister <round> <patches>
  env $GV $G $OUT/run-coreg$1 $P $HERE/4-ground/coregister_frames.py --method $COREG --camera-height $HEIGHT --labels $LABELS --jobs $JOBS $2 $OUT/offsets_delta$1.json
  $P - $OUT/offsets.tmp.json $OUT/offsets_delta$1.json <<'PYEOF'
import json, sys
tot = json.load(open(sys.argv[1])); d = json.load(open(sys.argv[2]))
def add(a, b):  # 2 values: shift; 6 values: shift, rotation, scale, tilt
    n = max(len(a), len(b))
    return [round(x + y, 4 if i < 2 else 6) for i, (x, y) in enumerate(zip(a + [0] * (n - len(a)), b + [0] * (n - len(b))))]
json.dump({k: add(tot.get(k, [0, 0]), v) for k, v in d.items()}, open(sys.argv[1], "w"))
PYEOF
}

if [ ! -f $OUT/base.tif ] || [ ! -f $OUT/offsets.json ]; then
  say "patches without offsets"
  export_patches $OUT/patches-0
fi
# frames that show the rider's own shadow: other frames are preferred there; without capture times nothing changes
[ -f $OUT/own-shadow.json ] || [ ! -d $OUT/patches-0 ] || $P $HERE/4-ground/own_shadow.py $OUT/patches-0 $FRAMES $OUT/own-shadow.json --crs $CRS --height $HEIGHT \
  || say "own shadow: failed, rendering without it"
say "base"
render_tiled base --patches $OUT/patches-0 --labels $LABELS --gain-compensation local --blend nearest --median-k 5 --write-source --no-disagreement

if [ ! -f $OUT/offsets.json ]; then
  echo '{}' > $OUT/offsets.tmp.json
  for ((k=1; k<=ROUNDS; k++)); do
    say "co-registration round $k"
    (( k == 1 )) || export_patches $OUT/patches-$((k-1)) --frame-offsets $OUT/offsets.tmp.json
    coregister $k $OUT/patches-$((k-1))
    rm -rf $OUT/patches-$((k-1))  # before the next export: two sets of a large section take 6.5 GB
  done
  mv $OUT/offsets.tmp.json $OUT/offsets.json
fi
rm -rf $OUT/patches-0

if [ ! -f $OUT/ground_nearest.tif ] || [ ! -f $OUT/ground_twoband.tif ]; then
  say "patches with offsets"
  export_patches $OUT/patches-final --frame-offsets $OUT/offsets.json
fi
say "ground nearest and two-band"
SHADOW=(); [ -f $OUT/own-shadow.json ] && SHADOW=(--own-shadow $OUT/own-shadow.json)
ALSO_TWOBAND=ground_twoband render_tiled ground_nearest --patches $OUT/patches-final "${EX[@]}" "${SHADOW[@]}" --frame-offsets $OUT/offsets.json --gain-compensation local --blend nearest --median-k 5 --write-source --no-disagreement
rm -rf $OUT/patches-final

# 5. car layer
[ -f $OUT/cars.geojson ] || $P $HERE/4-ground/car_layer.py $OUT/base.labels.tif --colour $OUT/base.tif --output $OUT/cars > /dev/null

# 6. reference
REF=${REFERENCE_DIR:-$OUT/reference}
IN_BERLIN=0  # rough check: scene CRS EPSG:25833 and the scene centre inside Berlin (13.0-13.8 E, 52.3-52.7 N)
if [ "${CRS:-}" = EPSG:25833 ]; then
  IN_BERLIN=$($P -c "import rasterio;from pyproj import Transformer;b=rasterio.open('$OUT/base.tif').bounds;lon,lat=Transformer.from_crs('EPSG:25833','EPSG:4326',always_xy=True).transform((b.left+b.right)/2,(b.bottom+b.top)/2);print(int(13.0<=lon<=13.8 and 52.3<=lat<=52.7))")
fi
if [ "${FETCH_REFERENCE:-0}" = 1 ] && [ $IN_BERLIN = 0 ] && [ ! -f $REF/bd_bordstein.geojson ]; then
  say "no Berlin reference for this scene (CRS ${CRS:-unknown}, outside Berlin)"
fi
if [ "${FETCH_REFERENCE:-0}" = 1 ] && [ $IN_BERLIN = 1 ] && [ ! -f $REF/bd_bordstein.geojson ]; then
  mkdir -p $REF
  BB=$($P -c "import rasterio;b=rasterio.open('$OUT/base.tif').bounds;print(f'{b.left:.0f},{b.bottom:.0f},{b.right:.0f},{b.top:.0f}')")
  for L in bd_bordstein be_fahrbahnmarkierunglinie; do
    curl -s -o $REF/$L.geojson "https://gdi.berlin.de/services/wfs/strassenbefahrung?service=WFS&version=2.0.0&request=GetFeature&typeNames=strassenbefahrung:$L&outputFormat=application/json&bbox=$BB,urn:ogc:def:crs:EPSG::25833"
  done
  say "reference fetched for $BB"
fi
if [ -f $REF/bd_bordstein.geojson ]; then
  for V in base ground_nearest; do
    for M in bd_bordstein:curb be_fahrbahnmarkierunglinie:marking; do
      [ -f $REF/${M%%:*}.geojson ] || continue
      $P $HERE/evaluate/kerb_reference.py $OUT/$V.labels.tif $REF/${M%%:*}.geojson --group ${M##*:} --source $OUT/$V.source.tif \
        --smooth 1 --output $OUT/metrics_${V}_${M##*:} > /dev/null || say "metric $V ${M##*:} failed"
    done
  done
  $P $HERE/evaluate/register_to_reference.py $OUT/ground_nearest.labels.tif $REF/bd_bordstein.geojson --output $OUT/register --no-scale \
    --apply $OUT/ground_nearest.tif $OUT/ground_twoband.tif $OUT/cars.tif > /dev/null || say "registration failed"
fi

$P - $OUT <<'PYEOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1]); s = {}
for k in sorted(out.glob("offsets_delta*.info.json")):
    s[k.stem] = json.loads(k.read_text())
for k in sorted(out.glob("metrics_*.json")):
    d = json.loads(k.read_text()); c = d.get("continuity", {})
    s[k.stem] = {"length_m": c.get("measured_kerb_length_m"), "wobble_m_rms_p90": c.get("wobble_m_rms_p90"),
                 "share_within": d.get("registered_share_of_near_cells_within")}
r = out / "register.json"
if r.exists():
    d = json.loads(r.read_text()); s["register"] = {k: d[k] for k in ("similarity", "before", "fitted_all")}
c = out / "cars.json"
if c.exists():
    s["cars"] = json.loads(c.read_text())
(out / "summary.json").write_text(json.dumps(s, indent=1))
print(json.dumps(s))
PYEOF
say "done"
