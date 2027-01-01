#!/bin/zsh
# Optional: a layer with one footprint per parked car, as a help for a person who counts cars. No other script calls this
# one; without it nothing in the chain or in the ground image changes.
# Usage: run_cars.sh <sections.txt> <streets.geojson> <finished image.tif> <out dir>
# sections.txt and streets.geojson: see select_photos.py. The image is the finished one of the whole survey (5-export/survey_tiles.py),
# with number plates removed when the layer will be published.
# Writes <out dir>/: photos.json, masks/, run/ (stages of find_cars.py), cars.geojson, <image name>-cars.pmtiles, cars.log.
# Resumable: what was made from the same settings and files is kept (photo list, masks, stages, PMTiles). Another camera height,
# CRS, time zone, street file, pose or image makes again what depends on it.
# Environment: CAMERA_HEIGHTS (required: metres, or per camera "8979=1.805,6340=1.95"), ORTHO_CRS (default: UTM zone), TIMEZONE (Europe/Berlin),
# CARS_PYTHON (default pipelines/cars/.venv), PYTHON (pipelines/.venv), CAR_WEIGHTS (default third-party/rf-detr/rf-detr-seg-large.pt),
# DEVICE (mps; cuda or cpu elsewhere), JOBS (3), NICE (10), TILES (1; 0: no PMTiles), watchdog limits as in common/guarded_run.sh
# (default here: MAX_RSS_MB 5000).
case "${1:-}" in -h|--help|"") sed -n '2,/^case /p' $0 | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;; esac
set -eu -o pipefail
HERE=${0:A:h}; PL=${HERE:h}; REPO=${PL:h}
SECTIONS=${1:A}; EDGES=${2:A}; IMAGE=${3:A}; OUT=${4:A}
CARS_PY=${CARS_PYTHON:-$HERE/.venv/bin/python}; PY=${PYTHON:-$PL/.venv/bin/python}
WEIGHTS=${CAR_WEIGHTS:-$REPO/third-party/rf-detr/rf-detr-seg-large.pt}; JOBS=${JOBS:-3}; NICE=${NICE:-10}
: ${CAMERA_HEIGHTS:?height of the camera above the ground in metres, or per camera "8979=1.805,6340=1.95"}
export MAX_RSS_MB=${MAX_RSS_MB:-5000}
# the steps run several processes side by side: one thread each
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for f in $SECTIONS $EDGES $IMAGE; do [ -f $f ] || { echo "missing: $f" >&2; exit 78; }; done
mkdir -p $OUT
say() { print -r -- "=== $(date '+%F %T') $*" | tee -a $OUT/cars.log; }
# step <name> <command...>: one heavy step under the watchdog; its last lines go to cars.log
step() {
  local name=$1 rc=0; shift
  say $name
  nice -n $NICE $PL/common/guarded_run.sh $OUT/run-$name "$@" || rc=$?
  tail -3 $OUT/run-$name/stdout.log | tee -a $OUT/cars.log
  (( rc == 0 )) || { say "$name failed (rc $rc; 99: watchdog), see $OUT/run-$name"; exit $rc; }
}

step select $PY $HERE/select_photos.py --sections $SECTIONS --edges $EDGES --camera-height $CAMERA_HEIGHTS \
  --timezone ${TIMEZONE:-Europe/Berlin} ${ORTHO_CRS:+--crs=$ORTHO_CRS} --out $OUT/photos.json
step detect $CARS_PY $HERE/detect_vehicles.py $OUT/photos.json --weights $WEIGHTS --device ${DEVICE:-mps}
step find $PY $HERE/find_cars.py $OUT/photos.json --image $IMAGE --out $OUT/run --jobs $JOBS
$PY $HERE/export_geojson.py $OUT/photos.json $OUT/run/cars.json $OUT/cars.geojson | tee -a $OUT/cars.log
TILESET=$OUT/${IMAGE:t:r}
TILED="$IMAGE $(stat -Lc '%s %Y' $IMAGE 2>/dev/null || stat -Lf '%z %m' $IMAGE)"
if [ ${TILES:-1} = 1 ] && ! { [ $TILESET-cars.pmtiles -nt $OUT/cars.geojson ] && [ "$(cat $OUT/tiled-image.txt 2>/dev/null)" = "$TILED" ]; }; then
  step tiles $PY $PL/5-export/survey_tiles.py --mosaics $IMAGE --finished --cars $OUT/cars.geojson --out $TILESET --jobs $JOBS
  print -r -- $TILED > $OUT/tiled-image.txt; fi
say "done: $OUT/cars.geojson"
