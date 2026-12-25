#!/bin/zsh
# One step of the section chain: photos of one street section -> aligned ground mosaic, car layer, traffic signs.
#
#   section_step.sh <config> <section id> <step>
#
# Steps, in order: ingest poses labels ground align signs archive. A finished step leaves <section>/<step>.done;
# a finished step is not repeated, an interrupted one continues where it stopped. supervise.py runs the steps of
# many sections and decides what may run side by side.
# <config> is a zsh file that sets: DS (dataset root, holds sections/<id>/), TABLE (csv: section_id, source_path,
# serial), SOURCE (root of source_path), ARCH (archive root), MASK (static helmet mask), CRS, and optionally
# CAMERA_HEIGHT, CAMERA_HEIGHTS (single cameras, e.g. 8979=1.805), WIDTH, GSD, RENDER_ARGS, DOP_ARGS, and
# REFERENCE: the orthophoto to align with, lgl (default, Baden-Württemberg), ign (France) or none (the mosaic stays at
# the accuracy of GPS); REFERENCE_OPTIONAL=1 goes on without it if it cannot be fetched. SKIP_STEPS (e.g. "signs archive")
# names steps that this dataset never runs; their tools and paths are not required then.
# Environment: THREADS (COLMAP), JOBS (ingest workers, render lanes), NICE.
# Exit codes: 0 done, 75 another process works on this section, 78 a tool or path is missing, 99 stopped by the
# watchdog, else the code of the failed command.
# A section is locked while a step or any process it started is alive. Only signs runs on an archived section: the other
# steps would write to, or delete from, the archive through the symlinks.
case "${1:-}" in -h|--help|"") sed -n '2,/^case /p' $0 | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;; esac
set -eu -o pipefail
CONFIG=${1:A}; SEC=$2; STEP=$3
HERE=${0:A:h}; PL=${HERE:h}; REPO=${PL:h}
CAMERA_HEIGHT=1.95; CAMERA_HEIGHTS=; REFERENCE=lgl; REFERENCE_OPTIONAL=0; SKIP_STEPS=; WIDTH=5376; GSD=0.05; RENDER_ARGS="--strip 10 --max-range 12 --wall-range 6 --samples 3"; DOP_ARGS="--margin 20 --max-pixels 200000000"
source $CONFIG
export ORTHO_CRS=$CRS
PY=$PL/.venv/bin/python; GLOBAL=$PL/3-poses/global/.venv/bin/python; SEG=$PL/2-masks/segment/.venv/bin/python; G=$PL/common/guarded_run.sh
THREADS=${THREADS:-3}; JOBS=${JOBS:-1}; NICE=${NICE:-10}; N=(nice -n $NICE)
W=$DS/sections/$SEC; FR=$W/ingest/frames; SC=$W/scene; RUN=$SC/colmap/run
need=($PY $SEG $GLOBAL $MASK $TABLE $SOURCE)
[[ " $SKIP_STEPS " = *" signs "* ]] || need+=($PL/signs/.venv/bin/python)
[[ " $SKIP_STEPS " = *" archive "* ]] || need+=($ARCH)
case $REFERENCE in lgl|ign) FETCH=$PL/evaluate/fetch_${REFERENCE}_$([ $REFERENCE = lgl ] && print dop || print ortho).py; need+=($FETCH);; none) ;; *) print "REFERENCE=$REFERENCE is not lgl, ign or none"; exit 78;; esac
miss=(); for x in $need; do [ -e $x ] || miss+=($x); done
for x in colmap exiftool sqlite3 rsync; do whence -p $x > /dev/null || miss+=($x); done
(( ${#miss} )) && { print -r -- "missing: $miss"; exit 78; }
mkdir -p $W
if [ "${SECTION_LOCKED:-}" != $W ]; then  # the lock belongs to an open file that every child inherits
  exec $PY -I -c '
import fcntl, os, sys
fd = os.open(sys.argv[1] + "/.lock", os.O_CREAT | os.O_RDWR)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    print("another process works on this section"); sys.exit(75)
os.set_inheritable(fd, True)
os.environ["SECTION_LOCKED"] = sys.argv[1]
os.execv(sys.argv[2], sys.argv[2:])' $W ${0:A} $CONFIG $SEC $STEP
fi
say() { print -r -- "=== $(date '+%F %T') $SEC $*" | tee -a $W/timings.log $DS/sections/chain.log; }
alert() { print -r -- "$(date '+%F %T') $SEC $*" >> $DS/sections/ALERT.txt; say "$*"; }
[ -f $W/$STEP.done ] && exit 0
if [ $STEP != signs ] && [ $STEP != archive ]; then
  for e in ingest scene models stage; do
    [ -L $W/$e ] && { say "$STEP refused: $e is archived (a symlink); copy the section back first"; exit 1; }
  done
fi
say "start $STEP (threads $THREADS, jobs $JOBS, nice $NICE)"

case $STEP in
ingest)
  $PY -I $HERE/stage_photos.py $SOURCE $TABLE $SEC $W/stage
  MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $W/run-ingest $PY $PL/1-ingest/ingest_360_photos.py $W/stage $W/ingest --width $WIDTH \
    --jobs $(( JOBS > 1 ? 4 : 2 )) --readers 3 ;;
poses)
  mkdir -p $RUN; cp $MASK $SC/colmap/helmet_mask.png
  # features only below 16 degrees above the horizon and outside the static mask
  $PY -c "import numpy as np,sys;from PIL import Image;m=np.asarray(Image.open(sys.argv[1]).convert('L')).copy();h=m.shape[0];m[:int(round(h/2*(1-16/90)))]=0;Image.fromarray(m).save(sys.argv[2])" $MASK $SC/colmap/feature_mask.png
  [ -f $RUN/.features_done ] || { MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $RUN/features colmap feature_extractor --database_path $RUN/database.db --image_path $FR \
    --ImageReader.camera_model EQUIRECTANGULAR --ImageReader.single_camera 1 --ImageReader.camera_mask_path $SC/colmap/feature_mask.png \
    --FeatureExtraction.use_gpu 0 --FeatureExtraction.num_threads $THREADS --FeatureExtraction.max_image_size 3200 --SiftExtraction.first_octave 0; touch $RUN/.features_done; }
  [ -f $RUN/.matches_done ] || { MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $RUN/matching colmap spatial_matcher --database_path $RUN/database.db --FeatureMatching.use_gpu 0 \
    --FeatureMatching.num_threads $THREADS --SpatialMatching.max_distance 45 --SpatialMatching.max_num_neighbors 60; touch $RUN/.matches_done; }
  # EXIF can give priors in two coordinate systems; keep the common one
  sqlite3 $RUN/database.db "delete from pose_priors where (select count(distinct coordinate_system) from pose_priors)=2 and coordinate_system=(select coordinate_system from pose_priors group by 1 order by count(*) asc limit 1);"
  [ -d $W/models ] && mv $W/models $W/models.before-$(date +%Y%m%d-%H%M%S)  # renders of an earlier reconstruction
  MAX_RSS_MB=6000 MIN_FREE_GB=8 $N $G $RUN/mapper $GLOBAL $PL/3-poses/global/global_poses.py $RUN/database.db $RUN/sparse --overwrite --threads $THREADS ;;
labels)
  # only frames that a usable model needs: 65 % of the photos in the first 21 sections
  $PY -I $HERE/usable_models.py $W > $W/usable-models.txt
  if [ -s $W/usable-models.txt ]; then
    MAX_RSS_MB=7000 MIN_FREE_GB=8 $N $G $W/run-seg $SEG $PL/2-masks/segment/segment_frames.py $FR $SC/labels --names-file $W/posed-frames.txt
    $N $SEG $PL/2-masks/segment/rig_zone_mask.py --labels $SC/labels --static-mask $SC/colmap/helmet_mask.png --frames $FR --out $SC/masks-rig > $W/run-seg/rig-mask.log
  fi ;;
ground)
  $PY -I $HERE/usable_models.py $W > $W/usable-models.txt
  failed=(); ok=0
  while read -r k n; do
    m=$RUN/sparse/$k; S=$W/models/m$k
    [ -f $S/ground/ground_twoband.tif ] && [ -f $S/ground/cars.geojson ] && { (( ok += 1 )); continue; }
    mkdir -p $S/colmap/run/sparse
    ln -sfn $m $S/colmap/run/sparse/0; ln -sf $SC/colmap/helmet_mask.png $S/colmap/helmet_mask.png
    render() { CAMERA_HEIGHTS=$CAMERA_HEIGHTS GPS_CACHE=$W/gps.json GSD=$GSD JOBS=$JOBS LABELS=$SC/labels RENDER_MASK_DIR=$SC/masks-rig RENDER_ARGS=$RENDER_ARGS \
      COREG=verified ROUNDS=$1 $N $PL/scene_ground.sh $S $FR $CAMERA_HEIGHT $S/ground < /dev/null >> $S/ground.log 2>&1; }
    # a watchdog stop (memory, disk) is not a property of the model: stop here and continue later
    rc=0; render 1 || rc=$?
    grep -q "rc=99" $S/ground/run-*/monitor.log 2>/dev/null && [ $rc != 0 ] && { grep -l "WATCHDOG KILL" $S/ground/run-*/monitor.log | while read -r f; do mv $f $f.killed; done; exit 99; }
    # small models can have no frame pairs for co-registration: render them without it
    if [ $rc != 0 ]; then say "model $k: co-registration failed, rendering without"; rm -f $S/ground/offsets.tmp.json; rc=0; render 0 || rc=$?; fi
    if [ $rc = 0 ]; then (( ok += 1 )); else failed+=($k); fi
  done < $W/usable-models.txt
  if (( ${#failed} )); then
    (( ok )) || exit 1
    alert "ground: models $failed could not be rendered, the section goes on with $ok others, see models/m*/ground.log"
  fi ;;
align)
  models=($W/models/m*/ground/ground_twoband.tif(N))
  if (( ${#models} )); then
    B=($($PY -c "
import rasterio,sys
bs=[rasterio.open(f).bounds for f in sys.argv[1:]]
print(min(b.left for b in bs),min(b.bottom for b in bs),max(b.right for b in bs),max(b.top for b in bs))" $models))
    mkdir -p $W/ref
    if [ $REFERENCE != none ] && [ ! -f $W/ref/dop20.tif ]; then
      if $PY $FETCH --crs $CRS --bbox $B[1] $B[2] $B[3] $B[4] ${=DOP_ARGS} --output $W/ref/dop20.part.tif; then mv $W/ref/dop20.part.tif $W/ref/dop20.tif
      elif [ $REFERENCE_OPTIONAL = 1 ]; then alert "align: no orthophoto, the mosaic stays at the accuracy of GPS"
      else exit 1; fi
    fi
    R=(); [ $REFERENCE != none ] && [ -f $W/ref/dop20.tif ] && R=(--reference $W/ref/dop20.tif --reference-field)
    GDAL_CACHEMAX=256 MAX_RSS_MB=6500 MIN_FREE_GB=8 $N $G $W/run-align $PY $PL/5-export/align_models.py --models ${models:h:h} $R --out $W/aligned \
      --method similarity
  else
    say "no usable model of 20 images or more"; print "no usable COLMAP model of 20 images or more" > $W/SKIPPED.txt
  fi ;;
signs)
  # sections of the older chain have no list of usable models; run_section.sh finds their models itself
  if [ -s $W/usable-models.txt ] || [ ! -e $W/usable-models.txt ]; then NICE=$NICE $PL/signs/run_section.sh $W >> $W/signs.chain.log 2>&1; fi ;;
archive)
  # aligned/, ref/, signs/, logs and markers stay local; the work folders move and leave symlinks
  ents=(); for e in ingest scene models stage run-ingest run-seg run-align; do
    [ -L $W/$e ] || { [ -e $W/$e ] || [ -e $W/$e.moved ]; } && ents+=($e); done
  (( ${#ents} )) && $HERE/archive.sh $DS $ARCH sections/$SEC $ents ;;
*) print "unknown step $STEP"; exit 2 ;;
esac
touch $W/$STEP.done; say "done $STEP"
