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
# For a video in place of a photo series the config also sets:
#   VIDEO           a GoPro .360 file; the section is that video (no TABLE and SOURCE then), SPACING metres between frames (1.5)
#   POSES           global (default) or mapper, COLMAP's pose_prior_mapper; on 2026-12-25 the global solver bent a stretch of
#                   160 frames, 2 m apart, by 40 m in height (Obernai), the mapper did not
#   GPS_HEIGHT_SD   mapper: expected error of the GPS height in metres (200, that is, heights not used)
#   COREG, ROUNDS   co-registration, see scene_ground.sh (verified, 1)
#   SKY_FROM_LABELS 1: segment all frames before the poses step and leave out matches in the sky (0). Clouds gave 66 % of the matches
#                   of a video under a cloudy sky (Obernai), 4 to 6 % in photo series
#   RIG_ARGS        options of rig_zone_mask.py, e.g. "--rim-px 30" with a passenger behind the camera
#   PLATES          1: licence plates found in the photos are left out of the ground image (0)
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
VIDEO=; SPACING=1.5; COREG=verified; ROUNDS=1; PLATES=0; SKY_FROM_LABELS=0; RIG_ARGS=; POSES=global; GPS_HEIGHT_SD=200; TABLE=; SOURCE=
source $CONFIG
export ORTHO_CRS=$CRS
PY=$PL/.venv/bin/python; GLOBAL=$PL/3-poses/global/.venv/bin/python; SEG=$PL/2-masks/segment/.venv/bin/python; G=$PL/common/guarded_run.sh
THREADS=${THREADS:-3}; JOBS=${JOBS:-1}; NICE=${NICE:-10}; N=(nice -n $NICE)
W=$DS/sections/$SEC; FR=$W/ingest/frames; SC=$W/scene; RUN=$SC/colmap/run
need=($PY $SEG $GLOBAL $MASK)
if [ -z "$VIDEO" ]; then need+=(${TABLE:-TABLE} ${SOURCE:-SOURCE}); elif [ $STEP = ingest ]; then need+=($VIDEO); fi
[ $PLATES = 1 ] && need+=($PL/2-masks/anonymise/.venv/bin/python)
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
segment() { MAX_RSS_MB=7000 MIN_FREE_GB=8 $N $G $W/run-seg $SEG $PL/2-masks/segment/segment_frames.py $FR $SC/labels "$@"; }  # labelled frames are skipped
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
  if [ -n "$VIDEO" ]; then
    MAX_RSS_MB=8000 MIN_FREE_GB=8 $N $G $W/run-ingest $PY $PL/1-ingest/ingest_360_video.py $VIDEO $W/ingest --width $WIDTH --spacing $SPACING
  else
    $PY -I $HERE/stage_photos.py $SOURCE $TABLE $SEC $W/stage
    MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $W/run-ingest $PY $PL/1-ingest/ingest_360_photos.py $W/stage $W/ingest --width $WIDTH \
      --jobs $(( JOBS > 1 ? 4 : 2 )) --readers 3
  fi ;;
poses)
  mkdir -p $RUN; cp $MASK $SC/colmap/helmet_mask.png
  # features only below 16 degrees above the horizon and outside the static mask
  $PY -c "import numpy as np,sys;from PIL import Image;m=np.asarray(Image.open(sys.argv[1]).convert('L')).copy();h=m.shape[0];m[:int(round(h/2*(1-16/90)))]=0;Image.fromarray(m).save(sys.argv[2])" $MASK $SC/colmap/feature_mask.png
  [ -f $RUN/.features_done ] || { MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $RUN/features colmap feature_extractor --database_path $RUN/database.db --image_path $FR \
    --ImageReader.camera_model EQUIRECTANGULAR --ImageReader.single_camera 1 --ImageReader.camera_mask_path $SC/colmap/feature_mask.png \
    --FeatureExtraction.use_gpu 0 --FeatureExtraction.num_threads $THREADS --FeatureExtraction.max_image_size 3200 --SiftExtraction.first_octave 0; touch $RUN/.features_done; }
  # a fixed seed: the same photos give the same poses (R-299)
  [ -f $RUN/.matches_done ] || { MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $RUN/matching colmap spatial_matcher --database_path $RUN/database.db --FeatureMatching.use_gpu 0 \
    --FeatureMatching.num_threads $THREADS --TwoViewGeometry.random_seed 0 --SpatialMatching.max_distance 45 --SpatialMatching.max_num_neighbors 60; touch $RUN/.matches_done; }
  # EXIF can give priors in two coordinate systems; keep the common one
  sqlite3 $RUN/database.db "delete from pose_priors where (select count(distinct coordinate_system) from pose_priors)=2 and coordinate_system=(select coordinate_system from pose_priors group by 1 order by count(*) asc limit 1);"
  [ -d $W/models ] && mv $W/models $W/models.before-$(date +%Y%m%d-%H%M%S)  # renders of an earlier reconstruction
  DB=$RUN/database.db
  if [ $SKY_FROM_LABELS = 1 ]; then
    segment
    DB=$RUN/database-without-sky.db
    [ $RUN/.sky_done -nt $RUN/database.db ] || { $PY $PL/3-poses/drop_sky_matches.py $RUN/database.db $SC/labels $DB | tee $RUN/without-sky.json
      MAX_RSS_MB=5000 MIN_FREE_GB=8 $N $G $RUN/verify colmap geometric_verifier --database_path $DB --num_threads $THREADS --TwoViewGeometry.random_seed 0; touch $RUN/.sky_done; }
  fi
  if [ $POSES = mapper ]; then
    rm -rf $RUN/sparse; mkdir -p $RUN/sparse
    MAX_RSS_MB=6000 MIN_FREE_GB=8 $N $G $RUN/mapper colmap pose_prior_mapper --database_path $DB --image_path $FR --output_path $RUN/sparse \
      --Mapper.num_threads $THREADS --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 \
      --overwrite_priors_covariance 1 --prior_position_std_x 1 --prior_position_std_y 1 --prior_position_std_z $GPS_HEIGHT_SD
    # heights that hold the model also make its z axis vertical; the renderer then does not level it by the plane of the cameras
    if (( GPS_HEIGHT_SD <= 1 )); then for m in $RUN/sparse/<->(N); do print -r -- "{\"crs\": \"$CRS\", \"from\": \"GPS heights, sd $GPS_HEIGHT_SD m\"}" > $m/z_up.json; done; fi
  else
    MAX_RSS_MB=6000 MIN_FREE_GB=8 $N $G $RUN/mapper $GLOBAL $PL/3-poses/global/global_poses.py $DB $RUN/sparse --overwrite --threads $THREADS
  fi ;;
labels)
  # only frames that a usable model needs: 65 % of the photos in the first 21 sections
  $PY -I $HERE/usable_models.py $W > $W/usable-models.txt
  if [ -s $W/usable-models.txt ]; then
    segment --names-file $W/posed-frames.txt
    $N $SEG $PL/2-masks/segment/rig_zone_mask.py --labels $SC/labels --static-mask $SC/colmap/helmet_mask.png --frames $FR --out $SC/masks-rig ${=RIG_ARGS} > $W/run-seg/rig-mask.log
    if [ $PLATES = 1 ]; then
      MAX_RSS_MB=4000 MIN_FREE_GB=8 $N $G $W/run-plates $PL/2-masks/anonymise/.venv/bin/python $PL/2-masks/anonymise/plate_masks.py $FR $SC/masks-plates \
        --names-file $W/posed-frames.txt --base-masks $SC/masks-rig --static-mask $SC/colmap/helmet_mask.png --jobs $JOBS
    fi
  fi ;;
ground)
  $PY -I $HERE/usable_models.py $W > $W/usable-models.txt
  failed=(); ok=0; RMASKS=$SC/masks-rig; [ $PLATES = 1 ] && RMASKS=$SC/masks-plates
  # a frame without its mask would be rendered with the helmet mask only, plates included
  if [ $PLATES = 1 ]; then while read -r f; do [ -f $RMASKS/$f.png ] || { say "ground refused: no plate mask for $f, repeat labels"; exit 1; }; done < $W/posed-frames.txt; fi
  while read -r k n; do
    m=$RUN/sparse/$k; S=$W/models/m$k
    # what was rendered before PLATES was switched on may show plates
    [ $PLATES = 1 ] && [ -d $S/ground ] && [ ! -f $S/ground/.plates-masked ] && mv $S/ground $S/ground.before-plates-$(date +%Y%m%d-%H%M%S)
    [ -f $S/ground/ground_twoband.tif ] && [ -f $S/ground/cars.geojson ] && { (( ok += 1 )); continue; }
    mkdir -p $S/colmap/run/sparse $S/ground; [ $PLATES = 1 ] && touch $S/ground/.plates-masked
    ln -sfn $m $S/colmap/run/sparse/0; ln -sf $SC/colmap/helmet_mask.png $S/colmap/helmet_mask.png
    render() { CAMERA_HEIGHTS=$CAMERA_HEIGHTS GPS_CACHE=$W/gps.json GSD=$GSD JOBS=$JOBS LABELS=$SC/labels RENDER_MASK_DIR=$RMASKS RENDER_ARGS=$RENDER_ARGS \
      COREG=$COREG ROUNDS=$1 $N $PL/scene_ground.sh $S $FR $CAMERA_HEIGHT $S/ground < /dev/null >> $S/ground.log 2>&1; }
    # a watchdog stop (memory, disk) is not a property of the model: stop here and continue later
    rc=0; render $ROUNDS || rc=$?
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
  [ -f $W/dead_lens.json ] || $N $PY -I $PL/common/dead_lens.py $FR --out $W/dead_lens.json   # photos that are blind on one side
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
