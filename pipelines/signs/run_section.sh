#!/bin/zsh
# Traffic-sign layer of one scene or section: detection + classification, positions, overview.
# Usage: run_section.sh <section dir>
# The section holds ingest/frames/ and ingest/photos.csv, the COLMAP models under scene/colmap/run/sparse/<k>
# (TXT export in txt/; models without it are skipped, the render exports every model of >= 20 images) and,
# when present, aligned/shifts.json and aligned/mosaic_5cm.tif of align_models.py.
# Writes <section>/signs/: run/ (det/*.json, crops/), frames.txt, signs.geojson, review/overview.svg, signs.log.
# Resumable: frames with a det/*.json are skipped; positions and overview are recomputed every time (seconds).
# Environment: SIGNS_PYTHON (default pipelines/signs/.venv), PYTHON (pipelines/.venv), SIGN_WEIGHTS
# (default <workspace>/third-party/panoramax-signs), SIGN_ICONS (colon-separated pictogram folders, default
# every folder in <workspace>/third-party/sign-icons), NICE (default 10), MODELS (default sparse), DETECT_TRIES and
# DETECT_PAUSE (watchdog kills retried, default 4 tries, 60 s apart), SIGN_BATCH (views per detector call, default 2),
# watchdog limits as in common/guarded_run.sh (defaults here: MIN_FREE_GB 9, MAX_RSS_MB 5000, MAX_SWAP_GROWTH_MB 8000).
case "${1:-}" in -h|--help|"") sed -n '2,/^set /p' $0 | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;; esac
set -eu
HERE=${0:A:h}; PL=${HERE:h}; WS=${PL:h:h}
S=${1:A}; OUT=$S/signs
SIGNS_PY=${SIGNS_PYTHON:-$HERE/.venv/bin/python}; PY=${PYTHON:-$PL/.venv/bin/python}
WEIGHTS=${SIGN_WEIGHTS:-$WS/third-party/panoramax-signs}; NICE=${NICE:-10}; MODELS=${MODELS:-sparse}
DETECT_TRIES=${DETECT_TRIES:-4}; DETECT_PAUSE=${DETECT_PAUSE:-60}
# The swap limit of the watchdog counts the whole system: a COLMAP run of the chain next to this step tripped it
# at 3.5 GB while detection itself used under 1 GB. This step's own memory stays limited by MAX_RSS_MB.
export MIN_FREE_GB=${MIN_FREE_GB:-9} MAX_RSS_MB=${MAX_RSS_MB:-5000} MAX_SWAP_GROWTH_MB=${MAX_SWAP_GROWTH_MB:-8000}
if [ -n "${SIGN_ICONS:-}" ]; then icons=(${(s/:/)SIGN_ICONS}); else icons=($WS/third-party/sign-icons/*(/N)); fi
mkdir -p $OUT/review
say() { print -r -- "=== $(date '+%F %T') $*" | tee -a $OUT/signs.log; }

# frames of the models with a TXT export (the posed frames); sorted, unique
# models marked collapsed in models/gps_residual.json (D-141) are left out, here and in locate_signs.py
collapsed=()
[ -f $S/models/gps_residual.json ] && collapsed=($($PY -I -c 'import json,sys; print(*json.load(open(sys.argv[1])).get("collapsed", []))' $S/models/gps_residual.json))
for t in $S/scene/colmap/run/$MODELS/*/txt/images.txt(N); do
  (( ${collapsed[(Ie)${t:h:h:t}]} )) && continue
  awk 'NR>4 && NF>=10 && $1 ~ /^[0-9]+$/ {print $10}' $t
done | sort -u > $OUT/frames.txt
n=$(wc -l < $OUT/frames.txt | tr -d ' ')
(( n > 0 )) || { say "no posed frames in $S/scene/colmap/run/$MODELS/*/txt"; exit 1; }
done_n=$(ls $OUT/run/det 2>/dev/null | wc -l | tr -d ' ')
say "detect $n frames ($done_n done before), weights $WEIGHTS"
# A watchdog kill (rc 99, mostly available memory < MIN_AVAIL_MB while the models load) is retried: detection
# resumes where it stopped. Other errors stop at once.
try=1
while true; do
  rc=0
  nice -n $NICE $PL/common/guarded_run.sh $OUT/run-detect $SIGNS_PY -I $HERE/detect_classify.py \
    $WEIGHTS $S/ingest/frames $OUT/run $OUT/frames.txt || rc=$?
  (( rc == 0 )) && break
  if (( rc != 99 || try >= DETECT_TRIES )); then say "detection failed (rc $rc, try $try), see $OUT/run-detect"; exit 1; fi
  say "watchdog stop (try $try, $(ls $OUT/run/det | wc -l | tr -d ' ') frames done), retry in ${DETECT_PAUSE}s"
  sleep $DETECT_PAUSE; (( try++ ))
done
say "detect done: $(ls $OUT/run/det | wc -l | tr -d ' ') frames"

shifts=(); [ -f $S/aligned/shifts.json ] && shifts=(--shifts $S/aligned/shifts.json)
nice -n $NICE $PY -I $HERE/locate_signs.py --scene $S --run $OUT/run --weights $WEIGHTS --models $MODELS \
  $shifts --out $OUT/signs.geojson 2>&1 | tail -1 | tee -a $OUT/signs.log

if [ -f $S/aligned/mosaic_5cm.tif ]; then
  nice -n $NICE $PY -I $HERE/overview_map.py --mosaic $S/aligned/mosaic_5cm.tif --signs $OUT/signs.geojson \
    --run $OUT/run --out $OUT/review/overview.svg --icons $icons 2>&1 | tail -1 | tee -a $OUT/signs.log
fi
say "done $S"
