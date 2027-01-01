#!/bin/zsh
# Fetch the third-party software, weights and pictograms the pipeline needs into this folder.
# Usage: third-party/fetch.sh [max2sphere|weights|icons|vehicles ...]   (default: all but vehicles, which only the optional pipelines/cars needs)
# FETCH_DIR overrides the target folder. Files that exist are kept. See README.md for sources and licences.
case "${1:-}" in -h|--help) sed -n '2,4p' $0 | sed 's/^# //'; exit 0;; esac
set -euo pipefail
HERE=${0:A:h}; REPO=${HERE:h}; DIR=${FETCH_DIR:-$HERE}; mkdir -p $DIR; DIR=${DIR:A}
TMP=$(mktemp -d); trap 'rm -rf $TMP' EXIT
HF=https://huggingface.co
MAX2SPHERE_COMMIT=bb6524ab3f7199d279c2559c8d2b9efa569783d7

# get <url> <target> <sha256>: download next to the target, check, then move into place
get() {
  if [ -e $2 ]; then echo "kept    ${2#$DIR/}"; return; fi
  mkdir -p ${2:h}; curl -fL --retry 3 --silent --show-error -o $2.part $1
  if [ "$(shasum -a 256 $2.part | cut -d' ' -f1)" != $3 ]; then
    rm -f $2.part; echo "CHECKSUM MISMATCH: $1" >&2; return 1; fi
  mv $2.part $2; echo "fetched ${2#$DIR/}"
}

max2sphere() {
  local d=$DIR/max2sphere
  if [ -x $d/max2sphere ]; then echo "kept    max2sphere/max2sphere"; return; fi
  if [ -e $d ]; then echo "$d exists but holds no binary: remove it or build it by hand" >&2; return 1; fi
  git clone -q https://github.com/trek-view/max2sphere $TMP/max2sphere
  git -C $TMP/max2sphere checkout -q $MAX2SPHERE_COMMIT
  patch -s -p1 -d $TMP/max2sphere < $REPO/pipelines/1-ingest/max2sphere/max2-templates.patch
  # Apple Silicon with Homebrew jpeg-turbo; on other systems see the Makefiles of max2sphere
  make -C $TMP/max2sphere -f Makefile-MacM1 INCLUDES="-I/opt/homebrew/include" LFLAGS="-L/opt/homebrew/lib"
  rm -rf $TMP/max2sphere/.git; mv $TMP/max2sphere $d; echo "built   max2sphere/max2sphere"
}

weights() {
  local d=$DIR/panoramax-signs
  local gtsign=$HF/datasets/miriamcarnot/GTSIGN-220/resolve/e235536c26486a42858602b146df40520a75be59
  get $HF/Panoramax/classify_de_road_signs/resolve/5360aa6f4ef6c7b1998044b18d00b4d0b1a5a790/classify_de_road_signs.pt \
    $d/classify_de_road_signs.pt f8277a3790fd3357b3ca31a086c7dc9f365785c7fa44bfd3b5c68834555699c7
  get $gtsign/trained_models/vit_gtsign_all_classes/config.json $d/gtsign_vit/config.json 337bc73125ac92a27c68febba87669451d1277a765e82ecfed2b4a28f366495e
  get $gtsign/trained_models/vit_gtsign_all_classes/model.safetensors \
    $d/gtsign_vit/model.safetensors e84304a7bbb2a1677c9f4ff9e330262969f1d598da456c8dbe290489bb301bad
  get $gtsign/class_descriptions_and_stvo.csv $d/gtsign_classes.csv 1f0eae485d980dd40d8ec4561e6127e1f46fd579f0d4de17f33207bad72788a9
  # the detector of our runs (yolo11m) is not published; this is the published one
  if [ ! -e $d/yolo11m_panoramax.pt ]; then
    get $HF/Panoramax/detect_face_plate_sign/resolve/de311725ddae469c200cce0f86126fd4c043f24b/yolo11l_panoramax.pt \
      $d/yolo11l_panoramax.pt a3205e4a92b3acdaa883c02e09dba439c48f6c5bc8c89aff44da7c2e79f140e7
    echo "NOTE: run signs with SIGN_DETECTOR=yolo11l_panoramax.pt"
  fi
  [ -e $d/de_road_signs_mapping.csv ] || echo "MISSING: panoramax-signs/de_road_signs_mapping.csv is not published" >&2
}

# icons_from <repository> <commit> <folder in it>
icons_from() {
  local d=$DIR/sign-icons/$1
  if [ -d $d ]; then echo "kept    sign-icons/$1"; return; fi
  mkdir -p $TMP/$1
  curl -fsL --retry 3 https://codeload.github.com/osmberlin/$1/tar.gz/$2 | tar -xz -C $TMP/$1 --strip-components 1 "*/$3"
  mkdir -p ${d:h}; mv $TMP/$1/$3 $d; echo "fetched sign-icons/$1"
}

icons() {
  icons_from strassenraumkarte 83714f19d80a5d18578059687354656fe7c4b7f9 style/symbols/traffic_signs/DE
  icons_from osm-traffic-sign-tool fdacd310dcea7101def6b323006f970494c9e4a2 packages/internal_svgs/src/data-svgs/DE/svgs
}

# weights of the optional car layer (pipelines/cars), 145 MB, Apache 2.0
vehicles() {
  get https://storage.googleapis.com/rfdetr/rf-detr-seg-l-ft.pth $DIR/rf-detr/rf-detr-seg-large.pt \
    ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b
}

[ $# -gt 0 ] || set -- max2sphere weights icons
for part in "$@"; do
  case $part in max2sphere|weights|icons|vehicles) $part;; *) echo "unknown part: $part" >&2; exit 2;; esac
done
