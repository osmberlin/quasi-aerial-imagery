#!/bin/zsh
# Move work folders of a dataset to an archive disk and leave a symlink in their place. Paths keep working, only slower.
#
#   archive.sh <dataset root> <archive root> <folder below the root> <entry> [<entry> ...]
#
# For each entry: rsync, compare names and sizes of every file (a dry-run rsync must list nothing), then remove the
# local copy and put a symlink there. An interrupted move continues on the next call. Log: <dataset root>/archive.log.
set -eu
DS=${1:A}; ARCH=$2; REL=$3; shift 3
[ -d "$ARCH" ] || { echo "archive not mounted: $ARCH"; exit 1; }
for e in "$@"; do
  L=$DS/$REL/$e; T="$ARCH/$REL/$e"
  if [ -d $L.moved ] && [ ! -e $L ] && [ ! -L $L ]; then ln -s "$T" $L; fi  # stopped between the rename and the link
  if [ -L $L ]; then echo "$REL/$e is already a symlink"; [ -d $L.moved ] && rm -rf $L.moved; continue; fi
  [ -d $L ] || { echo "$REL/$e is not a folder"; exit 1; }
  size=$(du -sh $L | cut -f1); mkdir -p "$T"
  rsync -rlt --exclude='._*' --exclude='.DS_Store' $L/ "$T/"
  diffs=$(rsync -rltn --size-only --exclude='._*' --exclude='.DS_Store' -i $L/ "$T/" | grep -v '^\.' || true)
  [ -z "$diffs" ] || { echo "check failed for $REL/$e, kept local:"; print -r -- "$diffs" | head; exit 1; }
  mv $L $L.moved
  ln -s "$T" $L
  rm -rf $L.moved
  line="$(date '+%F %T') $REL/$e ($size) -> archive: $T"
  print -r -- "$line" | tee -a $DS/archive.log >> $DS/$REL/ARCHIVED.txt
done
