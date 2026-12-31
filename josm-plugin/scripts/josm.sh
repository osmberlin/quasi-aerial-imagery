#!/bin/bash
# A JOSM of its own in Docker, with the built plugin and nothing else. It does not touch the JOSM of this computer.
#   scripts/josm.sh start [folder to show as /data]           then open http://localhost:6080/vnc.html
#   scripts/josm.sh screenshot <name>                         into .josm-test/shots
#   scripts/josm.sh stop
# JOSM_VERSION=19613 takes another version than the current stable one.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=josm-pmtiles-imagery-test
TEST="$PWD/.josm-test"
# JOSM asks for them at the start
EXPORTS="--add-exports=java.base/sun.security.action=ALL-UNNAMED --add-exports=java.desktop/com.sun.imageio.plugins.jpeg=ALL-UNNAMED --add-exports=java.desktop/com.sun.imageio.spi=ALL-UNNAMED"

case "${1:-}" in
start)
  JAR="josm-${JOSM_VERSION:-tested}.jar"
  [ -f pmtiles-imagery.jar ] || { echo "Build first: scripts/gradle.sh build" >&2; exit 1; }
  mkdir -p "$TEST/bin" "$TEST/profile/plugins" "$TEST/shots"
  if [ ! -f "$TEST/bin/$JAR" ]; then
    URL="https://josm.openstreetmap.de/josm-tested.jar"
    [ -z "${JOSM_VERSION:-}" ] || URL="https://josm.openstreetmap.de/download/josm-snapshot-$JOSM_VERSION.jar"
    curl -fL -o "$TEST/bin/$JAR.part" "$URL" && mv "$TEST/bin/$JAR.part" "$TEST/bin/$JAR"
  fi
  cp pmtiles-imagery.jar "$TEST/profile/plugins/"
  [ -f "$TEST/profile/preferences.xml" ] || cp docker/preferences.xml "$TEST/profile/"
  docker build -q -t josm-pmtiles-test docker >/dev/null
  DATA=()
  [ -z "${2:-}" ] || DATA=(-v "$(cd "$(dirname "$2")" && pwd)/$(basename "$2"):/data:ro")
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --rm --name "$NAME" \
    --label owner.session="${CLAUDE_CODE_HOST_SESSION_ID:-${CLAUDE_CODE_SESSION_ID:-unknown}}" \
    --label owner.purpose="try josm-pmtiles-imagery in JOSM" \
    -p 127.0.0.1:6080:6080 -v "$TEST/bin":/josm:ro -v "$TEST/profile":/profile -v "$TEST/shots":/shots \
    ${DATA[@]+"${DATA[@]}"} josm-pmtiles-test >/dev/null
  sleep 3
  docker exec -d -e DISPLAY=:1 "$NAME" bash -c \
    "java -Xmx2g $EXPORTS -Djosm.home=/profile -jar /josm/$JAR --geometry=1440x880+0+0 > /profile/log.txt 2>&1"
  echo "JOSM starts: http://localhost:6080/vnc.html?autoconnect=1  Log: .josm-test/profile/log.txt"
  ;;
screenshot)
  docker exec -e DISPLAY=:1 "$NAME" import -window root "/shots/${2:?name}.png"
  echo ".josm-test/shots/$2.png"
  ;;
stop)
  docker rm -f "$NAME" >/dev/null
  ;;
*)
  sed -n '2,6p' "$0"
  exit 1
  ;;
esac
