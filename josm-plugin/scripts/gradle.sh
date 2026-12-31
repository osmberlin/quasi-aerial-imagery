#!/bin/bash
# Runs Gradle in Docker, so no Java is needed on this computer: scripts/gradle.sh build
set -euo pipefail
cd "$(dirname "$0")/.."
VOLUME=josm-pmtiles-imagery-gradle
docker volume inspect "$VOLUME" >/dev/null 2>&1 || docker volume create \
  --label owner.session="${CLAUDE_CODE_HOST_SESSION_ID:-${CLAUDE_CODE_SESSION_ID:-unknown}}" \
  --label owner.purpose="Gradle downloads of josm-pmtiles-imagery" "$VOLUME" >/dev/null
exec docker run --rm --name "josm-pmtiles-imagery-gradle-$$" \
  --label owner.session="${CLAUDE_CODE_HOST_SESSION_ID:-${CLAUDE_CODE_SESSION_ID:-unknown}}" \
  --label owner.purpose="build josm-pmtiles-imagery" \
  -v "$PWD":/project -w /project -e GRADLE_USER_HOME=/gradle -v "$VOLUME":/gradle \
  gradle:8.14-jdk21 gradle --no-daemon "$@"
