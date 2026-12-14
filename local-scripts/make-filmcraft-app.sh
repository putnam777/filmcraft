#!/usr/bin/env bash
# Put FilmCraft (with transcription) in /Applications so it opens like any other app.
# Uses the same bundle layout as FilmCraft's own packaging/macos/package.sh.
# Run again whenever you update FilmCraft:  bash ~/filmcraft/local-scripts/make-filmcraft-app.sh
set -euo pipefail

SRC="${FILMCRAFT_DIR:-$HOME/filmcraft}"
APP="/Applications/FilmCraft.app"

[[ -f "$SRC/Cargo.toml" ]] || { echo "error: no FilmCraft source at $SRC" >&2; exit 1; }
cd "$SRC"

echo "==> building FilmCraft with transcription (quick if it's already built)"
cargo build --release -p filmcraft -p filmcraft-cli --features whisper

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
SHORT_VERSION="${VERSION%%-*}"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

echo "==> making $APP (version $VERSION)"
WORK="$(mktemp -d)"
B="$WORK/FilmCraft.app"
mkdir -p "$B/Contents/MacOS" "$B/Contents/Resources"
# The app's executable is a small launcher: when the Claude connection is set up (a token in
# ~/Library/Application Support/FilmCraft/control-token, made by setup-filmcraft-for-claude.sh)
# it opens FilmCraft's control port for Claude; otherwise it just starts FilmCraft.
cp target/release/filmcraft "$B/Contents/MacOS/FilmCraft-bin"
cat >"$B/Contents/MacOS/FilmCraft" <<'LAUNCHER'
#!/bin/sh
DIR="$(cd "$(dirname "$0")" && pwd)"
TOKEN_FILE="$HOME/Library/Application Support/FilmCraft/control-token"
if [ -r "$TOKEN_FILE" ]; then
  FILMCRAFT_CONTROL_TOKEN="$(cat "$TOKEN_FILE")"
  export FILMCRAFT_CONTROL_TOKEN
  exec "$DIR/FilmCraft-bin" --control 9886 "$@"
fi
exec "$DIR/FilmCraft-bin" "$@"
LAUNCHER
chmod +x "$B/Contents/MacOS/FilmCraft"
cp assets/app-icon/filmcraft.icns "$B/Contents/Resources/FilmCraft.icns"
cp NOTICE "$B/Contents/Resources/" 2>/dev/null || true
sed -e "s/@VERSION@/$VERSION/g" -e "s/@SHORT_VERSION@/$SHORT_VERSION/g" -e "s/@BUILD_SHA@/$SHA/g" \
  packaging/macos/Info.plist.in >"$B/Contents/Info.plist"
plutil -lint "$B/Contents/Info.plist" >/dev/null
printf 'APPL????' >"$B/Contents/PkgInfo"
codesign --force --sign - "$B/Contents/MacOS/FilmCraft-bin"
codesign --force --sign - "$B"

if [[ -d "$APP" ]]; then
  osascript -e 'tell application "FilmCraft" to quit' >/dev/null 2>&1 || true
  rm -rf "$APP"
fi
ditto "$B" "$APP"
rm -rf "$WORK"
# Refresh Launchpad/Spotlight and the .fcproj file association.
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP" >/dev/null 2>&1 || true

echo "==> done: FilmCraft is in Applications. Open it from Launchpad, Spotlight or the Dock."
