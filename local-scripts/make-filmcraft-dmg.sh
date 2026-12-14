#!/usr/bin/env bash
# Package your custom FilmCraft (transcription, faster hardware encoding, everything we've added)
# into a drag-to-Applications DMG, using the same window layout as FilmCraft's official DMG.
#
#   bash ~/filmcraft/local-scripts/make-filmcraft-dmg.sh
#
# Result: ~/filmcraft/dist/FilmCraft-<version>-custom-<arch>.dmg
# Ad-hoc signed (no Apple developer certificate), so on another Mac the first launch needs
# right-click > Open (or System Settings > Privacy & Security > Open Anyway).
set -euo pipefail

SRC="${FILMCRAFT_DIR:-$HOME/filmcraft}"
[[ -f "$SRC/Cargo.toml" ]] || { echo "error: no FilmCraft source at $SRC" >&2; exit 1; }
cd "$SRC"

ARCH="$(uname -m)"   # arm64 on Apple Silicon
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
SHORT_VERSION="${VERSION%%-*}"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIST="$SRC/dist"
DMG="$DIST/FilmCraft-$VERSION-custom-$ARCH.dmg"
mkdir -p "$DIST"

echo "==> building FilmCraft with transcription (quick if it's already built)"
export MACOSX_DEPLOYMENT_TARGET=11.0
cargo build --release -p filmcraft -p filmcraft-cli --features whisper

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
B="$WORK/stage/FilmCraft.app"
mkdir -p "$B/Contents/MacOS" "$B/Contents/Resources"

echo "==> assembling FilmCraft.app ($VERSION, $SHA)"
cp target/release/filmcraft "$B/Contents/MacOS/FilmCraft-bin"
# Same small launcher as your /Applications copy: if the Claude connection is set up on that Mac
# it opens FilmCraft's control port; otherwise FilmCraft just starts normally.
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
codesign --force --sign - --timestamp=none "$B/Contents/MacOS/FilmCraft-bin"
codesign --force --sign - --timestamp=none "$B"
codesign --verify --strict --verbose=1 "$B"

echo "==> building $DMG"
STAGE="$WORK/stage"
ln -s /Applications "$STAGE/Applications"
mkdir -p "$STAGE/.background"
cp packaging/macos/dmg/background.tiff "$STAGE/.background/background.tiff"
cp packaging/macos/dmg/dmg-layout.DS_Store "$STAGE/.DS_Store"
rm -f "$DMG"
hdiutil makehybrid -hfs -hfs-volume-name "FilmCraft" -hfs-openfolder "$STAGE" -o "$WORK/raw.dmg" "$STAGE" >/dev/null
hdiutil convert "$WORK/raw.dmg" -format UDZO -imagekey zlib-level=9 -o "$DMG" >/dev/null
codesign --force --sign - --timestamp=none "$DMG"

echo "==> done"
ls -lh "$DMG"
open -R "$DMG"
