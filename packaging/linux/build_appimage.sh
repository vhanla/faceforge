#!/usr/bin/env bash
# Build a portable AppImage:
#   dist/faceforge-<version>-x86_64.AppImage
#
# linuxdeploy copies the linked OpenCV/FFmpeg/GStreamer libraries into the
# AppDir and appimagetool packs it. The custom AppRun keeps the working
# directory in a per-user data folder so the default "models" path is
# writable. Video decoding still needs the host's GStreamer plugins.
#
#   packaging/linux/build_appimage.sh <version>
set -euo pipefail

VERSION="${1:?usage: build_appimage.sh <version>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST="${DIST:-$ROOT/dist}"
TOOLS="${TOOLS:-$ROOT/.cache/appimage-tools}"
ARCH="x86_64"

if [[ ! -x "$ROOT/build-native/faceforge-gui" ]]; then
  echo "error: build-native/faceforge-gui is missing; build the GUI first." >&2
  exit 1
fi

mkdir -p "$TOOLS" "$DIST"

fetch_tool() {
  local name="$1"
  local url="$2"
  local out="$TOOLS/$name"
  if [[ ! -x "$out" ]]; then
    echo "==> fetching $name"
    curl -L --fail --retry 3 -o "$out" "$url"
    chmod +x "$out"
  fi
}
fetch_tool linuxdeploy \
  "https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage"
fetch_tool appimagetool \
  "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"

# AppImages need FUSE to self-mount; extract and run instead so CI works in
# containers without it.
export APPIMAGE_EXTRACT_AND_RUN=1

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
APPDIR="$WORK/AppDir"
mkdir -p "$APPDIR/usr/bin" \
         "$APPDIR/usr/lib" \
         "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/metainfo"

install -m 0755 "$ROOT/build-native/faceforge-gui" "$APPDIR/usr/bin/faceforge-gui"
install -m 0644 "$ROOT/build/libfaceforge.so" "$APPDIR/usr/lib/libfaceforge.so"
install -m 0644 "$ROOT"/third_party/onnxruntime/lib/libonnxruntime.so* "$APPDIR/usr/lib/"
install -m 0644 "$ROOT/packaging/icons/faceforge.png" \
  "$APPDIR/usr/share/icons/hicolor/256x256/apps/faceforge.png"
# AppStream metadata; appimagetool warns when it is absent.
install -m 0644 "$ROOT/packaging/linux/io.github.vhanla.faceforge.appdata.xml" \
  "$APPDIR/usr/share/metainfo/io.github.vhanla.faceforge.appdata.xml"
# The AppImage ships its own launch wrapper, so the desktop entry points at
# the real binary rather than the .deb launcher.
sed 's/^Exec=.*/Exec=faceforge-gui/' \
  "$ROOT/packaging/linux/io.github.vhanla.faceforge.desktop" \
  > "$APPDIR/usr/share/applications/io.github.vhanla.faceforge.desktop"

export LD_LIBRARY_PATH="$APPDIR/usr/lib:$ROOT/third_party/onnxruntime/lib:${LD_LIBRARY_PATH:-}"

"$TOOLS/linuxdeploy" \
  --appdir "$APPDIR" \
  --executable "$APPDIR/usr/bin/faceforge-gui" \
  --desktop-file "$APPDIR/usr/share/applications/io.github.vhanla.faceforge.desktop" \
  --icon-file "$APPDIR/usr/share/icons/hicolor/256x256/apps/faceforge.png"

# linuxdeploy leaves AppRun as a symlink to the main executable. Remove it
# before writing, otherwise `cat >` follows the link and overwrites the real
# binary with this wrapper script (which recurses and dies with E2BIG).
rm -f "$APPDIR/AppRun"
cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
HERE="${APPDIR:-$(dirname "$(readlink -f "$0")")}"
# Do not export LD_LIBRARY_PATH here: the executable and every bundled
# library carry an $ORIGIN rpath. Leaking the AppDir libs into child
# processes (zenity/kdialog for the file dialogs) breaks them against
# the host libraries.
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/faceforge"
mkdir -p "$DATA" 2>/dev/null || true
cd "$DATA" 2>/dev/null || cd "$HOME"
exec "$HERE/usr/bin/faceforge-gui" "$@"
APPRUN
chmod +x "$APPDIR/AppRun"

# linuxdeploy merges the build rpath that CMake put on the core (an absolute
# path to third_party/onnxruntime plus empty entries, which resolve to the
# current directory) with $ORIGIN. The bundled libraries live next to the
# core, so replace it with $ORIGIN alone; the other two package scripts do
# the same to the core before shipping it.
patchelf --set-rpath '$ORIGIN' "$APPDIR/usr/lib/libfaceforge.so"

# Guard against regressing to the symlink-clobber bug above: the executable
# must still be an ELF binary, not the wrapper script.
if ! file "$APPDIR/usr/bin/faceforge-gui" | grep -q ELF; then
  echo "error: usr/bin/faceforge-gui is not an ELF binary (AppRun write clobbered it)" >&2
  exit 1
fi

ARCH="$ARCH" "$TOOLS/appimagetool" "$APPDIR" "$DIST/faceforge-${VERSION}-${ARCH}.AppImage"
echo "==> $DIST/faceforge-${VERSION}-${ARCH}.AppImage"
