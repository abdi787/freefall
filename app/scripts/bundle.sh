#!/bin/sh
# Build Freefall.app and FixtureApp.app into app/build/.
#
#   scripts/bundle.sh                  release build, ad-hoc signature
#   FREEFALL_CONFIG=debug scripts/bundle.sh debug build (faster, smaller disk use)
#   FREEFALL_SIGN_ID="Developer ID Application: Name (TEAMID)" scripts/bundle.sh
#                                      Developer ID signature with hardened runtime
#                                      and a secure timestamp (ready to notarize)
#
# Notarization is a separate, manual step (xcrun notarytool); this script never
# uploads anything.
set -eu
cd "$(dirname "$0")/.."

CONFIG="${FREEFALL_CONFIG:-release}"
SIGN_ID="${FREEFALL_SIGN_ID:-}"
if [ -z "$SIGN_ID" ] && security find-identity -p codesigning 2>/dev/null | grep -q '"Freefall Dev"'; then
  SIGN_ID="Freefall Dev"
fi
OUT="build"

echo "==> swift build -c $CONFIG (FreefallApp, FixtureApp, freefall-client)"
swift build -c "$CONFIG" --product FreefallApp
swift build -c "$CONFIG" --product FixtureApp
swift build -c "$CONFIG" --product freefall-client
BIN="$(swift build -c "$CONFIG" --show-bin-path)"

sign_bin() {
  target="$1"; ents="${2:-}"
  if [ -n "$SIGN_ID" ]; then
    case "$SIGN_ID" in
      "Developer ID Application:"*)
        if [ -n "$ents" ]; then
          codesign --force --options runtime --timestamp --entitlements "$ents" --sign "$SIGN_ID" "$target"
        else
          codesign --force --options runtime --timestamp --sign "$SIGN_ID" "$target"
        fi
        ;;
      *)
        if [ -n "$ents" ]; then
          codesign --force --options runtime --entitlements "$ents" --sign "$SIGN_ID" "$target"
        else
          codesign --force --options runtime --sign "$SIGN_ID" "$target"
        fi
        ;;
    esac
  else
    if [ -n "$ents" ]; then
      codesign --force --options runtime --entitlements "$ents" --sign - "$target"
    else
      codesign --force --options runtime --sign - "$target"
    fi
  fi
}

make_app() {
  name="$1"; exe="$2"; plist="$3"; ents="$4"; icon="${5:-}"
  app="$OUT/$name.app"
  rm -rf "$app"
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cp "$BIN/$exe" "$app/Contents/MacOS/$name"
  cp "$plist" "$app/Contents/Info.plist"
  if [ -n "$icon" ] && [ -f "$icon" ]; then
    cp "$icon" "$app/Contents/Resources/$(basename "$icon")"
  fi
  printf 'APPL????' > "$app/Contents/PkgInfo"
  sign_bin "$app" "$ents"
  codesign --verify --strict "$app"
  echo "    built $app ($(codesign -dv "$app" 2>&1 | grep -E '^(Identifier|Signature)' | tr '\n' ' '))"
}

mkdir -p "$OUT"
if [ ! -f Resources/AppIcon.icns ] && [ -f scripts/make_icon.swift ]; then
  swift scripts/make_icon.swift Resources/AppIcon.icns
fi
make_app "Freefall" FreefallApp Resources/Freefall-Info.plist Resources/Freefall.entitlements Resources/AppIcon.icns
make_app "FixtureApp" FixtureApp Resources/FixtureApp-Info.plist Resources/FixtureApp.entitlements
# Headless client next to the apps, same signature.
cp "$BIN/freefall-client" "$OUT/freefall-client"
sign_bin "$OUT/freefall-client"

plutil -lint "$OUT/Freefall.app/Contents/Info.plist" "$OUT/FixtureApp.app/Contents/Info.plist" >/dev/null
echo "==> done: $OUT/Freefall.app $OUT/FixtureApp.app $OUT/freefall-client"
if [ -z "$SIGN_ID" ]; then
  echo "    ad-hoc signed; set FREEFALL_SIGN_ID to sign with a Developer ID (then notarize with xcrun notarytool)"
fi
