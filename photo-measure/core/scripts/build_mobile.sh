#!/bin/bash
# Build photo-measure-core for the phone shells.
#   ios:     dist/PhotoMeasureCore.xcframework (device arm64 + simulator arm64)
#   android: dist/android/arm64-v8a/libphoto_measure_core.a + include/
# Usage: scripts/build_mobile.sh [ios|android|all]
set -euo pipefail
cd "$(dirname "$0")/.."
which="${1:-all}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
dist=dist
mkdir -p "$dist"

if [[ "$which" == ios || "$which" == all ]]; then
  export IPHONEOS_DEPLOYMENT_TARGET=16.0
  for t in aarch64-apple-ios aarch64-apple-ios-sim; do
    cargo build --release --lib --target "$t"
  done
  rm -rf "$dist/PhotoMeasureCore.xcframework" "$dist/ios-headers"
  mkdir -p "$dist/ios-headers"
  cp include/photo_measure_core.h "$dist/ios-headers/"
  cat > "$dist/ios-headers/module.modulemap" <<'MAP'
module PhotoMeasureCore {
    header "photo_measure_core.h"
    export *
}
MAP
  xcodebuild -create-xcframework \
    -library "$CARGO_TARGET_DIR/aarch64-apple-ios/release/libphoto_measure_core.a" -headers "$dist/ios-headers" \
    -library "$CARGO_TARGET_DIR/aarch64-apple-ios-sim/release/libphoto_measure_core.a" -headers "$dist/ios-headers" \
    -output "$dist/PhotoMeasureCore.xcframework"
fi

if [[ "$which" == android || "$which" == all ]]; then
  # A static library needs no Android linker; the JNI shim is linked by the NDK (CMake).
  cargo build --release --lib --target aarch64-linux-android
  mkdir -p "$dist/android/arm64-v8a" "$dist/android/include"
  cp "$CARGO_TARGET_DIR/aarch64-linux-android/release/libphoto_measure_core.a" "$dist/android/arm64-v8a/"
  cp include/photo_measure_core.h "$dist/android/include/"
fi
ls -la "$dist"
