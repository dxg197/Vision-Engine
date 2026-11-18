#!/bin/bash
# Builds dist/InspectionStation.apk with only the Android SDK and a JDK 17 (no Gradle, no third-party libraries).
#   ANDROID_HOME (default ~/Library/Android/sdk), JAVA_HOME (default Homebrew openjdk@17)
# Signing: KEYSTORE/KS_PASS/KEY_ALIAS for a release key; otherwise a local test key is generated in android/.keys/.
set -euo pipefail
cd "$(dirname "$0")"
SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}
BT=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)
PLATFORM=$(ls -d "$SDK"/platforms/android-36* | sort -V | head -1)/android.jar
export JAVA_HOME=${JAVA_HOME:-/opt/homebrew/opt/openjdk@17}
export PATH="$JAVA_HOME/bin:$PATH"
OUT=build; rm -rf "$OUT"; mkdir -p "$OUT"/{res,classes,dex,apk/assets/www} ../dist

# 1. web app -> assets/www (tests, dev files and the PWA service worker are not shipped)
rsync -a --exclude tests --exclude package.json --exclude sw.js --exclude download --exclude README.md ../mobile/ "$OUT/apk/assets/www/"

# 2. launcher icons from the web app icon
python3 - "$OUT" <<'PY'
import sys, os
from PIL import Image
src = Image.open("../mobile/icon-512.png").convert("RGBA")
for d, n in {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}.items():
    p = f"res/mipmap-{d}"; os.makedirs(p, exist_ok=True); src.resize((n, n), Image.LANCZOS).save(f"{p}/ic_launcher.png")
PY

# 3. resources, manifest, code
"$BT/aapt2" compile --dir res -o "$OUT/res.zip"
"$BT/aapt2" link -o "$OUT/base.apk" -I "$PLATFORM" --manifest AndroidManifest.xml -R "$OUT/res.zip" --auto-add-overlay -0 wasm -0 onnx
javac --release 11 -classpath "$PLATFORM" -Xlint:-options -d "$OUT/classes" $(find src -name '*.java')
"$BT/d8" --release --min-api 29 --lib "$PLATFORM" --output "$OUT/dex" $(find "$OUT/classes" -name '*.class')

# 4. assemble, align, sign
cp "$OUT/base.apk" "$OUT/unsigned.apk"
(cd "$OUT/dex" && zip -q ../unsigned.apk classes.dex)
(cd "$OUT/apk" && zip -q -r -0 ../unsigned.apk assets -i '*.wasm' '*.onnx' && zip -q -r ../unsigned.apk assets -x '*.wasm' '*.onnx')
"$BT/zipalign" -f -p 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"
if [ -z "${KEYSTORE:-}" ]; then
  KEYSTORE=.keys/test.jks; KS_PASS=${KS_PASS:-station-test}; KEY_ALIAS=station
  if [ ! -f "$KEYSTORE" ]; then mkdir -p .keys; keytool -genkeypair -keystore "$KEYSTORE" -storepass "$KS_PASS" -keypass "$KS_PASS" -alias station \
      -keyalg RSA -keysize 3072 -validity 3650 -dname "CN=Inspection Station test key, O=Generative Geniuses" >/dev/null 2>&1; fi
fi
"$BT/apksigner" sign --ks "$KEYSTORE" --ks-pass "pass:$KS_PASS" --ks-key-alias "$KEY_ALIAS" --out ../dist/InspectionStation.apk "$OUT/aligned.apk"
"$BT/apksigner" verify --print-certs ../dist/InspectionStation.apk | head -3
ls -la ../dist/InspectionStation.apk
shasum -a 256 ../dist/InspectionStation.apk
