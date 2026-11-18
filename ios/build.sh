#!/bin/bash
# Generate the Xcode project (XcodeGen) and build for the iOS Simulator (no signing). For a device:
#   open ios/InspectionStation.xcodeproj, pick your team under Signing & Capabilities, choose your iPhone, press Run.
set -euo pipefail
cd "$(dirname "$0")"
./sync_web.sh
python3 - <<'PY'
from PIL import Image, ImageDraw
n = 1024; s = n / 512; im = Image.new("RGB", (n, n), "#16130f"); d = ImageDraw.Draw(im)
d.rounded_rectangle([112*s, 112*s, 400*s, 400*s], radius=int(48*s), outline="#E8A33D", width=int(28*s))
d.line([(196*s, 262*s), (240*s, 306*s), (324*s, 210*s)], fill="#4FA98A", width=int(34*s), joint="curve")
im.save("Assets.xcassets/AppIcon.appiconset/icon-1024.png")
PY
cat > Assets.xcassets/Contents.json <<'J'
{ "info": { "author": "xcode", "version": 1 } }
J
cat > Assets.xcassets/AppIcon.appiconset/Contents.json <<'J'
{ "images": [ { "filename": "icon-1024.png", "idiom": "universal", "platform": "ios", "size": "1024x1024" } ], "info": { "author": "xcode", "version": 1 } }
J
xcodegen generate --quiet
xcodebuild -project InspectionStation.xcodeproj -scheme InspectionStation -configuration Debug -sdk iphonesimulator \
  -derivedDataPath build CODE_SIGNING_ALLOWED=NO build -quiet
echo "built: $(pwd)/build/Build/Products/Debug-iphonesimulator/InspectionStation.app"
