#!/bin/bash
# Archive Photo Measure under the company team and export it for App Store Connect.
#   scripts/testflight.sh            archive + export a signed .ipa locally (no upload)
#   scripts/testflight.sh --upload   archive + upload the build to App Store Connect / TestFlight
# Needs: ASC_ISSUER_ID (App Store Connect > Users and Access > Integrations > App Store Connect API).
# Optional: ASC_KEY_ID (default YP9VJ6S69Y), ASC_KEY_PATH, BUILD_NUMBER (default: UTC timestamp).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ASC_ISSUER_ID:?Set ASC_ISSUER_ID to the App Store Connect API issuer ID}"
KEY_ID="${ASC_KEY_ID:-YP9VJ6S69Y}"
KEY_PATH="${ASC_KEY_PATH:-$HOME/.appstoreconnect/private_keys/AuthKey_${KEY_ID}.p8}"
BUILD_NUMBER="${BUILD_NUMBER:-$(date -u +%Y%m%d%H%M)}"
OUT="${OUT_DIR:-build/testflight}"
AUTH=(-allowProvisioningUpdates -authenticationKeyPath "$KEY_PATH" -authenticationKeyID "$KEY_ID" -authenticationKeyIssuerID "$ASC_ISSUER_ID")

DEST=export
[ "${1:-}" = "--upload" ] && DEST=upload
mkdir -p "$OUT"
sed "s#<string>export</string>#<string>$DEST</string>#" scripts/ExportOptions.plist > "$OUT/ExportOptions.plist"

xcodegen generate -q
xcodebuild -project PhotoMeasure.xcodeproj -scheme PhotoMeasure -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$OUT/PhotoMeasure.xcarchive" \
  DEVELOPMENT_TEAM=VR3PD8F7Y5 CURRENT_PROJECT_VERSION="$BUILD_NUMBER" "${AUTH[@]}" archive
xcodebuild -exportArchive -archivePath "$OUT/PhotoMeasure.xcarchive" \
  -exportOptionsPlist "$OUT/ExportOptions.plist" -exportPath "$OUT/export" "${AUTH[@]}"
echo "Done: build $BUILD_NUMBER ($DEST). Output in $OUT"
