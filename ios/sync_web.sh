#!/bin/bash
# Copy the web app into the iOS bundle folder (run before building; build.sh does this for you).
set -euo pipefail
cd "$(dirname "$0")"
rsync -a --delete --exclude tests --exclude package.json --exclude sw.js --exclude download --exclude README.md ../mobile/ www/
