#!/bin/bash
set -e
cd -- "$(dirname -- "$0")"
if command -v node >/dev/null 2>&1; then
  open "http://127.0.0.1:8080/" >/dev/null 2>&1 || true
  exec node scripts/serve.mjs
fi
if command -v python3 >/dev/null 2>&1; then
  open "http://127.0.0.1:8080/" >/dev/null 2>&1 || true
  exec python3 -m http.server 8080 --bind 127.0.0.1 --directory web
fi
printf '%s\n' 'Install Node.js or Python 3, then run this launcher again. You can also open web/index.html directly for the browser interface.'
read -r -p 'Press Return to close.' unused_reply
