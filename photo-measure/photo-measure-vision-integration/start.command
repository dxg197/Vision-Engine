#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python -m photo_measure_vision serve
fi
exec python3 -m photo_measure_vision serve
