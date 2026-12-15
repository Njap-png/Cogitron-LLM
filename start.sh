#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"
if [ -x ".venv/bin/python" ]; then
  exec ".venv/bin/python" -m cogitron "$@"
fi
exec python -m cogitron "$@"
