#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  "${PYTHON:-python3.12}" -m venv .venv
fi
# Install only when requirements.txt changed, so later starts work offline.
if ! cmp -s requirements.txt .venv/installed.txt; then
  .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
exec .venv/bin/python launcher.py "$@"
