#!/usr/bin/env sh
# Rebuild every result and run the tests (macOS / Linux).
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
.venv/bin/python run_pipeline.py
.venv/bin/python -m pytest -q
