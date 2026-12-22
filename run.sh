#!/usr/bin/env sh
# Rebuild every result and run the tests (macOS / Linux).
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -c "import sys; sys.exit('Python 3.12 or newer is needed. Install it, delete the .venv folder and try again.' if sys.version_info < (3, 12) else 0)"
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
.venv/bin/python run_pipeline.py
.venv/bin/python -m pytest -q
