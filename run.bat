@echo off
rem Rebuild every result and run the tests (Windows).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3 -m venv .venv || python -m venv .venv
)
.venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check -r requirements.txt || exit /b 1
.venv\Scripts\python.exe run_pipeline.py || exit /b 1
.venv\Scripts\python.exe -m pytest -q
