@echo off
rem Rebuild every result and run the tests (Windows).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3 -m venv .venv || python -m venv .venv
)
.venv\Scripts\python.exe -c "import sys; sys.exit('Python 3.12 or newer is needed. Install it, delete the .venv folder and try again.' if sys.version_info < (3, 12) else 0)" || exit /b 1
.venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check -r requirements.txt || exit /b 1
.venv\Scripts\python.exe run_pipeline.py || exit /b 1
.venv\Scripts\python.exe -m pytest -q
