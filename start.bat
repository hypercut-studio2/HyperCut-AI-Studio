@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\HyperCut.exe" (
  "runtime\HyperCut.exe" %*
  exit /b
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || exit /b 1
)
rem Install only when requirements.txt changed, so later starts work offline.
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || exit /b 1
  copy /y requirements.txt .venv\installed.txt >nul
)
".venv\Scripts\python.exe" launcher.py %*
