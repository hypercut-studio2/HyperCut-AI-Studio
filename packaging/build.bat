@echo off
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install -r requirements-dev.txt || exit /b 1
powershell -NoProfile -File packaging\windows.ps1 || exit /b 1
if exist "%USERPROFILE%\AppData\Local\Android\Sdk\build-tools\35.0.0" powershell -NoProfile -File packaging\android.ps1 || exit /b 1
.venv\Scripts\python packaging\build.py --repository --source --windows --manifest || exit /b 1
.venv\Scripts\python packaging\verify.py
