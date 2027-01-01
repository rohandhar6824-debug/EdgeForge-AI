@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "ENV_DIR=%TEMP%\qv-w8-%RANDOM%-%RANDOM%"
if exist "%ENV_DIR%" exit /b 1
py -3.12 -m venv "%ENV_DIR%" || exit /b 1
set "PY=%ENV_DIR%\Scripts\python.exe"
"%PY%" -m pip install --only-binary=:all: -r requirements.txt || goto failed
"%PY%" -B -m unittest test_w8 || goto failed
"%PY%" -B probe.py windows-kernel.json || goto failed
"%PY%" -B benchmark.py windows-ort.json || goto failed
echo Results are in windows-kernel.json and windows-ort.json.
rmdir /s /q "%ENV_DIR%"
exit /b 0
:failed
echo Verification failed. Do not report a speedup from a partial run.
rmdir /s /q "%ENV_DIR%"
exit /b 1
