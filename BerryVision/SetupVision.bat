@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  python -m venv .venv || goto fail
)
"%PY%" -m pip install -r vision-requirements.txt || goto fail
"%PY%" -m pip install --no-deps "https://github.com/robbyant/lingbot-vision/archive/refs/heads/main.zip" || goto fail
"%PY%" get_weights.py || goto fail
echo Ready. Run Start.bat.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 and the network connection.
pause
exit /b 1
