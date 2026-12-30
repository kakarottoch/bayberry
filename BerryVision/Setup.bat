@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto fail
echo Ready for archived features. To enable photos, run SetupVision.bat.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 and the network connection.
pause
exit /b 1
