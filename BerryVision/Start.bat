@echo off
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
 echo Please run Setup.bat or put BerryVision inside Bayberry-LingBot.
 pause
 exit /b 1
)
"%PY%" server.py
if errorlevel 1 pause
