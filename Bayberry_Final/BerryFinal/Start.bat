@echo off
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\Desktop\Bayberry-LingBot\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Open the HTML file directly to view the results.
  pause
  exit /b 1
)
set "PYTHONDONTWRITEBYTECODE=1"
"%PY%" app.py
if errorlevel 1 pause
