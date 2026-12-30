@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe bayberry_app\app.py --device auto --host 0.0.0.0 %*
pause
