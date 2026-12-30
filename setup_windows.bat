@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || exit /b 1
if /I "%~1"=="gpu" (
  "%PY%" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
) else (
  "%PY%" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu || exit /b 1
)
"%PY%" -m pip install -r requirements.txt || exit /b 1
"%PY%" -m pip install --no-deps "https://github.com/robbyant/lingbot-vision/archive/refs/heads/main.zip" || exit /b 1
"%PY%" src\get_weights.py || exit /b 1
"%PY%" bayberry_app\app.py --self-test --device cpu || exit /b 1
echo Setup finished. Start with run_windows.bat.
