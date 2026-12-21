@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\installed" (
    "%PY%" -m pip install -r requirements.txt || goto fail
    echo ready > ".venv\installed"
)
"%PY%" -u start_lsl.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
