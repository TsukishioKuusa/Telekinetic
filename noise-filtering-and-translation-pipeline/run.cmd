@echo off
rem Usage: run.cmd live ^| calibrate ^| session --condition C ^| compare
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    py -3 -m venv .venv || python -m venv .venv || goto fail
)
if not exist ".venv\installed" (
    "%PY%" -m pip install --no-cache-dir -r requirements.txt || goto fail
    echo ready > ".venv\installed"
)
"%PY%" -u -m telekinetic %*
if errorlevel 1 goto fail
exit /b 0
:fail
exit /b 1