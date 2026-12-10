@echo off
REM Start Parallel Image Processing Studio on Windows.
REM Builds the engine and installs Python packages on first run if needed.
setlocal
cd /d "%~dp0"

REM Prefer the project's .venv, but only if it actually runs (a venv copied from
REM another PC points at a Python that doesn't exist here).
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" "%PY%" -c "" >nul 2>nul && goto have_py
set "PY=python"
where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH. Install Python 3.9+ from https://www.python.org/
    pause
    exit /b 1
)
:have_py

"%PY%" -c "import numpy, PIL, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo Installing Python dependencies from requirements.txt ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install the Python dependencies.
        pause
        exit /b 1
    )
)

if not exist "build\imgproc.dll" (
    echo Engine not built yet - building it now ...
    call build_windows.bat nopause
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

"%PY%" gui\app.py
if errorlevel 1 pause
endlocal
