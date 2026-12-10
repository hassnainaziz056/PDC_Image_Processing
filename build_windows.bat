@echo off
REM ======================================================================
REM  Build the OpenMP engine on Windows with MinGW-w64 g++
REM  (MSYS2 UCRT64 recommended:  pacman -S mingw-w64-ucrt-x86_64-gcc)
REM
REM  Produces  build\imgproc.dll  (loaded by the GUI through ctypes)
REM            build\bench.exe    (command-line benchmark)
REM
REM  Static linking is used so the DLL does not need libgomp-1.dll,
REM  libstdc++-6.dll or libgcc_s_seh-1.dll at run time.
REM
REM  Usage:  build_windows.bat            (pauses at the end)
REM          build_windows.bat nopause    (used by run_windows.bat / CI)
REM ======================================================================
setlocal
cd /d "%~dp0"

where g++ >nul 2>nul
if errorlevel 1 (
    for %%D in ("C:\msys64\ucrt64\bin" "C:\msys64\mingw64\bin" "C:\mingw64\bin") do (
        if exist "%%~D\g++.exe" (
            echo g++ not on PATH - using %%~D
            set "PATH=%%~D;%PATH%"
            goto have_gpp
        )
    )
    echo.
    echo ERROR: g++ was not found.
    echo   Install MSYS2 from https://www.msys2.org/ and run in the UCRT64 shell:
    echo       pacman -S mingw-w64-ucrt-x86_64-gcc
    echo   then add C:\msys64\ucrt64\bin to your PATH.
    goto fail
)
:have_gpp

if not exist build mkdir build
set "FLAGS=-O3 -std=c++17 -fopenmp -ffp-contract=off -Wall -Wextra"

echo Compiling build\imgproc.dll ...
g++ %FLAGS% -shared engine\imgproc.cpp -o build\imgproc.dll -static -static-libgcc -static-libstdc++
if errorlevel 1 goto fail

echo Compiling build\bench.exe ...
g++ %FLAGS% engine\bench.cpp engine\imgproc.cpp -o build\bench.exe -static
if errorlevel 1 goto fail

echo.
echo Build OK: build\imgproc.dll and build\bench.exe
set "RC=0"
goto end

:fail
echo.
echo BUILD FAILED - make sure MinGW-w64 g++ with OpenMP is installed and on PATH.
set "RC=1"

:end
if /i not "%~1"=="nopause" pause
endlocal & exit /b %RC%
