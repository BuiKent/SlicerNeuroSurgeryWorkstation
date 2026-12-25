@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
rem Installs Slicer extensions for the brain-tumor workstation, then PyTorch.
rem Usage:
rem   cai_extension.bat          (core: 12 required extensions, default)
rem   cai_extension.bat --full   (full: ~45 neurosurgical/research extensions)

set "PROFILE=core"
if /I "%~1"=="--full" set "PROFILE=full"
if /I "%~1"=="full" set "PROFILE=full"
set "SLICER_INSTALL_PROFILE=%PROFILE%"

call :find_slicer
if not defined FOUND_SLICER (
    echo [LOI / ERROR] Khong tim thay 3D Slicer / 3D Slicer not found.
    echo   Dat bien SLICER_EXE tro toi Slicer.exe hoac cai tu https://download.slicer.org
    echo   Set SLICER_EXE to Slicer.exe or install 3D Slicer from https://download.slicer.org
    pause
    exit /b 1
)

set "SCRIPT=%~dp0cai_dat\install_extensions.py"
echo [Slicer] "!FOUND_SLICER!"
echo [Profile] %PROFILE%  (dung / use: cai_extension.bat --full cho goi day du / for all ~45 extensions)
echo.
echo [1/2] Dang cai extension / Installing extensions (headless)...
"!FOUND_SLICER!" --no-splash --no-main-window --python-script "%SCRIPT%"
echo [2/2] Dang cai PyTorch / Installing PyTorch...
"!FOUND_SLICER!" --no-splash --no-main-window --python-script "%SCRIPT%"

echo.
echo Xong / Done. Nhat ky / Logs: %USERPROFILE%\SlicerBrainTumor3D_out\logs\
pause
exit /b 0

:find_slicer
set "FOUND_SLICER="
if defined SLICER_EXE if exist "%SLICER_EXE%" (
    set "FOUND_SLICER=%SLICER_EXE%"
    exit /b 0
)
for /f "delims=" %%D in ('dir /b /ad /o-n "%LOCALAPPDATA%\slicer.org\3D Slicer*" 2^>nul') do (
    if not defined FOUND_SLICER if exist "%LOCALAPPDATA%\slicer.org\%%D\Slicer.exe" (
        set "FOUND_SLICER=%LOCALAPPDATA%\slicer.org\%%D\Slicer.exe"
    )
)
if not defined FOUND_SLICER (
    for /f "delims=" %%D in ('dir /b /ad /o-n "%ProgramFiles%\Slicer*" 2^>nul') do (
        if not defined FOUND_SLICER if exist "%ProgramFiles%\%%D\Slicer.exe" (
            set "FOUND_SLICER=%ProgramFiles%\%%D\Slicer.exe"
        )
    )
)
exit /b 0
