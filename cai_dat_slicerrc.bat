@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
rem Installs slicerrc.py as %USERPROFILE%\.slicerrc.py and records where this workstation lives.
set "SRC=%~dp0slicerrc.py"
set "DST=%USERPROFILE%\.slicerrc.py"
set "MARKER=%USERPROFILE%\.slicer_tram3d_dir"

if not exist "%SRC%" (
    echo [LOI / ERROR] Khong tim thay / Not found: "%SRC%"
    pause
    exit /b 1
)

if exist "%DST%" (
    copy /Y "%DST%" "%DST%.bak" >nul
    echo [OK] Da sao luu file cu / Old file backed up: "%DST%.bak"
)

copy /Y "%SRC%" "%DST%" >nul
if errorlevel 1 (
    echo [LOI / ERROR] Khong sao chep duoc / Could not copy to "%DST%"
    pause
    exit /b 1
)

<nul set /p "=%~dp0" > "%MARKER%"
if errorlevel 1 (
    echo [LOI / ERROR] Khong ghi duoc / Could not write "%MARKER%"
    pause
    exit /b 1
)

echo [OK] Da cai dat / Installed "%DST%"
echo      Thu muc tram / Workstation folder: %~dp0
echo.

call :find_slicer
if defined FOUND_SLICER (
    echo [OK] Da thay 3D Slicer / Found 3D Slicer:
    echo      "!FOUND_SLICER!"
    echo      Mo lai 3D Slicer de ap dung / Restart 3D Slicer to apply.
) else (
    echo [CANH BAO / WARNING] Chua thay 3D Slicer / 3D Slicer not found.
    echo      Cai 3D Slicer (5.8+) tu https://download.slicer.org truoc,
    echo      hoac dat bien moi truong SLICER_EXE tro toi Slicer.exe.
    echo      Install 3D Slicer (5.8+) from https://download.slicer.org first,
    echo      or set SLICER_EXE to your Slicer.exe path.
)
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
