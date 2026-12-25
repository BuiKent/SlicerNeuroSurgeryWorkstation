@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
rem Builds the Vietnamese translation for 3D Slicer core UI and installs it (needs LanguagePacks).

call :find_slicer
if not defined FOUND_SLICER (
    echo [LOI / ERROR] Khong tim thay 3D Slicer / 3D Slicer not found.
    echo   Dat bien SLICER_EXE tro toi Slicer.exe hoac cai tu https://download.slicer.org
    pause
    exit /b 1
)

for %%I in ("!FOUND_SLICER!") do set "SLICER_DIR=%%~dpI"
set "PY=!SLICER_DIR!bin\PythonSlicer.exe"
if not exist "!PY!" (
    echo [LOI / ERROR] Khong tim thay PythonSlicer.exe tai "!PY!"
    pause
    exit /b 1
)

echo [Slicer] "!FOUND_SLICER!"
echo [1/2] Dung tep Slicer_vi.ts tu cac ban dich / Building Slicer_vi.ts...
"!PY!" "%~dp0viet_hoa\viet_hoa.py" build
if errorlevel 1 (
    echo [LOI / ERROR] Co ban dich sai placeholder, xem thong bao phia tren.
    pause
    exit /b 1
)

echo [2/2] Cai ban dich vao Slicer va chuyen sang tieng Viet / Installing Vietnamese UI...
"!FOUND_SLICER!" --no-splash --no-main-window --python-script "%~dp0cai_dat\install_vietnamese.py"
echo.
echo Xong / Done. Ket qua / Result: %USERPROFILE%\SlicerBrainTumor3D_out\logs\cai_tieng_viet_ketqua.json
echo Mo lai 3D Slicer de thay giao dien tieng Viet / Restart 3D Slicer to apply.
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
