@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_CMD="
where python >nul 2>&1 && set "PY_CMD=python"
if not defined PY_CMD (
    where py >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" (
        set "PY_CMD="%LOCALAPPDATA%\Programs\Python\Python314\python.exe""
    )
)

if not defined PY_CMD (
    echo [ERROR] Python 3.10+ ne nayden. Ustanovite Python s python.org i otmette "Add Python to PATH".
    pause
    exit /b 1
)

echo Ustanovka legkih zavisimostey dlya rezhima "Tolko kesh (0%% GPU)"...
%PY_CMD% -m pip install -r requirements_cache_only.txt
if errorlevel 1 (
    echo [ERROR] Oshibka ustanovki zavisimostey.
    pause
    exit /b 1
)
echo Gotovo! Teper mozhno zapuskat run_poe2_voiceover.bat
pause
