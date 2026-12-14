@echo off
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
    echo [ERROR] Python 3.10+ not found.
    pause
    exit /b 1
)

%PY_CMD% precache_poe2_f5.py --duty-cycle 0.50 --max-temp 68 %*
if errorlevel 1 pause
