@echo off
setlocal
cd /d "%~dp0"
set "ISAAC_PY=D:\IssacSim\Lab300\.venv\Scripts\python.exe"
if not exist "%ISAAC_PY%" (
    echo Missing Isaac Lab 3.0.0 environment at %ISAAC_PY%
    pause
    exit /b 1
)
"%ISAAC_PY%" -u "scripts\formwork_scene.py" --layout B %*
if errorlevel 1 (
    pause
    exit /b 1
)
