@echo off
setlocal
cd /d "%~dp0"
set "ISAAC_PY=D:\IssacSim\env_isaaclab\Scripts\python.exe"
if not exist "%ISAAC_PY%" (
    echo Isaac Sim Python not found. Open scenes\TM20S.usd from Isaac Sim.
    pause
    exit /b 1
)
"%ISAAC_PY%" "scripts\scene.py"
if errorlevel 1 pause
