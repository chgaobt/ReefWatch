@echo off
rem =====================================================================================
rem  ReefWatch detection server (CSG2 on TCP 5556) for the Unreal AUV simulator.
rem
rem  Runs runtime\reefwatch_runtime on the signed uv base interpreter with the CoralCapstone
rem  venv site-packages on PYTHONPATH (Smart App Control blocks the venv's own python.exe).
rem
rem  Defaults: 127.0.0.1:5556, the 7-class milestone model (R34-DAPPM), warm-up at the Unreal
rem  capture size 640x360, pad multiple 256, 4-colour HUD mask, health map from data\healthmap.
rem  Extra arguments are passed through, e.g.
rem      tools\start_server.bat --precision fp32
rem      tools\start_server.bat --map-log out\survey1 --log-json out\seg_server.jsonl
rem      tools\start_server.bat --ckpt D:\models\other.pt --warmup-res 640x360,1280x720
rem  Override the interpreter / packages with REEFWATCH_PYTHON / REEFWATCH_SITE_PACKAGES.
rem  Wait for "READY on 127.0.0.1:5556", then start the simulator. Ctrl+C stops the server.
rem =====================================================================================
setlocal
if not defined REEFWATCH_PYTHON set "REEFWATCH_PYTHON=C:\Users\nicho\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
if not defined REEFWATCH_SITE_PACKAGES set "REEFWATCH_SITE_PACKAGES=C:\Users\nicho\Projects\CoralCapstone\.venv\Lib\site-packages"
set "RUNTIME=%~dp0..\runtime"

if not exist "%REEFWATCH_PYTHON%" (
    echo [ERROR] interpreter not found: %REEFWATCH_PYTHON%
    exit /b 1
)
set "PYTHONPATH=%RUNTIME%;%REEFWATCH_SITE_PACKAGES%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
title ReefWatch detection server :5556

rem 640x480 / 640x640: the checkpoint-video clips (data\checkpoint_clips), sent at their own aspect
"%REEFWATCH_PYTHON%" -m reefwatch_runtime --port 5556 --warmup-res 640x360,640x480,640x640 --pad-multiple 256 --mask-classes 4 %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo [ERROR] server exited with code %RC%
endlocal & exit /b %RC%
