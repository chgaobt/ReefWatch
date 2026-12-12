@echo off
rem =====================================================================================
rem  Board receiver ON THE PC, for rehearsing the KV260 setup without the board.
rem
rem  Runs board\reefwatch_board (one-way CSG2 on 0.0.0.0:5556, status port 5557) on the signed
rem  uv interpreter with the CoralCapstone site-packages (Smart App Control blocks the venv
rem  launcher). Default backend: torch with the milestone model, i.e. what the PC can do in
rem  place of the DPU. Extra arguments are passed through, e.g.
rem      tools\run_board_local.bat --backend none                 pipe test, no model
rem      tools\run_board_local.bat --emulate-dpu                  board int8 pre/post around torch
rem      tools\run_board_local.bat --out out\board_rehearsal --exit-on-disconnect
rem  Then, in another console:
rem      tools\run_sim.bat -sendonly -segserver=127.0.0.1
rem      (or) python board\tools\stream_frames.py --host 127.0.0.1
rem      python board\tools\viewer.py --host 127.0.0.1
rem  Ctrl+C stops it; the health map is saved to board\out\board_<date>_<time>\ unless --out.
rem =====================================================================================
setlocal
if not defined REEFWATCH_PYTHON set "REEFWATCH_PYTHON=C:\Users\nicho\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
if not defined REEFWATCH_SITE_PACKAGES set "REEFWATCH_SITE_PACKAGES=C:\Users\nicho\Projects\CoralCapstone\.venv\Lib\site-packages"
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"

if not exist "%REEFWATCH_PYTHON%" (
    echo [ERROR] interpreter not found: %REEFWATCH_PYTHON%
    exit /b 1
)
set "PYTHONPATH=%ROOT%\board;%ROOT%\runtime;%REEFWATCH_SITE_PACKAGES%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
title ReefWatch board receiver (PC rehearsal) :5556

"%REEFWATCH_PYTHON%" -m reefwatch_board --backend torch %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo [ERROR] board receiver exited with code %RC%
endlocal & exit /b %RC%
