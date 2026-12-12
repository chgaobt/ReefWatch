@echo off
rem =====================================================================================
rem  ReefWatch - the game (what the desktop shortcut runs).
rem
rem  1. starts the detection server (tools\start_server.bat: milestone R34-DAPPM on the PC GPU)
rem     in its own minimised window, with session recording on:
rem         out\sessions\<date_time>\recording.csgrec   every frame Unreal sends (board replay)
rem         out\sessions\<date_time>\pc\frames\         every PC mask + minimap (board --log-frames format)
rem         out\sessions\<date_time>\pc\map\            the health map, saved on disconnect / exit
rem  2. waits until the server is READY,
rem  3. starts the simulator fullscreen on the start screen (Start / Auto Survey load the reef),
rem  4. when the game exits, stops the server, which flushes the recording and saves the map.
rem
rem    tools\play.bat                 fullscreen
rem    tools\play.bat windowed        a 1600x900 window instead
rem    tools\play.bat fullres         fullscreen with the 3D view at full resolution (default 75 percent:
rem                                   the laptop GPU also runs the model; the HUD stays sharp and
rem                                   the 640x360 model camera is not affected)
rem    tools\play.bat r18             the lighter 4-class ResNet-18 model
rem  Anything else is passed to the simulator. Replay a session on the board and compare:
rem    python board\tools\replay_stream.py out\sessions\<date_time>\recording.csgrec --host <board>
rem    python board\tools\make_compare_video.py out\sessions\<date_time> <board output folder>
rem =====================================================================================
setlocal EnableExtensions
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
if "%UE_ROOT%"=="" set "UE_ROOT=C:\Program Files\Epic Games\UE_5.8"
if not defined REEFWATCH_R18_CKPT set "REEFWATCH_R18_CKPT=C:\Users\nicho\Projects\CoralUnreal\artifacts_v2\models\seg_fpn_resnet18_v2data_v1_s0.pt"
set "PROJ=%ROOT%\unreal\ReefWatchSim\ReefWatchSim.uproject"
rem the start screen runs in the engine's empty Entry map, so the reef loads only on Start
set "MENUMAP=/Engine/Maps/Entry?game=/Script/ReefWatchSim.ReefWatchMenuGameMode"
set "FINDSTR=%SystemRoot%\System32\findstr.exe"
set "READY=%ROOT%\out\play_server_ready.json"
title ReefWatch launcher

set "WINARGS=-fullscreen"
set RENDER="-ExecCmds=r.ScreenPercentage 75"
set "SRVARGS="
:parse
if /i "%~1"=="windowed" (
    set "WINARGS=-windowed -ResX=1600 -ResY=900"
    set "RENDER="
    shift
    goto parse
)
if /i "%~1"=="fullres" (
    set "RENDER="
    shift
    goto parse
)
if /i "%~1"=="r18" (
    set "SRVARGS=--ckpt "%REEFWATCH_R18_CKPT%" --pad-multiple 32"
    shift
    goto parse
)
rem the rest goes to the simulator verbatim (from %*, so "-x=1" is not split at the "=")
set "SIMARGS= %* "
set "SIMARGS=%SIMARGS: windowed = %"
set "SIMARGS=%SIMARGS: r18 = %"
set "SIMARGS=%SIMARGS: fullres = %"

if not exist "%ROOT%\unreal\ReefWatchSim\Binaries\Win64\UnrealEditor-ReefWatchSim.dll" (
    echo [play] the simulator is not built - run tools\build_unreal.bat first.
    goto fail
)
tasklist /FI "IMAGENAME eq UnrealEditor.exe" 2>nul | "%FINDSTR%" /I "UnrealEditor.exe" >nul
if not errorlevel 1 (
    echo [play] Unreal is already running - close it first ^(the 8 GB GPU holds the reef only once^).
    goto fail
)
if not exist "%ROOT%\out\sessions" mkdir "%ROOT%\out\sessions"
if exist "%READY%" (
    echo [play] a server from an earlier launch is still up - stopping it
    del "%READY%" >nul 2>&1
    ping -n 4 127.0.0.1 >nul
)

for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%T"
set "SESSION=%ROOT%\out\sessions\%STAMP%"

echo [play] starting the detection server (session -^> %SESSION%)
start "ReefWatch detection server" /min cmd /c ""%ROOT%\tools\start_server.bat" --ready-file "%READY%" --record "%SESSION%" --log-json "%SESSION%\pc\seg_server.jsonl" %SRVARGS% || pause"

set /a WAITED=0
:waitready
if exist "%READY%" goto ready
if %WAITED% GEQ 240 (
    echo [play] the detection server did not become READY in 240 s - see its window.
    goto fail
)
rem (ping, not timeout: timeout refuses to run when stdin is redirected)
ping -n 2 127.0.0.1 >nul
set /a WAITED+=1
goto waitready
:ready
echo [play] server READY after %WAITED% s - starting the game

"%UE_ROOT%\Engine\Binaries\Win64\UnrealEditor.exe" "%PROJ%" "%MENUMAP%" -game %WINARGS% %RENDER% %SIMARGS%

echo [play] game closed - stopping the server (it finishes the recording and saves the map)
powershell -NoProfile -Command "$f='%READY%'; $p=$null; try { $p=(Get-Content $f -Raw | ConvertFrom-Json).pid } catch {}; Remove-Item $f -ErrorAction SilentlyContinue; if ($p) { Wait-Process -Id $p -Timeout 90 -ErrorAction SilentlyContinue }"
if exist "%SESSION%\recording.csgrec" (
    echo [play] session saved: %SESSION%
) else (
    rem nothing was played (quit at the start screen): no session to keep
    if exist "%SESSION%" rmdir /s /q "%SESSION%"
    echo [play] nothing was recorded.
)
ping -n 4 127.0.0.1 >nul
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
