@echo off
rem =====================================================================================
rem  One-command ReefWatch demo: detection server + simulator.
rem
rem    tools\run_demo.bat                   fly by hand (P starts the survey autopilot)
rem    tools\run_demo.bat autosurvey        fly the lawnmower survey unattended, quit when done,
rem                                         then stop the server; the health map is saved to
rem                                         out\survey_<date>_<time>\
rem    tools\run_demo.bat r18 [autosurvey]  use the lighter 4-class ResNet-18 instead of the
rem                                         7-class milestone model (smoother on a busy GPU)
rem  Anything after these words goes to the simulator, e.g.
rem    tools\run_demo.bat autosurvey -autosurveylimit=180      survey for 3 minutes only
rem
rem  1. starts tools\start_server.bat in its own window ("ReefWatch detection server"),
rem  2. waits until the server is READY (it writes out\server_ready.json),
rem  3. runs tools\run_sim.bat (standalone -game).
rem  Manual mode leaves the server running for another flight: Ctrl+C in its window stops it.
rem  Override the R18 checkpoint with REEFWATCH_R18_CKPT.
rem =====================================================================================
setlocal EnableExtensions
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
if not defined REEFWATCH_R18_CKPT set "REEFWATCH_R18_CKPT=C:\Users\nicho\Projects\CoralUnreal\artifacts_v2\models\seg_fpn_resnet18_v2data_v1_s0.pt"

set "AUTO="
set "SRVARGS="
:parse
if /i "%~1"=="autosurvey" (
    set "AUTO=1"
    shift
    goto parse
)
if /i "%~1"=="r18" (
    set "SRVARGS=--ckpt "%REEFWATCH_R18_CKPT%" --pad-multiple 32"
    shift
    goto parse
)
rem Everything else goes to the simulator verbatim. Taken from %* rather than %1 %2 ...,
rem because cmd splits "-autosurveylimit=180" at the "=" when it is read through %1.
set "SIMARGS= %* "
set "SIMARGS=%SIMARGS: autosurvey = %"
set "SIMARGS=%SIMARGS: r18 = %"
set "SIMARGS=%SIMARGS: autosurvey = %"

tasklist /FI "IMAGENAME eq UnrealEditor.exe" 2>nul | find /I "UnrealEditor.exe" >nul
if not errorlevel 1 (
    echo [run_demo] an UnrealEditor.exe is already running - close it first ^(8 GB GPU^).
    exit /b 3
)

if not exist "%ROOT%\out" mkdir "%ROOT%\out"
set "READY=%ROOT%\out\server_ready.json"
if exist "%READY%" (
    echo [run_demo] %READY% exists: a server may already be running. Stop it, or delete the file.
    exit /b 3
)

set "MAPARGS="
if defined AUTO (
    for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%T"
    call set "SURVEY=%ROOT%\out\survey_%%STAMP%%"
    call set "MAPARGS=--map-log "%%SURVEY%%" --log-json "%%SURVEY%%\seg_server.jsonl""
)

echo [run_demo] starting the detection server %SRVARGS%
start "ReefWatch detection server" cmd /c ""%ROOT%\tools\start_server.bat" --ready-file "%READY%" %MAPARGS% %SRVARGS% || pause"

set /a WAITED=0
:waitready
if exist "%READY%" goto ready
if %WAITED% GEQ 240 (
    echo [run_demo] the server did not become READY in 240 s - see its window.
    exit /b 4
)
rem (ping, not timeout: timeout refuses to run when stdin is redirected)
ping -n 2 127.0.0.1 >nul
set /a WAITED+=1
goto waitready
:ready
echo [run_demo] server READY after %WAITED% s

if defined AUTO (
    echo [run_demo] simulator: unattended survey, map -^> %SURVEY%
    rem -rwoutdir: the simulator writes its own run outputs (checkpoints.json) next to the map
    call "%ROOT%\tools\run_sim.bat" -autosurvey -autosurveyquit -rwoutdir="%SURVEY%" %SIMARGS%
    echo [run_demo] simulator closed - stopping the server ^(it saves the map^)
    del "%READY%" >nul 2>&1
    echo [run_demo] survey outputs: %SURVEY%
) else (
    call "%ROOT%\tools\run_sim.bat" %SIMARGS%
    echo [run_demo] simulator closed. The server is still running in its window ^(Ctrl+C stops it^).
)
endlocal
exit /b 0
