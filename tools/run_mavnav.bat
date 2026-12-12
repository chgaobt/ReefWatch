@echo off
rem The board's MAVLink control process (reefwatch_control, ReefWatch repo board/docs/CONTROL.md)
rem flies the AUV. Start it first (on the KV260, or on this PC for a test), then:
rem
rem   tools\run_mavnav.bat                                   board on this PC (127.0.0.1:14550), cheat
rem   tools\run_mavnav.bat [fe80::9095:ace1:8d54:d22f%%21]:14550     the KV260 over IPv6 link-local
rem   tools\run_mavnav.bat 127.0.0.1:14550 physics           pulses drive the thruster model
rem
rem Extra arguments after the mode go to Unreal, e.g. -drop=random:7 -autosurveyquit -autosurveylimit=600
setlocal EnableExtensions
if "%UE_ROOT%"=="" set "UE_ROOT=C:\Program Files\Epic Games\UE_5.8"
set "PROJ=%~dp0..\unreal\ReefWatchSim\ReefWatchSim.uproject"
for %%I in ("%PROJ%") do set "PROJ=%%~fI"
set "BOARD=%~1"
if "%BOARD%"=="" set "BOARD=127.0.0.1:14550"
set "DRIVE=%~2"
if "%DRIVE%"=="" set "DRIVE=cheat"
shift
shift
set "EXTRA="
:collect
if "%~1"=="" goto run
set "EXTRA=%EXTRA% %1"
shift
goto collect
:run
echo [run_mavnav] board %BOARD%, drive %DRIVE%
"%UE_ROOT%\Engine\Binaries\Win64\UnrealEditor.exe" "%PROJ%" /Game/Maps/LVL_ReefWatch_AUV -game -windowed -ResX=1280 -ResY=720 -log -mavnav "-mavlink=%BOARD%" -mavdrive=%DRIVE% %EXTRA%
