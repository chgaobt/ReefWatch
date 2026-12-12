@echo off
rem Launches the ReefWatchSim simulator standalone (-game, not PIE) on the AUV map.
rem Start the detection server first (tools\start_server.bat) to get live masks and the
rem health map; without it the HUD shows SEGMENTATION OFFLINE and the client keeps retrying.
rem Extra arguments are passed through, e.g.:  tools\run_sim.bat -ResX=1920 -ResY=1080
rem Quit: Alt+F4, or type "quit" in the ~ console.
setlocal EnableExtensions
if "%UE_ROOT%"=="" set "UE_ROOT=C:\Program Files\Epic Games\UE_5.8"
set "PROJ=%~dp0..\unreal\ReefWatchSim\ReefWatchSim.uproject"
for %%I in ("%PROJ%") do set "PROJ=%%~fI"
set "MAP=/Game/Maps/LVL_ReefWatch_AUV"

if not exist "%~dp0..\unreal\ReefWatchSim\Binaries\Win64\UnrealEditor-ReefWatchSim.dll" (
    echo [run_sim] module not built - run tools\build_unreal.bat first.
    exit /b 2
)
tasklist /FI "IMAGENAME eq UnrealEditor.exe" 2>nul | find /I "UnrealEditor.exe" >nul
if not errorlevel 1 (
    echo [run_sim] another UnrealEditor.exe is running. The 8 GB GPU cannot hold the reef twice;
    echo [run_sim] close it first.
    exit /b 3
)

echo [run_sim] %PROJ%  %MAP%
"%UE_ROOT%\Engine\Binaries\Win64\UnrealEditor.exe" "%PROJ%" %MAP% -game -windowed -ResX=1280 -ResY=720 -log %*
