@echo off
rem Headless check of the ReefWatchSim Unreal project: map loads, AUV game mode / pawn / HUD
rem resolve, PlayerStart present, no missing references, splat tiles reachable through the
rem data junctions. Read-only (saves nothing). Needs the editor target built
rem (tools\build_unreal.bat) and the junctions (tools\link_external.bat).
rem Full log: unreal\ReefWatchSim\Saved\Logs\check_unreal.log
setlocal EnableExtensions
if "%UE_ROOT%"=="" set "UE_ROOT=C:\Program Files\Epic Games\UE_5.8"
set "PROJ_DIR=%~dp0..\unreal\ReefWatchSim"
for %%I in ("%PROJ_DIR%") do set "PROJ_DIR=%%~fI"
set "LOG=%PROJ_DIR%\Saved\Logs\check_unreal.log"
if not exist "%PROJ_DIR%\Saved\Logs" mkdir "%PROJ_DIR%\Saved\Logs"

"%UE_ROOT%\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" "%PROJ_DIR%\ReefWatchSim.uproject" ^
    -run=pythonscript -script="%~dp0check_unreal.py" ^
    -unattended -nop4 -nosplash -NullRHI -stdout -FullStdOutLogOutput > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

findstr /C:"CHECK " /C:"CHECK_RESULT" "%LOG%"
echo.
echo [check_unreal] linker / load warnings in the log (should be none):
findstr /I /C:"LogLinker: Warning" /C:"LogLinker: Error" /C:"Failed to find script package" /C:"Failed to load" /C:"LoadErrors:" "%LOG%" | findstr /V /C:"New Page: Loading map" /C:"aqProf.dll" /C:"VtuneApi" /C:"WinPixGpuCapturer"
if errorlevel 1 echo   (none)
echo [check_unreal] commandlet exit code %RC%  (log: %LOG%)
exit /b %RC%
