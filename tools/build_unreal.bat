@echo off
rem Builds the ReefWatchSim editor target (Win64 Development). Close the editor first, or
rem Live Coding will refuse the build. Override the engine with UE_ROOT if it is not the default.
setlocal EnableExtensions
if "%UE_ROOT%"=="" set "UE_ROOT=C:\Program Files\Epic Games\UE_5.8"
set "PROJ=%~dp0..\unreal\ReefWatchSim\ReefWatchSim.uproject"
for %%I in ("%PROJ%") do set "PROJ=%%~fI"

if not exist "%~dp0..\unreal\ReefWatchSim\Plugins\LCC4Unreal\LCC4Unreal.uplugin" (
    echo [build_unreal] Plugins\LCC4Unreal is missing - run tools\link_external.bat first.
    exit /b 2
)

echo [build_unreal] %PROJ%
call "%UE_ROOT%\Engine\Build\BatchFiles\Build.bat" ReefWatchSimEditor Win64 Development -Project="%PROJ%" -WaitMutex %*
set "RC=%ERRORLEVEL%"
echo [build_unreal] exit code %RC%
exit /b %RC%
