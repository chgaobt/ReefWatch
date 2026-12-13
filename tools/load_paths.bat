@echo off
rem Sets the NAME=VALUE variables from tools\paths.env (machine-specific paths) in the caller's
rem environment. A variable that is already defined is left alone, so the environment wins.
rem LINK: and PLUGIN: lines are skipped (tools\link_external.bat handles those).
rem Usage, from another launcher after its setlocal:   call "%~dp0load_paths.bat"
set "RWS_CFG=%~dp0paths.env"
if not exist "%RWS_CFG%" exit /b 0
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%RWS_CFG%") do call :line "%%A" "%%B"
set "RWS_CFG="
set "RWS_K="
set "RWS_V="
exit /b 0

:line
set "RWS_K=%~1"
if "%RWS_K%"=="" goto :eof
if /i "%RWS_K:~0,5%"=="LINK:" goto :eof
if /i "%RWS_K:~0,7%"=="PLUGIN:" goto :eof
if defined %RWS_K% goto :eof
set "RWS_V=%~2"
rem second expansion resolves %NAME% references to variables set earlier in the file
call set "%RWS_K%=%RWS_V%"
goto :eof
