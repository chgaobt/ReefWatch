@echo off
rem (Re)creates every external link listed in tools\paths.env and prints what it linked.
rem Usage: tools\link_external.bat [path\to\paths.env]
rem Line types: NAME=VALUE (variable), LINK:<rel>=<dir> (directory junction),
rem PLUGIN:<rel>=<plugin dir> (assembled plugin folder, see paths.env).
rem Safe to rerun: existing junctions are replaced; a REAL directory at a link path is never
rem deleted (the script stops on it and tells you). Nothing in a link target is ever written.
setlocal EnableExtensions DisableDelayedExpansion

set "RWS_ROOT=%~dp0.."
for %%I in ("%RWS_ROOT%") do set "RWS_ROOT=%%~fI"
set "RWS_CFG=%~dp0paths.env"
if not "%~1"=="" set "RWS_CFG=%~f1"
if not exist "%RWS_CFG%" (
    echo [link_external] config not found: %RWS_CFG%
    exit /b 2
)

echo [link_external] root   : %RWS_ROOT%
echo [link_external] config : %RWS_CFG%
set /a RWS_OK=0
set /a RWS_FAIL=0

for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%RWS_CFG%") do call :line "%%A" "%%B"

echo [link_external] done: %RWS_OK% linked, %RWS_FAIL% failed
if %RWS_FAIL% GTR 0 exit /b 1
exit /b 0

:line
set "RWS_K=%~1"
set "RWS_V=%~2"
if "%RWS_K%"=="" goto :eof
rem second expansion resolves %NAME% references to variables set earlier in the file
call set "RWS_V=%RWS_V%"
if /i "%RWS_K:~0,5%"=="LINK:" (
    call :mkjunction "%RWS_K:~5%" "%RWS_V%"
) else if /i "%RWS_K:~0,7%"=="PLUGIN:" (
    call :mkplugin "%RWS_K:~7%" "%RWS_V%"
) else (
    set "%RWS_K%=%RWS_V%"
    echo [link_external] var    : %RWS_K%=%RWS_V%
)
goto :eof

:mkjunction
set "RWS_LINK=%RWS_ROOT%\%~1"
set "RWS_TGT=%~2"
if not exist "%RWS_TGT%\" (
    echo [link_external] FAIL   : target missing: %RWS_TGT%
    set /a RWS_FAIL+=1
    goto :eof
)
for %%P in ("%RWS_LINK%") do (
    set "RWS_PARENT=%%~dpP"
    set "RWS_NAME=%%~nxP"
)
if not exist "%RWS_PARENT%" mkdir "%RWS_PARENT%"
if exist "%RWS_LINK%" (
    dir /AL /B "%RWS_PARENT%" 2>nul | findstr /X /I /C:"%RWS_NAME%" >nul
    if errorlevel 1 (
        echo [link_external] FAIL   : %RWS_LINK% exists and is a real directory or file, not a junction - left alone
        set /a RWS_FAIL+=1
        goto :eof
    )
    rmdir "%RWS_LINK%"
)
mklink /J "%RWS_LINK%" "%RWS_TGT%" >nul
if errorlevel 1 (
    echo [link_external] FAIL   : mklink /J "%RWS_LINK%" "%RWS_TGT%"
    set /a RWS_FAIL+=1
    goto :eof
)
echo [link_external] linked : %~1  -^>  %RWS_TGT%
set /a RWS_OK+=1
goto :eof

:mkplugin
set "RWS_PLG=%RWS_ROOT%\%~1"
set "RWS_SRC=%~2"
set /a RWS_PFAIL=0
if not exist "%RWS_SRC%\*.uplugin" (
    echo [link_external] FAIL   : no .uplugin in %RWS_SRC%
    set /a RWS_FAIL+=1
    goto :eof
)
for %%P in ("%RWS_PLG%") do (
    set "RWS_PARENT=%%~dpP"
    set "RWS_NAME=%%~nxP"
)
if not exist "%RWS_PARENT%" mkdir "%RWS_PARENT%"
rem an older whole-folder junction at this path is replaced by the assembled folder
if exist "%RWS_PLG%" (
    dir /AL /B "%RWS_PARENT%" 2>nul | findstr /X /I /C:"%RWS_NAME%" >nul
    if not errorlevel 1 rmdir "%RWS_PLG%"
)
rem guard: never write through a junction into the source plugin
dir /AL /B "%RWS_PARENT%" 2>nul | findstr /X /I /C:"%RWS_NAME%" >nul
if not errorlevel 1 (
    echo [link_external] FAIL   : %RWS_PLG% is still a junction - remove it by hand, then rerun
    set /a RWS_FAIL+=1
    goto :eof
)
if not exist "%RWS_PLG%\Binaries\Win64" mkdir "%RWS_PLG%\Binaries\Win64"
copy /Y "%RWS_SRC%\*.uplugin" "%RWS_PLG%\" >nul || set /a RWS_PFAIL+=1
for %%S in (Content Resources Shaders Source Intermediate Config) do (
    if exist "%RWS_SRC%\%%S\" call :subjunction "%RWS_PLG%" "%RWS_SRC%" %%S
)
for %%F in ("%RWS_SRC%\Binaries\Win64\*.modules" "%RWS_SRC%\Binaries\Win64\*.dll") do (
    copy /Y "%%~fF" "%RWS_PLG%\Binaries\Win64\" >nul || set /a RWS_PFAIL+=1
)
for %%F in ("%RWS_SRC%\Binaries\Win64\*.pdb") do call :pdblink "%RWS_PLG%\Binaries\Win64\%%~nxF" "%%~fF"
echo assembled by tools\link_external.bat from %RWS_SRC%> "%RWS_PLG%\.rws_assembled"
if %RWS_PFAIL% GTR 0 (
    echo [link_external] FAIL   : plugin %~1 assembled with %RWS_PFAIL% error^(s^)
    set /a RWS_FAIL+=1
    goto :eof
)
echo [link_external] plugin : %~1  -^>  %RWS_SRC%  ^(junctions + local Binaries^)
set /a RWS_OK+=1
goto :eof

:subjunction
rem %1 = assembled plugin dir, %2 = source plugin dir, %3 = subfolder name
if exist "%~1\%~3" (
    dir /AL /B "%~1" 2>nul | findstr /X /I /C:"%~3" >nul
    if errorlevel 1 (
        echo [link_external] FAIL   : %~1\%~3 is a real directory, not a junction - left alone
        set /a RWS_PFAIL+=1
        goto :eof
    )
    rmdir "%~1\%~3"
)
mklink /J "%~1\%~3" "%~2\%~3" >nul || set /a RWS_PFAIL+=1
goto :eof

:pdblink
rem Debug symbols only: hard link (same volume) so 235 MB is not duplicated; skipped otherwise.
if exist "%~1" del /F /Q "%~1"
mklink /H "%~1" "%~2" >nul 2>&1
if errorlevel 1 echo [link_external] note   : could not hard-link %~nx1 (debug symbols only, skipped)
goto :eof
