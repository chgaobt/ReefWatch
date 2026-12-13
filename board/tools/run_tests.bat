@echo off
rem Runs board\tests with the signed interpreter + CoralCapstone site-packages (no pytest needed).
rem On the board itself:  cd board && python3 -m unittest discover -s tests -v
setlocal
rem machine-specific paths (python, venv, checkpoints) come from tools\paths.env
if exist "%~dp0..\..\tools\load_paths.bat" call "%~dp0..\..\tools\load_paths.bat"
set "PYTHONPATH=%REEFWATCH_SITE_PACKAGES%"
set "PYTHONDONTWRITEBYTECODE=1"
cd /d "%~dp0.."
"%REEFWATCH_PYTHON%" -m unittest discover -s tests -v %*
endlocal & exit /b %ERRORLEVEL%
