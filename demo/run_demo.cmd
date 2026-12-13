@echo off
rem Runs demo\run_demo.sh through Git Bash, so it can be started from PowerShell or cmd:
rem   .\demo\run_demo.cmd            (or --stop, --stay-on)
pushd "%~dp0.."
"C:\Program Files\Git\bin\bash.exe" ./demo/run_demo.sh %*
popd
