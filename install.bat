@echo off
setlocal
rem Usage: double-click, or: install.bat D:\path\to\isaacsim
set "HERE=%~dp0"
set "SIM=%~1"
if not defined SIM if defined ISAACSIM_PATH set "SIM=%ISAACSIM_PATH%"
if not defined SIM for %%D in (C D E F) do (
  for %%P in (isaacsim isaac-sim isaacsim\isaac-sim) do (
    if not defined SIM if exist "%%D:\%%P\python.bat" set "SIM=%%D:\%%P"
  )
)
if not defined SIM set /p "SIM=Isaac Sim not found. Enter the folder that contains python.bat: "
if not exist "%SIM%\python.bat" (
  echo [ERROR] "%SIM%\python.bat" does not exist.
  goto :fail
)
echo Isaac Sim: %SIM%
call "%SIM%\python.bat" -m pip install --no-deps --force-reinstall "%HERE%."
if errorlevel 1 goto :fail
echo.
echo Measuring this computer. This takes under a minute...
pushd "%TEMP%"
call "%SIM%\python.bat" -m isaac_accel tune
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" goto :fail
echo.
echo Done.
if not defined ISAAC_ACCEL_NO_PAUSE pause
exit /b 0
:fail
echo Installation failed. See the message above.
if not defined ISAAC_ACCEL_NO_PAUSE pause
exit /b 1
