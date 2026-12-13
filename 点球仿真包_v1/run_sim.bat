@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo   [1] run all 9 grids  (sweep)
echo   [2] open 3D viewer (live animation)
echo   [3] record mp4      (needs no GL window)
echo   [4] export xml      (for mujoco.simulate)
echo.
set /p c=choose 1-4: 
if "%c%"=="1" "D:\python\python.exe" penalty_kick_sim.py --sweep
if "%c%"=="2" "D:\python\python.exe" penalty_kick_sim.py --viewer
if "%c%"=="3" "D:\python\python.exe" penalty_kick_sim.py --record penalty_kick.mp4 --grid 9
if "%c%"=="4" "D:\python\python.exe" penalty_kick_sim.py --export-xml penalty_field.xml --kick 9
echo.
pause
