@echo off
title SIEVE experiment 4 - GPU baselines
cd /d "%~dp0"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not exist "%PY%" (
  echo Python 3.10 was not found at: %PY%
  echo Open this .bat in Notepad and change the PY line to the python.exe that IDLE uses.
  pause
  exit /b 1
)
echo Using Python: %PY%
echo.
echo ===== Step 1 of 2: GPU check and PyTorch setup =====
"%PY%" gpu_setup.py
if errorlevel 1 (
  echo.
  echo GPU setup failed. Copy the text above and send it to me.
  pause
  exit /b 1
)
echo.
echo ===== Step 2 of 2: running experiment 4 =====
echo Do not close this window. It can take 30 to 90 minutes. Models download on the first run.
echo.
"%PY%" exp4_gpu_baselines.py
echo.
echo Finished. Send me: Research Paper\raid_results\SIEVE_RESULTS_TO_SEND.zip
pause
