@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RAID pipeline - AI content filter paper
set "HERE=%~dp0"
set "DL=%USERPROFILE%\Downloads"
set "RAID_CSV=%DL%\train.csv"
set "OUT=%DL%\raid_results"
set "DATA_DIR=%DL%\Complete content Papers and Datasets"
set "DATA_ZIP=%DL%\Complete_content_Papers_and_Datasets.zip"
set "MAGE_CSV=%DATA_DIR%\MAGE Machine-generated Text Detection in the Wild train.csv"
set "HC3_JSONL=%DATA_DIR%\HC3 Human ChatGPT Comparison Corpus all.jsonl"
set "HING_ZIP=%DATA_DIR%\L3Cube-HingCorpus.zip"
set "HING_DIR=%DATA_DIR%\hing_unzipped"
set "HING_TXT=%HING_DIR%\code-mixed-nlp-main\L3Cube-HingLID\all.txt"
set "EXTRA="
if /i "%~1"=="quick" set "EXTRA=--max-chunks 8 --k-ai 40 --k-human 440 --k-adv 200"

echo ============================================================
echo  RAID pipeline   (usage: RUN_RAID.bat        = full run)
echo                  (       RUN_RAID.bat quick  = 5 minute test)
echo ============================================================

if not exist "%RAID_CSV%" (
  echo [ERROR] RAID file not found: %RAID_CSV%
  echo Edit the RAID_CSV line at the top of this file.
  pause & exit /b 1
)

set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY ( python --version >nul 2>&1 && set "PY=python" )
if not defined PY (
  echo [ERROR] Python not found. Install Python 3.10+ from python.org and tick "Add python.exe to PATH". Then run again.
  pause & exit /b 1
)
echo Using: %PY%

echo.
echo [1/4] Installing packages: pandas numpy scikit-learn
%PY% -m pip install --quiet pandas numpy scikit-learn
if errorlevel 1 ( echo [ERROR] pip install failed & pause & exit /b 1 )

echo.
echo [2/4] Preparing MAGE / HC3 / Hinglish files - optional, skipped if missing
if not exist "%DATA_DIR%" if exist "%DATA_ZIP%" (
  powershell -NoProfile -Command "Expand-Archive -LiteralPath '%DATA_ZIP%' -DestinationPath '%DL%' -Force"
)
if not exist "%HING_TXT%" if exist "%HING_ZIP%" (
  powershell -NoProfile -Command "Expand-Archive -LiteralPath '%HING_ZIP%' -DestinationPath '%HING_DIR%' -Force"
)

echo.
echo [3/4] Streaming RAID and running experiments. Full run takes roughly 45-120 minutes. Do not close this window.
%PY% -X utf8 "%HERE%raid_pipeline.py" --raid "%RAID_CSV%" --out "%OUT%" --mage "%MAGE_CSV%" --hc3 "%HC3_JSONL%" --hing "%HING_TXT%" %EXTRA%
if errorlevel 1 (
  echo.
  echo [ERROR] The script stopped with an error. Copy the red text above or the file run_log.txt in %OUT% and send it to me.
  pause & exit /b 1
)

echo.
echo [4/4] DONE.
echo Send me this file:  %OUT%\RAID_RESULTS_TO_SEND.zip
explorer "%OUT%"
pause
