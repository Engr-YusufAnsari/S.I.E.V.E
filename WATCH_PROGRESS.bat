@echo off
title Live progress - close this window any time, the main run keeps going
echo Showing the last lines of the log. Percent and time left are on the READING FILE lines.
powershell -NoProfile -Command "Get-Content -Path \"$env:USERPROFILE\Downloads\raid_results\run_log.txt\" -Wait -Tail 12"
