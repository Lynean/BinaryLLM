@echo off
title BitLLM Interactive Handbook Server
cd /d "%~dp0"
echo Starting local server for BitLLM Handbook on http://localhost:8000/handbook.html ...
echo Close this window when you are done reading.
start "" "http://localhost:8000/handbook.html"
python -m http.server 8000
pause
