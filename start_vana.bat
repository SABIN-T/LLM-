@echo off
title Vana Physics Voice Assistant (http://localhost:8000)
cd /d "%~dp0"
echo Starting Vana local server at http://localhost:8000 ...
echo (Keep this window open while talking to Vana in Chrome or Edge!)
start "" "http://localhost:8000"
python -m http.server 8000 --directory "%~dp0web"
pause
