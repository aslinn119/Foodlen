@echo off
cd /d "%~dp0"
echo FoodLens: http://127.0.0.1:8765
python server.py
if errorlevel 1 pause
