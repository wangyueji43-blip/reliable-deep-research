@echo off
cd /d "%~dp0src"
"..\.venv\Scripts\python.exe" serve_local.py
if errorlevel 1 pause
