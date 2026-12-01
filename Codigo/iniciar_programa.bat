@echo off
cd /d "%~dp0"
python app_fft.py
if errorlevel 1 pause
