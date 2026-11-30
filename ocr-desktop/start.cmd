@echo off
setlocal
if not defined OCR_PYTHON set "OCR_PYTHON=python"
"%OCR_PYTHON%" -B "%~dp0app.py"
if errorlevel 1 pause
