@echo off
setlocal
if not defined OCR_LIB if exist "%~dp0..\Lib\kenexs_dl\" set "OCR_LIB=%~dp0..\Lib"
if not defined OCR_LIB if exist "%~dp0..\..\deeplearning\TrainPlatform\deeplearning\Lib\kenexs_dl\" set "OCR_LIB=%~dp0..\..\deeplearning\TrainPlatform\deeplearning\Lib"
if defined OCR_LIB set "PYTHONPATH=%OCR_LIB%;%PYTHONPATH%"
if defined OCR_PYTHON goto explicit
python -B -c "import PyQt5, torch, kenexs_dl, cv2, yaml, shapely, rapidfuzz" >nul 2>nul
if not errorlevel 1 (
    python -B "%~dp0app.py" %*
    exit /b
)
where conda >nul 2>nul
if errorlevel 1 goto missing
call conda run --no-capture-output -n TrainPlatform python -B "%~dp0app.py" %*
exit /b
:explicit
"%OCR_PYTHON%" -B "%~dp0app.py" %*
exit /b
:missing
echo OCR runtime unavailable. Set OCR_PYTHON to a Python with PyQt5 and PyTorch, and OCR_LIB to the directory containing kenexs_dl.
exit /b 1
