@echo off
setlocal

cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PYTHON=venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

"%PYTHON%" app.py
if errorlevel 1 (
    echo.
    echo Khong the khoi dong ung dung. Hay kiem tra moi truong Python va cai dat bang:
    echo python -m pip install -r requirements.txt
    echo.
    pause
)
