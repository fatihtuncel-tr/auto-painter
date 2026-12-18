@echo off
cd /d "%~dp0"
rem Uses the private environment made by quick_install.bat when it exists.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else (
    python app.py
)
if errorlevel 1 (
    echo.
    echo Program bir hatayla kapandi. Yukaridaki mesaji kontrol edin.
    pause
)
