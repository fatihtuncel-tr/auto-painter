@echo off
cd /d "%~dp0"
echo AutoPainter Studio — Hazir Egitilmis AI Modelleri Indiriliyor (v1.0.0)...
echo.
python download_models.py
echo.
pause
