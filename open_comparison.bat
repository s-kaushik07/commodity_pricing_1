@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python scripts\open_excel_comparison.py
pause
