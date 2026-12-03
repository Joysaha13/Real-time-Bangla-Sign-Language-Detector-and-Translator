@echo off
cd /d %~dp0
call slt-env\Scripts\activate.bat
python run.py
pause
