@echo off
setlocal
if not defined PYTHON_EXE set "PYTHON_EXE=python"
cd /d "%~dp0"
"%PYTHON_EXE%" -u export_reader_aid.py --seed 11 %*
exit /b %errorlevel%
