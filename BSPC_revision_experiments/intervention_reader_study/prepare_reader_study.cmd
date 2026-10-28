@echo off
setlocal
if not defined PYTHON_EXE set "PYTHON_EXE=python"
cd /d "%~dp0"
"%PYTHON_EXE%" -u prepare_reader_study.py %*
exit /b %errorlevel%
