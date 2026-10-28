@echo off
setlocal
if not defined PYTHON_EXE set "PYTHON_EXE=python"
cd /d "%~dp0"
"%PYTHON_EXE%" -u sensitivity.py --mode inference %*
exit /b %errorlevel%
