@echo off
setlocal
if not defined PYTHON_EXE set "PYTHON_EXE=python"
cd /d "%~dp0"
"%PYTHON_EXE%" -u evaluate_original_baselines.py
exit /b %errorlevel%
