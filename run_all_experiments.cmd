@echo off
setlocal EnableExtensions
if not defined PYTHON_EXE set "PYTHON_EXE=python"
where "%PYTHON_EXE%" >nul 2>nul
if errorlevel 1 (
    echo Python executable not found: %PYTHON_EXE%
    exit /b 1
)
"%PYTHON_EXE%" -u "%~dp0run_all_experiments.py" %*
exit /b %errorlevel%
