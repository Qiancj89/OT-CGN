@echo off
setlocal
if not defined PYTHON_EXE set "PYTHON_EXE=python"
cd /d "%~dp0"
echo This starts four NEW 200-epoch runs, with runtime depending on the available GPU.
echo It does not overwrite the completed multiseed models.
if /i "%~1"=="--dry-run" goto dry
choice /c YN /n /m "Start long retraining? [Y/N] "
if errorlevel 2 exit /b 0
:dry
for %%D in (64 256) do (
  "%PYTHON_EXE%" -u sensitivity.py --mode train --concept-dim %%D %*
  if errorlevel 1 exit /b 1
)
for %%L in (0.01 0.1) do (
  "%PYTHON_EXE%" -u sensitivity.py --mode train --lambda-ortho %%L %*
  if errorlevel 1 exit /b 1
)
exit /b 0
