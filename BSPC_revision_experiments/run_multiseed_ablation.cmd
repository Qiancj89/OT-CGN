@echo off
setlocal EnableExtensions

if not defined PYTHON_EXE set "PYTHON_EXE=python"
set "TRAINER=%~dp0..\exp_ablation\train_ablation.py"
set "OUTPUT_ROOT=%~dp0multiseed_results"
set "EPOCHS=200"
set "DRY_RUN=0"
set "RESUME=1"
set "SKIP_COMPLETED=1"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="/dry-run" set "DRY_RUN=1"
if /I "%~1"=="/fresh" set "RESUME=0"
if /I "%~1"=="/no-resume" set "RESUME=0"
if /I "%~1"=="/rerun-completed" (
    set "SKIP_COMPLETED=0"
    set "RESUME=0"
)
shift
goto parse_args

:args_done
set "RESUME_ARG="
if "%RESUME%"=="1" set "RESUME_ARG=--resume"

where "%PYTHON_EXE%" >nul 2>nul
if errorlevel 1 (
    echo Python executable not found: %PYTHON_EXE%
    exit /b 1
)

if not exist "%TRAINER%" (
    echo Training script not found: %TRAINER%
    exit /b 1
)

if not exist "%OUTPUT_ROOT%" mkdir "%OUTPUT_ROOT%"

for %%M in (Full No_OT No_GCN No_Ortho MLP_Control) do (
    for %%S in (11 29 47) do (
        call :run_one %%M %%S
        if errorlevel 1 exit /b 1
    )
)

if "%DRY_RUN%"=="1" (
    echo Dry run completed. No training was started.
) else (
    echo Completed. Results are in %OUTPUT_ROOT%
)
exit /b 0

:run_one
set "MODEL_NAME=%~1"
set "SEED_VALUE=%~2"

if "%SKIP_COMPLETED%"=="1" (
    if exist "%OUTPUT_ROOT%\%MODEL_NAME%_seed%SEED_VALUE%\best_combined_model.pth" (
        echo Skipping %MODEL_NAME% with seed %SEED_VALUE% because best_combined_model.pth already exists.
        echo Use /rerun-completed to train completed runs again.
        exit /b 0
    )
)

echo Training %MODEL_NAME% with seed %SEED_VALUE%
if "%DRY_RUN%"=="1" (
    echo "%PYTHON_EXE%" "%TRAINER%" --model %MODEL_NAME% --seed %SEED_VALUE% --epochs %EPOCHS% --save-root "%OUTPUT_ROOT%" %RESUME_ARG%
    exit /b 0
)

"%PYTHON_EXE%" "%TRAINER%" --model %MODEL_NAME% --seed %SEED_VALUE% --epochs %EPOCHS% --save-root "%OUTPUT_ROOT%" %RESUME_ARG%
if errorlevel 1 (
    echo Training failed for model=%MODEL_NAME% seed=%SEED_VALUE%
    exit /b 1
)
exit /b 0
