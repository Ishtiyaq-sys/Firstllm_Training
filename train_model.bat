@echo off
REM =============================================================================
REM train_model.bat — MiniGPT training launcher for Windows
REM =============================================================================
REM
REM This script:
REM   1. Activates the Conda environment
REM   2. Verifies the environment
REM   3. Builds the dataset if missing
REM   4. Starts training with full logging
REM   5. Saves timestamped logs
REM
REM Usage:
REM   train_model.bat                      (default: build dataset + train)
REM   train_model.bat --resume             (resume from last checkpoint)
REM   train_model.bat --skip-dataset       (skip dataset build)
REM
REM =============================================================================

setlocal enabledelayedexpansion

REM ---------------------------------------------------------------------------
REM Configuration
REM ---------------------------------------------------------------------------
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

set CONDA_ENV=ai-ml
set PYTHON=python
set TRAIN_FILE=train.txt
set VAL_FILE=val.txt
set LOG_DIR=logs

REM Timestamp for log files
for /f "tokens=1-3 delims=/ " %%a in ("%date%") do set DATESTAMP=%%c%%a%%b
for /f "tokens=1-3 delims=:." %%a in ("%time: =0%") do set TIMESTAMP=%%a%%b%%c
set TIMESTAMP=%DATESTAMP%_%TIMESTAMP%

set RESUME=
set SKIP_DATASET=
set SOURCES=gutenberg
set EXTRA_ARGS=

REM Parse arguments
:parse_args
if "%~1"=="" goto :end_parse
if /i "%~1"=="--resume" (
    set RESUME=--resume
    shift
    goto :parse_args
)
if /i "%~1"=="--skip-dataset" (
    set SKIP_DATASET=1
    shift
    goto :parse_args
)
if /i "%~1"=="--sources" (
    set SOURCES=%~2
    shift
    shift
    goto :parse_args
)
set EXTRA_ARGS=%EXTRA_ARGS% %~1
shift
goto :parse_args
:end_parse

REM ---------------------------------------------------------------------------
REM Step 0: Activate Conda
REM ---------------------------------------------------------------------------
echo ========================================================================
echo [%TIME%] INFO: Activating Conda environment: %CONDA_ENV%
echo ========================================================================

call conda activate %CONDA_ENV%
if errorlevel 1 (
    echo [%TIME%] ERROR: Failed to activate Conda environment '%CONDA_ENV%'
    exit /b 1
)
echo [%TIME%] INFO: Conda environment activated

REM ---------------------------------------------------------------------------
REM Step 1: Create directories
REM ---------------------------------------------------------------------------
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
if not exist "checkpoints" mkdir "checkpoints"

REM ---------------------------------------------------------------------------
REM Step 2: Verify environment
REM ---------------------------------------------------------------------------
echo ========================================================================
echo [%TIME%] INFO: Running environment verification...
echo ========================================================================

%PYTHON% verify_environment.py --train_file "%TRAIN_FILE%" --val_file "%VAL_FILE%" 2>&1
set VERIFY_EXIT=%errorlevel%

if %VERIFY_EXIT% equ 1 (
    if not exist "%TRAIN_FILE%" (
        if defined SKIP_DATASET (
            echo [%TIME%] ERROR: Dataset files missing and --skip-dataset was specified.
            exit /b 1
        )
        echo [%TIME%] INFO: Dataset files not found — will build them now.
    ) else (
        echo [%TIME%] ERROR: Critical environment issues. Fix them before training.
        exit /b 1
    )
)

REM ---------------------------------------------------------------------------
REM Step 3: Build dataset if missing
REM ---------------------------------------------------------------------------
if not defined SKIP_DATASET (
    if not exist "%TRAIN_FILE%" (
        echo ========================================================================
        echo [%TIME%] INFO: Building dataset ^(sources: %SOURCES%^)...
        echo ========================================================================

        %PYTHON% dataset_builder.py build --sources %SOURCES% --output-dir . --tokenizer char 2>&1

        if not exist "%TRAIN_FILE%" (
            echo [%TIME%] ERROR: Dataset build failed — train.txt not created.
            exit /b 1
        )

        echo [%TIME%] INFO: Dataset built successfully.
    )
)

REM ---------------------------------------------------------------------------
REM Step 4: Start training
REM ---------------------------------------------------------------------------
echo ========================================================================
echo [%TIME%] INFO: Starting MiniGPT training...
echo [%TIME%] INFO: Resume: %RESUME%
echo ========================================================================

%PYTHON% main.py train --train_file "%TRAIN_FILE%" --val_file "%VAL_FILE%" %RESUME% %EXTRA_ARGS% 2>&1 | tee "%LOG_DIR%\training_%TIMESTAMP%.log"

if errorlevel 1 (
    echo [%TIME%] ERROR: Training failed.
    exit /b 1
)

echo ========================================================================
echo [%TIME%] INFO: Training completed successfully!
echo [%TIME%] INFO: Checkpoints: checkpoints\
echo ========================================================================

endlocal
