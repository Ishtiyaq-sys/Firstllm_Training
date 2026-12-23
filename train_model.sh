#!/usr/bin/env bash
# =============================================================================
# train_model.sh — MiniGPT training launcher for Linux/macOS
# =============================================================================
#
# This script:
#   1. Activates the Conda environment
#   2. Verifies the environment
#   3. Builds the dataset if missing
#   4. Starts training with full logging
#   5. Saves timestamped logs
#
# Usage:
#   chmod +x train_model.sh
#   ./train_model.sh                      # Default: build dataset + train
#   ./train_model.sh --resume             # Resume from last checkpoint
#   ./train_model.sh --skip-dataset       # Skip dataset build
#   ./train_model.sh --sources gutenberg  # Use specific sources
#
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONDA_SH="${CONDA_SH:-$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
CONDA_ENV="ai-ml"
PYTHON="python"

TRAIN_FILE="train.txt"
VAL_FILE="val.txt"
LOG_DIR="logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# Parse arguments
RESUME=""
SKIP_DATASET=""
SOURCES="gutenberg"
MAX_DOCS=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --resume)
            RESUME="--resume"
            shift
            ;;
        --skip-dataset)
            SKIP_DATASET="1"
            shift
            ;;
        --sources)
            SOURCES="$2"
            shift 2
            ;;
        --max-docs)
            MAX_DOCS="--max-docs-per-source $2"
            shift 2
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

log_info() {
    echo "[$(date '+%H:%M:%S')] INFO: $*"
}

log_error() {
    echo "[$(date '+%H:%M:%S')] ERROR: $*" >&2
}

log_separator() {
    echo "========================================================================"
}

# ---------------------------------------------------------------------------
# Step 0: Activate Conda
# ---------------------------------------------------------------------------
log_separator
log_info "Activating Conda environment: $CONDA_ENV"
log_separator

if [[ -f "$CONDA_SH" ]]; then
    source "$CONDA_SH"
    conda activate "$CONDA_ENV"
    log_info "Conda environment activated: $(python --version)"
else
    log_error "Conda not found at $CONDA_SH"
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 1: Create directories
# ---------------------------------------------------------------------------
mkdir -p "$LOG_DIR"
mkdir -p "checkpoints"

# ---------------------------------------------------------------------------
# Step 2: Verify environment
# ---------------------------------------------------------------------------
log_separator
log_info "Running environment verification..."
log_separator

$PYTHON verify_environment.py \
    --train_file "$TRAIN_FILE" \
    --val_file "$VAL_FILE" \
    2>&1 | tee "$LOG_DIR/verify_${TIMESTAMP}.log"

VERIFY_EXIT=${PIPESTATUS[0]}
if [[ $VERIFY_EXIT -eq 1 ]]; then
    # Exit code 1 = critical failures, but dataset might be missing
    # Check if the only failures are missing dataset files
    if [[ ! -f "$TRAIN_FILE" || ! -f "$VAL_FILE" ]]; then
        if [[ -n "$SKIP_DATASET" ]]; then
            log_error "Dataset files missing and --skip-dataset was specified. Aborting."
            exit 1
        fi
        log_info "Dataset files not found — will build them now."
    else
        log_error "Critical environment issues detected. Fix them before training."
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Step 3: Build dataset if missing
# ---------------------------------------------------------------------------
if [[ -z "$SKIP_DATASET" ]] && [[ ! -f "$TRAIN_FILE" || ! -f "$VAL_FILE" ]]; then
    log_separator
    log_info "Building dataset (sources: $SOURCES)..."
    log_separator

    $PYTHON dataset_builder.py build \
        --sources $SOURCES \
        --output-dir . \
        --tokenizer char \
        $MAX_DOCS \
        2>&1 | tee "$LOG_DIR/dataset_build_${TIMESTAMP}.log"

    if [[ ! -f "$TRAIN_FILE" ]]; then
        log_error "Dataset build failed — train.txt not created."
        exit 1
    fi

    log_info "Dataset built successfully."

    # Re-verify after building dataset
    log_info "Re-verifying environment with dataset..."
    $PYTHON verify_environment.py \
        --train_file "$TRAIN_FILE" \
        --val_file "$VAL_FILE" \
        2>&1 | tee -a "$LOG_DIR/verify_${TIMESTAMP}.log"

    VERIFY_EXIT=${PIPESTATUS[0]}
    if [[ $VERIFY_EXIT -eq 1 ]]; then
        log_error "Environment verification still failing after dataset build."
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Step 4: Start training
# ---------------------------------------------------------------------------
log_separator
log_info "Starting MiniGPT training..."
log_info "Logs: $LOG_DIR/training_${TIMESTAMP}.log"
log_info "Resume: ${RESUME:-no}"
log_separator

$PYTHON main.py train \
    --train_file "$TRAIN_FILE" \
    --val_file "$VAL_FILE" \
    $RESUME \
    $EXTRA_ARGS \
    2>&1 | tee "$LOG_DIR/training_${TIMESTAMP}.log"

TRAIN_EXIT=${PIPESTATUS[0]}

if [[ $TRAIN_EXIT -eq 0 ]]; then
    log_separator
    log_info "Training completed successfully!"
    log_info "Checkpoints: checkpoints/"
    log_info "Training log: $LOG_DIR/training_${TIMESTAMP}.log"
    log_separator
else
    log_error "Training exited with code $TRAIN_EXIT"
    log_error "Check: $LOG_DIR/training_${TIMESTAMP}.log"
    exit $TRAIN_EXIT
fi
