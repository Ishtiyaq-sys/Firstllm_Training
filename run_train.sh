#!/usr/bin/env bash
# =============================================================================
# run_train.sh — Production-Grade Fault-Tolerant Launch Script (83M Model)
# =============================================================================

set -e # Exit on standard errors before entering the auto-restart loop

# Move to the workspace directory
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo " Starting Pre-Launch Safety Checks..."
echo "=========================================================="

# 1. Environment Activation
# Activate the Conda environment if Conda is available (override with CONDA_ENV)
CONDA_ENV="${CONDA_ENV:-ai-ml}"
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV" || echo "Conda env '$CONDA_ENV' not found; using the current Python."
fi

# 2. Disk Space Check (Requires at least 10GB free for safety)
FREE_DISK_GB=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
if [ "$FREE_DISK_GB" -lt 10 ]; then
    echo "CRITICAL ERROR: Only ${FREE_DISK_GB}GB free disk space. Aborting to prevent checkpoint corruption."
    exit 1
fi
echo "✓ Disk space is healthy (${FREE_DISK_GB}GB free)."

# 3. Dataset Verification
if [ ! -f "data_ultimate/train_instruct_ids.bin" ] || [ ! -f "data_ultimate/val_instruct_ids.bin" ]; then
    echo "CRITICAL ERROR: Memory-mapped binary datasets are missing! Did tokenize_fast.py fail?"
    exit 1
fi
echo "✓ Memory-mapped binary datasets verified."

# 4. Incompatible Checkpoint Protection
if ls checkpoints_ultimate/*.pt 1> /dev/null 2>&1; then
    echo "✓ Found existing checkpoints. train.py --resume protocol will verify compatibility."
else
    echo "✓ No existing checkpoints found. Starting fresh 83M training run."
fi

echo "=========================================================="
echo " Safety Checks Passed. Preparing Runtime Environment..."
echo "=========================================================="

# 5. Hardware Protection & Memory Management
# Prevents CUDA Out Of Memory fragmentation on the 4GB RTX 3050.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
# Prevents background processes from interfering with PyTorch threads
export OMP_NUM_THREADS=4

echo "=========================================================="
echo " Launching Unattended Fault-Tolerant Training Loop..."
echo "=========================================================="

# 6. Fault-Tolerant Auto-Restart Loop
# If the script crashes due to an SSH disconnect, thermal shutdown, or CUDA error,
# it will automatically wait 15 seconds (for VRAM to flush) and restart.
MAX_RETRIES=50
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    echo "[$(date)] Starting train.py (Attempt $((RETRY_COUNT+1)))"
    
    # Disable exit-on-error so the loop isn't killed by a python crash
    set +e
    
    python train.py train \
      --scale 50m \
      --tokenizer_type bpe \
      --bpe_vocab_size 16000 \
      --mode instruct \
      --train_file data_ultimate/train_instruct.txt \
      --val_file data_ultimate/val_instruct.txt \
      --batch_size 4 \
      --gradient_accumulation_steps 32 \
      --learning_rate 1e-4 \
      --num_epochs 3 \
      --min_lr_ratio 0.05 \
      --warmup_steps 2000 \
      --early_stopping_patience 999 \
      --gradient_checkpointing \
      --n_kv_head 2 \
      --checkpoint_dir checkpoints_ultimate \
      --eval_interval 200 \
      --checkpoint_every 1000 \
      --compile \
      --resume

    EXIT_CODE=$?
    set -e
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "[$(date)] Training completed successfully!"
        break
    else
        echo "[$(date)] ERROR: train.py crashed with exit code $EXIT_CODE."
        echo "Waiting 15 seconds to allow GPU memory and thermal states to reset..."
        sleep 15
        RETRY_COUNT=$((RETRY_COUNT+1))
    fi
done

if [ $RETRY_COUNT -ge $MAX_RETRIES ]; then
    echo "CRITICAL ERROR: Maximum retry limit ($MAX_RETRIES) reached. Training aborted."
fi
