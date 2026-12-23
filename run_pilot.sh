#!/usr/bin/env bash
# =============================================================================
# run_pilot.sh — Pilot Training Run & Evaluation Gate
# =============================================================================

# Move to the workspace directory
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate Conda Environment
# Activate the Conda environment if Conda is available (override with CONDA_ENV)
CONDA_ENV="${CONDA_ENV:-ai-ml}"
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV" || echo "Conda env '$CONDA_ENV' not found; using the current Python."
fi

# Prevent CUDA VRAM fragmentation (RTX 3050 Laptop)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Clean up any partial pilot checkpoint directory to start fresh
rm -rf checkpoints_pilot

echo "========================================================"
echo "  STARTING PILOT TRAINING RUN (128 steps, 16K BPE)"
echo "========================================================"

# Run training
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
  --num_epochs 1 \
  --max_steps 128 \
  --min_lr_ratio 0.05 \
  --warmup_steps 20 \
  --early_stopping_patience 5 \
  --gradient_checkpointing \
  --n_kv_head 2 \
  --checkpoint_dir checkpoints_pilot \
  --eval_interval 1 \
  --checkpoint_every 64

echo ""
echo "========================================================"
echo "  PILOT TRAINING COMPLETED. RUNNING EVALUATION SUITE..."
echo "========================================================"

# Check if checkpoint exists
if [ -f "checkpoints_pilot/ckpt.pt" ]; then
  python evaluation/eval.py --checkpoint checkpoints_pilot/ckpt.pt
else
  echo "Error: checkpoints_pilot/ckpt.pt was not found. Training might have failed."
  exit 1
fi

echo "========================================================"
echo "  PILOT RUN COMPLETE. CHECK METRICS AND SAMPLES ABOVE."
echo "========================================================"
