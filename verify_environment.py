"""
=============================================================================
verify_environment.py — Pre-training environment verification for MiniGPT
=============================================================================

Automatically checks every prerequisite before training begins:

    ✓ Python version           ✓ Torch version & CUDA
    ✓ GPU availability         ✓ GPU memory
    ✓ Dataset files            ✓ Tokenizer compatibility
    ✓ Checkpoint directory     ✓ Disk space
    ✓ Available RAM            ✓ Model configuration
    ✓ Parameter count          ✓ Estimated VRAM usage

Exit codes:
    0 = all checks passed
    1 = one or more CRITICAL checks failed (training will not work)
    2 = warnings only (training will likely work but may have issues)

Usage:
    python verify_environment.py
    python verify_environment.py --train_file data/train.txt --val_file data/val.txt
    python verify_environment.py --context_length 256 --n_embd 256 --n_head 8 --n_layer 8
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

class CheckResult:
    def __init__(self, name: str, status: str, message: str, details: str = ""):
        self.name = name
        self.status = status  # "PASS", "WARN", "FAIL"
        self.message = message
        self.details = details

    def __repr__(self) -> str:
        icon = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗"}[self.status]
        line = f"  {icon} {self.name:30s}  {self.message}"
        if self.details:
            line += f"\n{'':36s}{self.details}"
        return line


results: List[CheckResult] = []


def check(name: str, status: str, message: str, details: str = "") -> None:
    results.append(CheckResult(name, status, message, details))


# ---------------------------------------------------------------------------
# 1. Python version
# ---------------------------------------------------------------------------

def check_python() -> None:
    v = sys.version_info
    ver_str = f"{v.major}.{v.minor}.{v.micro}"
    if v.major < 3 or (v.major == 3 and v.minor < 8):
        check("Python version", "FAIL", f"{ver_str} — requires Python >= 3.8")
    elif v.minor < 10:
        check("Python version", "WARN", f"{ver_str} — Python 3.10+ recommended")
    else:
        check("Python version", "PASS", ver_str)


# ---------------------------------------------------------------------------
# 2. PyTorch version + CUDA
# ---------------------------------------------------------------------------

def check_torch() -> Optional["torch"]:
    try:
        import torch
    except ImportError:
        check("PyTorch", "FAIL", "NOT INSTALLED", "Install: pip install torch")
        return None

    check("PyTorch version", "PASS", torch.__version__)

    if torch.cuda.is_available():
        check("CUDA available", "PASS", f"Yes (CUDA {torch.version.cuda})")
    else:
        check("CUDA available", "WARN",
              "No — training will use CPU (very slow)",
              "Ensure NVIDIA drivers + CUDA toolkit match your PyTorch build.")
    return torch


# ---------------------------------------------------------------------------
# 3. GPU details
# ---------------------------------------------------------------------------

def check_gpu(torch_mod) -> Tuple[float, str]:
    """Returns (total_vram_gb, device_name)."""
    if torch_mod is None or not torch_mod.cuda.is_available():
        check("GPU", "WARN", "No GPU detected — CPU-only mode")
        return 0.0, "cpu"

    n_gpus = torch_mod.cuda.device_count()
    props = torch_mod.cuda.get_device_properties(0)
    total_gb = round(props.total_memory / 1024**3, 2)
    name = props.name

    check("GPU device", "PASS", f"{name} ({total_gb} GB VRAM)")
    if n_gpus > 1:
        check("Multi-GPU", "PASS", f"{n_gpus} GPUs detected (only GPU 0 used by default)")

    # Check free memory
    try:
        free_mem = torch_mod.cuda.mem_get_info(0)
        free_gb = round(free_mem[0] / 1024**3, 2)
        check("GPU free memory", "PASS" if free_gb > 1.0 else "WARN",
              f"{free_gb} GB free / {total_gb} GB total")
    except Exception:
        pass

    return total_gb, name


# ---------------------------------------------------------------------------
# 4. Dataset files
# ---------------------------------------------------------------------------

def check_dataset(train_file: str, val_file: str) -> Tuple[int, int]:
    """Returns (train_chars, val_chars)."""
    train_path = Path(train_file)
    val_path = Path(val_file)
    train_chars, val_chars = 0, 0

    if train_path.exists():
        size_mb = train_path.stat().st_size / 1024**2
        text = train_path.read_text(encoding="utf-8", errors="ignore")
        train_chars = len(text)
        n_unique = len(set(text))
        check("train.txt", "PASS",
              f"exists ({size_mb:.1f} MB, {train_chars:,} chars, {n_unique} unique chars)")
    else:
        check("train.txt", "FAIL", f"NOT FOUND at '{train_file}'",
              "Run: python dataset_builder.py build --output-dir .")

    if val_path.exists():
        size_mb = val_path.stat().st_size / 1024**2
        text = val_path.read_text(encoding="utf-8", errors="ignore")
        val_chars = len(text)
        n_unique = len(set(text))
        check("val.txt", "PASS",
              f"exists ({size_mb:.1f} MB, {val_chars:,} chars, {n_unique} unique chars)")
    else:
        check("val.txt", "FAIL", f"NOT FOUND at '{val_file}'",
              "Run: python dataset_builder.py build --output-dir .")

    return train_chars, val_chars


# ---------------------------------------------------------------------------
# 5. Tokenizer compatibility
# ---------------------------------------------------------------------------

def check_tokenizer(train_file: str, val_file: str, context_length: int) -> int:
    """Returns vocab_size or 0 if can't determine."""
    train_path = Path(train_file)
    val_path = Path(val_file)

    if not train_path.exists():
        check("Tokenizer", "FAIL", "Cannot verify — train.txt missing")
        return 0

    train_text = train_path.read_text(encoding="utf-8", errors="ignore")
    val_text = val_path.read_text(encoding="utf-8", errors="ignore") if val_path.exists() else ""

    combined = train_text + val_text
    chars = sorted(set(combined))
    vocab_size = len(chars)

    check("Vocabulary size", "PASS", f"{vocab_size} unique characters")

    # Check for problematic characters
    printable_count = sum(1 for c in chars if c.isprintable() or c in '\n\r\t')
    non_printable = vocab_size - printable_count
    if non_printable > 0:
        check("Non-printable chars", "WARN",
              f"{non_printable} non-printable characters in vocabulary",
              "These will still be tokenized but may produce garbled output.")
    else:
        check("Character quality", "PASS", "All characters are printable")

    # Check if datasets have the same character set
    train_chars = set(train_text)
    if val_text:
        val_chars = set(val_text)
        val_only = val_chars - train_chars
        if val_only:
            check("Charset consistency", "WARN",
                  f"{len(val_only)} chars in val.txt not in train.txt",
                  f"Characters: {repr(''.join(sorted(val_only)[:20]))}")
        else:
            check("Charset consistency", "PASS", "val.txt chars ⊆ train.txt chars")

    # Context length check
    if len(train_text) <= context_length:
        check("Context length", "FAIL",
              f"train.txt ({len(train_text)} chars) must be > context_length ({context_length})")
    else:
        ratio = len(train_text) / context_length
        check("Context length", "PASS",
              f"context_length={context_length}, train has {ratio:.0f}x more chars")

    return vocab_size


# ---------------------------------------------------------------------------
# 6. Checkpoint directory
# ---------------------------------------------------------------------------

def check_checkpoints(checkpoint_dir: str) -> None:
    ckpt_path = Path(checkpoint_dir)
    if ckpt_path.exists():
        existing = list(ckpt_path.glob("*.pt"))
        check("Checkpoint dir", "PASS",
              f"'{checkpoint_dir}' exists ({len(existing)} checkpoint(s) found)")
    else:
        try:
            ckpt_path.mkdir(parents=True, exist_ok=True)
            check("Checkpoint dir", "PASS",
                  f"'{checkpoint_dir}' created successfully")
        except Exception as e:
            check("Checkpoint dir", "FAIL",
                  f"Cannot create '{checkpoint_dir}': {e}")


# ---------------------------------------------------------------------------
# 7. Disk space
# ---------------------------------------------------------------------------

def check_disk_space() -> None:
    total, used, free = shutil.disk_usage(".")
    free_gb = free / 1024**3
    total_gb = total / 1024**3
    status = "PASS" if free_gb > 2.0 else ("WARN" if free_gb > 0.5 else "FAIL")
    check("Disk space", status,
          f"{free_gb:.1f} GB free / {total_gb:.1f} GB total",
          "Need ~500MB for checkpoints + logs" if status != "PASS" else "")


# ---------------------------------------------------------------------------
# 8. RAM
# ---------------------------------------------------------------------------

def check_ram() -> None:
    try:
        import psutil
        mem = psutil.virtual_memory()
        total_gb = mem.total / 1024**3
        avail_gb = mem.available / 1024**3
        status = "PASS" if avail_gb > 2.0 else ("WARN" if avail_gb > 1.0 else "FAIL")
        check("System RAM", status,
              f"{avail_gb:.1f} GB available / {total_gb:.1f} GB total")
    except ImportError:
        check("System RAM", "WARN",
              "Cannot check — `psutil` not installed",
              "Install: pip install psutil")


# ---------------------------------------------------------------------------
# 9. Model configuration & estimates
# ---------------------------------------------------------------------------

def check_model_config(
    vocab_size: int,
    n_embd: int,
    n_head: int,
    n_layer: int,
    context_length: int,
    batch_size: int,
    total_vram_gb: float,
) -> None:
    if vocab_size == 0:
        check("Model config", "WARN", "Cannot estimate — vocab_size unknown")
        return

    # Check n_embd divisible by n_head
    if n_embd % n_head != 0:
        check("n_embd/n_head", "FAIL",
              f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
    else:
        check("n_embd/n_head", "PASS",
              f"n_embd={n_embd}, n_head={n_head}, head_dim={n_embd // n_head}")

    # Estimate parameter count
    # Token embedding: vocab_size * n_embd (shared with lm_head, so count once)
    # Position embedding: context_length * n_embd
    # Per block: 4 attention projections (4 * n_embd * n_embd) + 2 LayerNorms (4 * n_embd)
    #           + FFN (2 * n_embd * 4*n_embd) + 2 LayerNorms (4 * n_embd)
    # Final LN: 2 * n_embd
    tok_emb = vocab_size * n_embd
    pos_emb = context_length * n_embd
    per_block = (4 * n_embd * n_embd) + (8 * n_embd * n_embd) + (8 * n_embd)  # attn + ffn + norms
    final_ln = 2 * n_embd
    total_params = tok_emb + pos_emb + (per_block * n_layer) + final_ln

    check("Parameter count", "PASS",
          f"~{total_params:,} estimated parameters ({total_params / 1e6:.2f}M)")

    # Estimate VRAM usage (model + optimizer + gradients + activations)
    # Model params: 4 bytes each (fp32), or 2 bytes (fp16/bf16)
    # Optimizer (AdamW): 2 momentum buffers per param = 8 bytes per param
    # Gradients: 4 bytes per param
    # Activations: rough estimate
    model_bytes = total_params * 4  # fp32
    optimizer_bytes = total_params * 8  # Adam momentum
    gradient_bytes = total_params * 4
    # Activation memory: batch_size * context_length * n_embd * n_layer * ~4 (rough)
    activation_bytes = batch_size * context_length * n_embd * n_layer * 4

    total_vram_needed = (model_bytes + optimizer_bytes + gradient_bytes + activation_bytes) / 1024**3
    # Mixed precision roughly halves model + activation memory
    total_vram_mixed = total_vram_needed * 0.65  # conservative estimate

    check("Estimated VRAM (fp32)", "PASS" if total_vram_needed < total_vram_gb else "WARN",
          f"~{total_vram_needed:.2f} GB")
    check("Estimated VRAM (mixed)", "PASS" if total_vram_mixed < total_vram_gb else "WARN",
          f"~{total_vram_mixed:.2f} GB (with AMP)")

    if total_vram_gb > 0:
        if total_vram_mixed > total_vram_gb:
            check("VRAM fit", "FAIL",
                  f"Model needs ~{total_vram_mixed:.2f} GB but GPU has {total_vram_gb:.2f} GB",
                  "Reduce batch_size, context_length, n_embd, or n_layer.")
        else:
            headroom = total_vram_gb - total_vram_mixed
            check("VRAM fit", "PASS",
                  f"~{headroom:.2f} GB headroom with mixed precision")

    # Estimate checkpoint size
    ckpt_mb = (total_params * 4 + total_params * 8) / 1024**2  # model + optimizer state
    check("Checkpoint size", "PASS", f"~{ckpt_mb:.0f} MB per checkpoint")

    # Estimate model size (inference only)
    model_mb = total_params * 4 / 1024**2
    check("Model size (inference)", "PASS", f"~{model_mb:.0f} MB")


# ---------------------------------------------------------------------------
# 10. Performance estimates
# ---------------------------------------------------------------------------

def estimate_performance(
    train_chars: int,
    vocab_size: int,
    context_length: int,
    batch_size: int,
    num_epochs: int,
    device_name: str,
) -> None:
    if train_chars == 0:
        return

    # Tokens = characters for char-level tokenizer
    total_tokens = train_chars
    steps_per_epoch = max(1, total_tokens // (batch_size * context_length))
    total_steps = steps_per_epoch * num_epochs

    check("Training tokens", "PASS", f"{total_tokens:,} tokens ({total_tokens / 1e6:.1f}M)")
    check("Steps per epoch", "PASS", f"{steps_per_epoch:,}")
    check("Total steps", "PASS", f"{total_steps:,} ({num_epochs} epochs)")

    # Very rough speed estimates based on GPU tier
    device_lower = device_name.lower()
    if "3050" in device_lower:
        tokens_per_sec = 15_000  # rough for RTX 3050 with small model
    elif "3060" in device_lower:
        tokens_per_sec = 25_000
    elif "3070" in device_lower or "3080" in device_lower:
        tokens_per_sec = 40_000
    elif "4090" in device_lower or "a100" in device_lower:
        tokens_per_sec = 100_000
    elif device_name == "cpu":
        tokens_per_sec = 2_000
    else:
        tokens_per_sec = 20_000

    total_tokens_to_process = total_tokens * num_epochs
    est_hours = total_tokens_to_process / tokens_per_sec / 3600
    if est_hours < 1:
        est_str = f"{est_hours * 60:.0f} minutes"
    else:
        est_str = f"{est_hours:.1f} hours"

    check("Est. tokens/sec", "PASS", f"~{tokens_per_sec:,} (rough estimate for {device_name})")
    check("Est. training time", "PASS", est_str)


# ---------------------------------------------------------------------------
# 11. Logs directory
# ---------------------------------------------------------------------------

def check_logs_dir() -> None:
    logs_path = Path("logs")
    if not logs_path.exists():
        try:
            logs_path.mkdir(parents=True, exist_ok=True)
            check("Logs directory", "PASS", "'logs/' created")
        except Exception as e:
            check("Logs directory", "WARN", f"Cannot create 'logs/': {e}")
    else:
        check("Logs directory", "PASS", "'logs/' exists")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MiniGPT training environment.")
    parser.add_argument("--train_file", type=str, default="train.txt")
    parser.add_argument("--val_file", type=str, default="val.txt")
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    print()
    print("=" * 72)
    print("  MiniGPT — PRE-TRAINING ENVIRONMENT VERIFICATION")
    print("=" * 72)
    print(f"  Platform: {platform.system()} {platform.release()}")
    print(f"  CWD:      {os.getcwd()}")
    print("=" * 72)
    print()

    # Run all checks
    check_python()
    torch_mod = check_torch()
    total_vram, device_name = check_gpu(torch_mod)
    train_chars, val_chars = check_dataset(args.train_file, args.val_file)
    vocab_size = check_tokenizer(args.train_file, args.val_file, args.context_length)
    check_checkpoints(args.checkpoint_dir)
    check_disk_space()
    check_ram()
    check_logs_dir()
    check_model_config(
        vocab_size=vocab_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        context_length=args.context_length,
        batch_size=args.batch_size,
        total_vram_gb=total_vram,
    )
    estimate_performance(
        train_chars=train_chars,
        vocab_size=vocab_size,
        context_length=args.context_length,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        device_name=device_name,
    )

    # Print results
    print()
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_warn = sum(1 for r in results if r.status == "WARN")
    n_fail = sum(1 for r in results if r.status == "FAIL")

    for r in results:
        print(r)

    print()
    print("=" * 72)
    print(f"  RESULTS:  {n_pass} passed  |  {n_warn} warnings  |  {n_fail} failures")
    print("=" * 72)

    if n_fail > 0:
        print("\n  ✗ CRITICAL issues detected — training will NOT work.")
        print("    Fix the FAIL items above before starting training.\n")
        sys.exit(1)
    elif n_warn > 0:
        print("\n  ⚠ Warnings detected — training will likely work but review above.\n")
        sys.exit(2)
    else:
        print("\n  ✓ All checks passed — ready to train!\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
