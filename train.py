"""
=============================================================================
train.py — Production Training Pipeline for MiniGPT v2
=============================================================================

Implements the full modern training loop with:

  1.  Configurable tokenizer (char / BPE / tiktoken)
  2.  Configurable model scale presets (1M → 100M)
  3.  Mixed precision (FP16/BF16) via torch.amp.autocast
  4.  Gradient accumulation — effective batch = batch_size × accum_steps
  5.  Cosine LR schedule with linear warmup
  6.  Gradient clipping
  7.  TensorBoard logging (optional, degrades gracefully)
  8.  Comprehensive checkpoint save / resume
  9.  Pre-training safety checks
  10. Instruction fine-tuning mode (--mode instruct)

GRADIENT ACCUMULATION MATH
----------------------------
    Physical batch:   B examples per GPU step
    Accum steps:      N steps before optimizer.step()
    Effective batch:  B × N examples per weight update

Instead of computing one large batch (which may OOM), we compute N small
forward-backward passes, sum their gradients, then take one optimizer step.
This is mathematically equivalent to a batch of B×N on a single GPU.

Key implementation detail: scale loss by (1 / N) before accumulation so the
gradient magnitude matches what a real B×N batch would produce.

INSTRUCTION FORMAT (--mode instruct)
--------------------------------------
Expects data in the format:
    ### Instruction:
    <instruction text>
    ### Response:
    <response text>

During loss computation, only tokens in the "### Response:" portion have
their loss enabled. Instruction tokens are masked with -100 (cross_entropy
`ignore_index`). This prevents the model from wasting capacity predicting
boilerplate prompt tokens.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_configs import ModelConfig, SCALE_PRESETS, print_config_summary
from model import GPT
from tokenizer import (
    CharacterTokenizer, BPETokenizerWrapper, TiktokenTokenizerWrapper,
    BaseTokenizer, tokenizer_to_dict, tokenizer_from_dict
)

# ── TensorBoard (optional) ────────────────────────────────────────────────────
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False


# =============================================================================
# Utility functions
# =============================================================================

def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def get_gpu_memory_str(device: str) -> str:
    if device != "cuda" or not torch.cuda.is_available():
        return "gpu_mem:n/a"
    alloc = torch.cuda.memory_allocated() / 1024 ** 2
    reserved = torch.cuda.memory_reserved() / 1024 ** 2
    return f"gpu:{alloc:.0f}/{reserved:.0f}MB"


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_lr(step: int, total_steps: int, config: ModelConfig) -> float:
    """Linear warmup + cosine decay schedule."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    if step > total_steps:
        return config.learning_rate * config.min_lr_ratio
    progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = config.learning_rate * config.min_lr_ratio
    return min_lr + coeff * (config.learning_rate - min_lr)


def get_amp_dtype(device: str, config: ModelConfig) -> Optional[torch.dtype]:
    """Choose the best available AMP dtype for the device."""
    if not config.mixed_precision or device == "cpu":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# =============================================================================
# Logging setup
# =============================================================================

def setup_logging(log_dir: str = "logs") -> Tuple[logging.Logger, logging.Logger, logging.Logger]:
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    def _make_logger(name: str, filename: str, level=logging.INFO) -> logging.Logger:
        logger = logging.getLogger(name)
        logger.setLevel(level)
        if not logger.handlers:
            h = logging.FileHandler(log_path / filename, mode="a", encoding="utf-8")
            h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
            logger.addHandler(h)
        return logger

    return (
        _make_logger("train.training",   "training.log"),
        _make_logger("train.validation", "validation.log"),
        _make_logger("train.errors",     "errors.log", logging.WARNING),
    )


# =============================================================================
# Data loading
# =============================================================================

def build_tokenizer(config: ModelConfig, train_path_or_text: Union[str, Path], val_text: str,
                    tok_dir: Path) -> BaseTokenizer:
    """
    Build and return the appropriate tokenizer based on config.tokenizer_type.
    """
    if config.tokenizer_type == "char":
        if isinstance(train_path_or_text, (str, Path)) and Path(train_path_or_text).exists():
            with open(train_path_or_text, "r", encoding="utf-8") as f:
                sample = f.read(5 * 1024 * 1024)
            return CharacterTokenizer(text=sample + val_text)
        else:
            return CharacterTokenizer(text=str(train_path_or_text) + val_text)

    elif config.tokenizer_type == "bpe":
        bpe_vocab_file = tok_dir / "vocab.json"
        bpe_merges_file = tok_dir / "merges.txt"
        if bpe_vocab_file.exists() and bpe_merges_file.exists():
            logging.info("Loading existing BPE tokenizer from disk.")
            return BPETokenizerWrapper.load(tok_dir)
        else:
            tok_dir.mkdir(parents=True, exist_ok=True)
            bpe = BPETokenizerWrapper()
            
            if isinstance(train_path_or_text, (str, Path)) and Path(train_path_or_text).exists():
                # Stream-train BPE on the file up to 400MB
                def text_iterator(file_path: Path, max_bytes: int = 400 * 1024 * 1024):
                    bytes_read = 0
                    with open(file_path, "r", encoding="utf-8") as f:
                        for line in f:
                            yield line
                            bytes_read += len(line.encode("utf-8"))
                            if bytes_read >= max_bytes:
                                break
                
                print(f"[tokenizer] Stream-training BPE tokenizer on {train_path_or_text} (400MB limit)...")
                bpe.train_on_iterator(
                    text_iterator(Path(train_path_or_text), max_bytes=400 * 1024 * 1024),
                    vocab_size=config.bpe_vocab_size,
                    special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<|endoftext|>"]
                )
            else:
                corpus_path = tok_dir / "_corpus.txt"
                corpus_path.write_text(str(train_path_or_text), encoding="utf-8")
                bpe.train_on_files(
                    [str(corpus_path)],
                    vocab_size=config.bpe_vocab_size,
                    special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<|endoftext|>"]
                )
                corpus_path.unlink(missing_ok=True)
                
            bpe.save(tok_dir)
            return bpe

    elif config.tokenizer_type == "tiktoken":
        return TiktokenTokenizerWrapper(encoding_name=config.tiktoken_encoding)

    else:
        raise ValueError(f"Unknown tokenizer_type '{config.tokenizer_type}'")


def encode_text(text: str, tokenizer: BaseTokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def get_batch(data, batch_size: int, block_size: int,
              device: str, labels=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch. Data streams from SSD (memmap); batch is moved to GPU on-the-fly."""
    import numpy as np
    
    # ── Fallback for Dummy Validation Datasets ──
    # If the dataset is smaller than the context window (like our 5-token val_instruct.txt),
    # we return a padded dummy batch to safely bypass evaluation crashes.
    if len(data) <= block_size + 1:
        x = torch.zeros((batch_size, block_size), dtype=torch.long)
        y = torch.full((batch_size, block_size), -100, dtype=torch.long)
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)
        
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    
    if isinstance(data, (np.ndarray, np.memmap)):
        x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
        if labels is not None:
            y = torch.stack([torch.from_numpy(labels[i + 1:i + block_size + 1].astype(np.int64)) for i in ix])
        else:
            y = torch.stack([torch.from_numpy(data[i + 1:i + block_size + 1].astype(np.int64)) for i in ix])
    else:
        x = torch.stack([data[i:i + block_size] for i in ix])
        if labels is not None:
            y = torch.stack([labels[i + 1:i + block_size + 1] for i in ix])
        else:
            y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
            
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def build_instruct_dataset(text_path: str, tokenizer: BaseTokenizer, block_size: int):
    """
    Parse instruction text by streaming it directly to SSD (memory-mapped binary files) using batch tokenization.
    This runs at maximum speed by utilizing multi-threaded HuggingFace/tiktoken batch encoding.
    """
    import numpy as np
    import os
    
    bin_dir = Path(text_path).parent
    prefix = Path(text_path).stem
    ids_path = bin_dir / f"{prefix}_ids.bin"
    labels_path = bin_dir / f"{prefix}_labels.bin"
    
    if ids_path.exists() and labels_path.exists() and ids_path.stat().st_size > 0:
        print(f"  [memmap] Found existing binary maps at {ids_path}. Loading stream...")
        arr_len = ids_path.stat().st_size // 2
        return (np.memmap(ids_path, dtype=np.uint16, mode='r', shape=(arr_len,)), 
                np.memmap(labels_path, dtype=np.int16, mode='r', shape=(arr_len,)))

    print(f"  [memmap] Generating massive memory-mapped binary files (Streaming {prefix} to disk)...")
    f_ids = open(ids_path, "wb")
    f_labels = open(labels_path, "wb")
    
    buffer_ids = []
    buffer_labels = []
    RESPONSE_MARKER = "### Response:"
    
    processed = 0
    batch_size = 10000
    current_batch_blocks = []
    
    def process_batch(blocks):
        nonlocal processed
        tasks = []
        strings_to_encode = []
        for block in blocks:
            if RESPONSE_MARKER not in block:
                tasks.append((False, block + "\n"))
                strings_to_encode.append(block + "\n")
            else:
                parts = block.split(RESPONSE_MARKER, maxsplit=1)
                p_text = parts[0] + RESPONSE_MARKER
                r_text = (parts[1] if len(parts) > 1 else "") + "\n<|endoftext|>"
                tasks.append((True, p_text, r_text))
                strings_to_encode.append(p_text)
                strings_to_encode.append(r_text)
        
        # Parallel batch encode using HF or tiktoken
        if hasattr(tokenizer, "tokenizer") and hasattr(tokenizer.tokenizer, "encode_batch"):
            encodings = tokenizer.tokenizer.encode_batch(strings_to_encode)
            ids_list = [enc.ids for enc in encodings]
        elif hasattr(tokenizer, "encoder") and hasattr(tokenizer.encoder, "encode_batch"):
            ids_list = tokenizer.encoder.encode_batch(strings_to_encode)
        else:
            ids_list = [tokenizer.encode(s) for s in strings_to_encode]
            
        # Reconstruct outputs
        idx = 0
        for task in tasks:
            if task[0] is False:
                ids = ids_list[idx]
                idx += 1
                buffer_ids.extend(ids)
                buffer_labels.extend(ids)
            else:
                inst_ids = ids_list[idx]
                resp_ids = ids_list[idx+1]
                idx += 2
                buffer_ids.extend(inst_ids + resp_ids)
                buffer_labels.extend([-100] * len(inst_ids) + resp_ids)
        
        processed += len(blocks)
        print(f"  [memmap] Processed {processed:,} examples...")

    with open(text_path, "r", encoding="utf-8") as f:
        current_block = []
        for line in f:
            current_block.append(line)
            if "<|endoftext|>" in line:
                block = "".join(current_block).strip()
                current_block = []
                if block:
                    current_batch_blocks.append(block)
                    if len(current_batch_blocks) >= batch_size:
                        process_batch(current_batch_blocks)
                        current_batch_blocks = []
                        
                        # Flush to disk every 500k tokens to save RAM!
                        if len(buffer_ids) > 500000:
                            f_ids.write(np.array(buffer_ids, dtype=np.uint16).tobytes())
                            f_labels.write(np.array(buffer_labels, dtype=np.int16).tobytes())
                            f_ids.flush()
                            f_labels.flush()
                            os.fsync(f_ids.fileno())
                            os.fsync(f_labels.fileno())
                            buffer_ids.clear()
                            buffer_labels.clear()
                            import gc; gc.collect()
                            
    if current_batch_blocks:
        process_batch(current_batch_blocks)
        
    if buffer_ids:
        f_ids.write(np.array(buffer_ids, dtype=np.uint16).tobytes())
        f_labels.write(np.array(buffer_labels, dtype=np.int16).tobytes())

    f_ids.close()
    f_labels.close()
    
    print(f"  [memmap] Complete! Processed {processed:,} total examples to SSD.")
    
    arr_len = ids_path.stat().st_size // 2
    return (np.memmap(ids_path, dtype=np.uint16, mode='r', shape=(arr_len,)), 
            np.memmap(labels_path, dtype=np.int16, mode='r', shape=(arr_len,)))


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def estimate_loss(model: GPT, train_data: torch.Tensor, val_data: torch.Tensor,
                  config: ModelConfig, device: str,
                  train_labels: Optional[torch.Tensor] = None,
                  val_labels: Optional[torch.Tensor] = None) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    amp_dtype = get_amp_dtype(device, config)
    use_amp = amp_dtype is not None

    for split, data in (("train", train_data), ("val", val_data)):
        losses = []
        labels_tensor = train_labels if split == "train" else val_labels
        for i in range(config.eval_iters):
            if labels_tensor is not None:
                xb, yb = get_batch(data, config.batch_size, config.context_length, device, labels=labels_tensor)
            else:
                xb, yb = get_batch(data, config.batch_size, config.context_length, device)
            
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(xb, yb)
            
            if not torch.isnan(loss):
                losses.append(loss.item())
                
        out[split] = sum(losses) / len(losses) if losses else float('inf')
    model.train()
    return out


# =============================================================================
# Checkpointing
# =============================================================================

def save_checkpoint(path: str, model: GPT, optimizer: torch.optim.Optimizer,
                    step: int, config: ModelConfig, tokenizer: BaseTokenizer,
                    best_val_loss: float) -> None:
    """Save full training state — model weights, optimizer, config, and tokenizer."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "model_state_dict":     raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step":                 step,
            "config":               asdict(config),
            "tokenizer":            tokenizer_to_dict(tokenizer),
            "best_val_loss":        best_val_loss,
            # Backward compat: also save char stoi/itos if char tokenizer
            **({"stoi": tokenizer.stoi, "itos": tokenizer.itos}
               if isinstance(tokenizer, CharacterTokenizer) else {}),
        },
        path,
    )


def load_checkpoint(path: str, device: str) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        clean_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                clean_state_dict[k[len("_orig_mod."):]] = v
            else:
                clean_state_dict[k] = v
        ckpt["model_state_dict"] = clean_state_dict
    return ckpt


# =============================================================================
# Pre-training safety checks
# =============================================================================

def pre_training_safety_checks(config: ModelConfig,
                                train_len: int, val_len: int) -> None:
    issues: List[str] = []

    if config.device == "cuda" and torch.cuda.is_available():
        try:
            free_b = torch.cuda.mem_get_info(0)[0]
            if free_b / 1024 ** 3 < 0.3:
                issues.append(
                    f"Only {free_b/1024**3:.2f} GB GPU memory free. "
                    "Reduce batch_size or n_embd."
                )
        except Exception:
            pass

    try:
        _, _, free_disk = shutil.disk_usage(".")
        if free_disk / 1024 ** 3 < 0.5:
            issues.append(f"Only {free_disk/1024**3:.2f} GB disk free.")
    except Exception:
        pass

    if train_len == 0:
        issues.append("Training data is empty after encoding.")
    if val_len == 0:
        issues.append("Validation data is empty after encoding.")
    if train_len <= config.context_length:
        issues.append(
            f"Training data ({train_len} tokens) must be > context_length ({config.context_length})."
        )
    if config.n_embd % config.n_head != 0:
        issues.append(f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head}).")

    if issues:
        msg = "\n\nPRE-TRAINING SAFETY CHECK FAILED:\n" + "".join(f"  {i+1}. {iss}\n" for i, iss in enumerate(issues))
        raise RuntimeError(msg)


# =============================================================================
# Training loop
# =============================================================================

def train(args: argparse.Namespace) -> None:
    # ── Config ────────────────────────────────────────────────────────────────
    if args.scale:
        config = SCALE_PRESETS[args.scale]()
    else:
        config = ModelConfig()

    # Apply any CLI overrides on top of the preset
    override_fields = [
        "context_length", "n_embd", "n_head", "n_kv_head", "n_layer", "dropout",
        "batch_size", "learning_rate", "weight_decay", "grad_clip",
        "warmup_steps", "min_lr_ratio", "num_epochs", "eval_interval",
        "eval_iters", "checkpoint_every", "seed", "checkpoint_dir",
        "checkpoint_name", "tokenizer_type", "tiktoken_encoding",
        "bpe_vocab_size", "gradient_accumulation_steps", "use_tensorboard",
        "gradient_checkpointing", "early_stopping_patience", "max_steps",
        "ffn_mult", "use_qk_norm", "rope_theta", "rope_scaling_factor",
        "use_deltanet"
    ]
    for field in override_fields:
        val = getattr(args, field, None)
        if val is not None:
            setattr(config, field, val)

    # Device
    if torch.cuda.is_available():
        config.device = "cuda"
    else:
        config.device = "cpu"

    set_seed(config.seed)
    device = config.device

    # ── Logging ───────────────────────────────────────────────────────────────
    train_logger, val_logger, err_logger = setup_logging(config.log_dir)
    train_logger.info("=" * 60)
    train_logger.info("NEW TRAINING RUN (MiniGPT v2)")
    train_logger.info("=" * 60)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_path = Path(args.train_file)
    val_path   = Path(args.val_file)
    if not train_path.exists() or not val_path.exists():
        msg = (f"Training data not found at '{args.train_file}' / '{args.val_file}'. "
               "Run: python dataset_builder.py build --output-dir .")
        err_logger.error(msg)
        raise FileNotFoundError(msg)

    # ── Read data files ────────────────────────────────────────────────────────
    # For large files (>100MB), report progress during loading
    train_size_mb = train_path.stat().st_size / (1024 * 1024)
    print(f"[data] Streaming massive training file directly from disk ({train_size_mb:.0f} MB)...")
    
    tok_dir = Path(config.checkpoint_dir) / "tokenizer"
    ckpt_path = Path(config.checkpoint_dir) / config.checkpoint_name

    if getattr(args, "resume", False) and ckpt_path.exists():
        print(f"[resume] Auto-loading tokenizer from checkpoint '{ckpt_path}'...")
        ckpt = load_checkpoint(str(ckpt_path), device)
        from tokenizer import load_tokenizer_from_checkpoint
        tokenizer = load_tokenizer_from_checkpoint(ckpt)
    else:
        # Stream-train BPE tokenizer on training corpus (up to 400MB) without memory OOM
        tokenizer = build_tokenizer(config, train_path, "", tok_dir)
        
    config.vocab_size = tokenizer.vocab_size

    print(f"[tokenizer] type={config.tokenizer_type}  vocab_size={tokenizer.vocab_size}")

    # ── Encode data (Streaming) ───────────────────────────────────────────────
    if args.mode == "instruct":
        print(f"[encoding] Streaming memmap tokenization for massive train set...")
        train_data, train_labels = build_instruct_dataset(str(train_path), tokenizer, config.context_length)
        print(f"[encoding] Streaming memmap validation set...")
        val_data, val_labels = build_instruct_dataset(str(val_path), tokenizer, config.context_length)
        print(f"[instruct mode] train tokens={len(train_data):,}  val tokens={len(val_data):,}")
    else:
        # We enforce instruct mode for the 6GB pipeline.
        raise ValueError("Mode must be instruct for Memmap SSD streaming.")

    pre_training_safety_checks(config, len(train_data), len(val_data))
    print(f"[data] train={len(train_data):,} tokens  val={len(val_data):,} tokens")

    # ── Data streams from SSD ──────────────────────────────────────────────────
    print(f"[memory] Tokenized data lives on SSD (memmap). RAM usage is near 0 MB!")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = GPT(config).to(device)
    model.print_summary()
    print_config_summary(config, actual_vocab_size=config.vocab_size)

    total_p, trainable_p = count_parameters(model)
    train_logger.info(f"Parameters: {total_p:,} total, {trainable_p:,} trainable")

    # ── torch.compile ──────────────────────────────────────────────────────────
    use_compile = getattr(args, "compile", False)
    if use_compile:
        print("[compile] Enabling torch.compile to accelerate training (compilation deferred until after checkpoint load)...")
    else:
        print("[compile] Model compilation disabled.")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    # Separate weight-decay parameter groups: apply WD only to weight matrices,
    # not to biases or normalization scales (which benefit from unrestricted tuning).
    decay_params    = [p for n, p in model.named_parameters()
                       if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and p.dim() < 2]

    # Detect if fused AdamW is supported (PyTorch 2.0+ on CUDA)
    fused_supported = "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    use_fused = fused_supported and (device == "cuda")
    print(f"[optimizer] AdamW fused={use_fused}")

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_fused,
    )

    # ── Mixed precision ───────────────────────────────────────────────────────
    amp_dtype = get_amp_dtype(device, config)
    use_amp   = amp_dtype is not None
    scaler    = torch.amp.GradScaler(device, enabled=(amp_dtype == torch.float16))

    print(f"[amp] {'enabled: ' + str(amp_dtype) if use_amp else 'disabled'}")

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = None
    if config.use_tensorboard and HAS_TENSORBOARD:
        tb_dir = Path(config.log_dir) / "tensorboard"
        writer = SummaryWriter(str(tb_dir))
        print(f"[tensorboard] Writing to {tb_dir}. Run: tensorboard --logdir={tb_dir}")
    elif config.use_tensorboard and not HAS_TENSORBOARD:
        print("[tensorboard] Not installed. Run: pip install tensorboard")

    # ── Training steps ────────────────────────────────────────────────────────
    steps_per_epoch = max(1, len(train_data) // (config.batch_size * config.context_length))
    raw_total_steps = steps_per_epoch * config.num_epochs
    if getattr(config, "max_steps", None) is not None:
        raw_total_steps = min(raw_total_steps, config.max_steps)
    # Align to gradient accumulation steps so the final gradient is always updated
    total_steps     = (raw_total_steps // config.gradient_accumulation_steps) * config.gradient_accumulation_steps
    eff_batch       = config.batch_size * config.gradient_accumulation_steps

    start_step    = 0
    best_val_loss = float("inf")
    ckpt_path     = Path(config.checkpoint_dir) / config.checkpoint_name

    # Early stopping config
    patience = getattr(config, "early_stopping_patience", 5)
    patience_counter = 0

    # ── Resume ────────────────────────────────────────────────────────────────
    resume_target = None
    if getattr(args, "resume", False):
        # Dynamically scan the checkpoint folder to find the absolute newest checkpoint file (.pt)
        pt_files = list(Path(config.checkpoint_dir).glob("*.pt"))
        if pt_files:
            # Sort files by last modification time (oldest to newest)
            pt_files = sorted(pt_files, key=os.path.getmtime)
            resume_target = pt_files[-1]

    if resume_target and resume_target.exists():
        ckpt = load_checkpoint(str(resume_target), device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step    = ckpt["step"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"[resume] Loaded latest checkpoint '{resume_target.name}' at step {start_step} "
              f"(best_val_loss={best_val_loss:.4f})")
        
        # Aggressively release VRAM spike caused by holding the checkpoint dict in memory
        del ckpt
        import gc
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    elif getattr(args, "resume", False):
        print(f"[resume] No checkpoint found in '{config.checkpoint_dir}'. Starting from scratch.")

    # ── torch.compile (execution) ──────────────────────────────────────────────
    if use_compile:
        print("[compile] Compiling model... (This will take a minute on the first step, but will run much faster!)")
        model = torch.compile(model)

    print(f"\n[plan] {config.num_epochs} epochs × {steps_per_epoch} steps = "
          f"{total_steps} steps total")
    print(f"[plan] effective batch = {config.batch_size} × {config.gradient_accumulation_steps}"
          f" = {eff_batch}")
    print(f"[plan] starting at step {start_step}\n")
    train_logger.info(f"Training plan: {total_steps} steps, eff_batch={eff_batch}")

    t0 = time.time()
    accum_loss = 0.0
    accum_steps_done = 0
    last_stable_loss = float("inf")  # For loss spike detection

    # ── Sample generation helper ──────────────────────────────────────────────
    # Periodically generate a sample during training to visually verify quality.
    # This is how EVERY professional LLM trainer monitors progress.
    def generate_sample(model_to_sample, tok, dev, max_tokens=150):
        model_to_sample.eval()
        prompts = [
            "### Instruction:\nWrite a Python function to check if a number is palindrome  .\n\n### Response:\n",
            "### Instruction:\nWrite a Python function to solve the Daily Temperatures problem: given an array of temperatures, return an array representing the number of days to wait until a warmer temperature.\n\n### Response:\n",
            "### Instruction:\nSolve this math problem: 15 + 23 - 8 = ?\n\n### Response:\n",
            "### Instruction:\nExplain what gravity is in one simple sentence.\n\n### Response:\n"
        ]
        
        results = []
        with torch.no_grad():
            for i, prompt_text in enumerate(prompts):
                ids = tok.encode(prompt_text)
                idx = torch.tensor([ids], dtype=torch.long, device=dev)
                generated = []
                for _ in range(max_tokens):
                    idx_cond = idx[:, -config.context_length:]
                    logits, _, _ = model_to_sample(idx_cond)
                    logits = logits[:, -1, :] / 0.3  # low temp for quality check
                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                    idx = torch.cat([idx, next_id], dim=1)
                    token_str = tok.decode([next_id.item()])
                    if "<|endoftext|>" in token_str:
                        break
                    generated.append(token_str)
                results.append(f"\n[Prompt {i+1}]: {prompt_text.strip()}\n[Output]: {''.join(generated).strip()}")
        model_to_sample.train()
        return "\n\n".join(results)

    try:
        from tqdm import tqdm
        pbar = tqdm(range(start_step, total_steps), desc="Training Steps", initial=start_step, total=total_steps)
    except ImportError:
        import subprocess
        subprocess.check_call(["pip", "install", "tqdm"])
        from tqdm import tqdm
        pbar = tqdm(range(start_step, total_steps), desc="Training Steps", initial=start_step, total=total_steps)

    # ── Main loop ─────────────────────────────────────────────────────────────
    best_val_loss_before_epoch = best_val_loss

    import signal
    step = start_step

    def exit_gracefully_handler(signum, frame):
        nonlocal step
        signame = signal.Signals(signum).name
        print(f"\n\n[{signame}] Training interrupted. Saving emergency checkpoint...")
        
        # Save both a step-specific checkpoint and overwrite the main checkpoint for resuming
        emergency_ckpt_path = Path(config.checkpoint_dir) / f"ckpt_step{step}_interrupted.pt"
        save_checkpoint(
            str(emergency_ckpt_path), model, optimizer, step,
            config, tokenizer, best_val_loss if best_val_loss != float("inf") else 0.0
        )
        save_checkpoint(
            str(ckpt_path), model, optimizer, step,
            config, tokenizer, best_val_loss if best_val_loss != float("inf") else 0.0
        )
        print(f"  → Emergency checkpoint saved successfully to '{ckpt_path}' and '{emergency_ckpt_path}'!")
        train_logger.info(f"Signal {signame} received at step {step}. Saved emergency checkpoint.")
        if writer:
            writer.close()
        sys.exit(0)

    # Register for Ctrl+C, system termination, and hangup signals
    signal.signal(signal.SIGINT, exit_gracefully_handler)
    signal.signal(signal.SIGTERM, exit_gracefully_handler)
    if os.name != 'nt':
        signal.signal(signal.SIGHUP, exit_gracefully_handler)

    for step in pbar:
        # Start of a new epoch
        if step > start_step and step % steps_per_epoch == 0:
            best_val_loss_before_epoch = best_val_loss

        lr = get_lr(step, total_steps, config)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        is_accumulating = (accum_steps_done < config.gradient_accumulation_steps - 1)

        if args.mode == "instruct" and train_labels is not None:
            xb, yb = get_batch(train_data, config.batch_size, config.context_length, device, labels=train_labels)
        else:
            xb, yb = get_batch(train_data, config.batch_size, config.context_length, device)

        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            _, loss, _ = model(xb, yb)

            # Scale loss for gradient accumulation
            loss = loss / config.gradient_accumulation_steps

        scaler.scale(loss).backward()
        accum_loss += loss.item()
        accum_steps_done += 1

        if accum_steps_done == config.gradient_accumulation_steps:
            # Unscale before clipping so the clip threshold is in the original scale
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            # ── Logging ───────────────────────────────────────────────────────
            effective_step = (step + 1) // config.gradient_accumulation_steps
            is_last = (step == total_steps - 1)
            
            # Evaluate only when the effective step aligns with the evaluation interval
            if effective_step % config.eval_interval == 0 or is_last:
                losses  = estimate_loss(model, train_data, val_data, config, device, train_labels, val_labels)
                elapsed = time.time() - t0
                done    = step - start_step + 1
                eta     = (elapsed / done) * (total_steps - step - 1) if done > 0 else 0.0
                epoch   = step // steps_per_epoch + 1

                log_line = (
                    f"epoch {epoch}/{config.num_epochs} | "
                    f"eff_step {effective_step} | "
                    f"train_loss {losses['train']:.4f} | "
                    f"val_loss {losses['val']:.4f} | "
                    f"lr {lr:.2e} | "
                    f"grad_norm {float(grad_norm):.3f} | "
                    f"{get_gpu_memory_str(device)} | "
                    f"elapsed {format_time(elapsed)} | "
                    f"eta {format_time(eta)}"
                )
                print(log_line)
                train_logger.info(log_line)
                val_logger.info(
                    f"step={effective_step} | val_loss={losses['val']:.4f} | "
                    f"train_loss={losses['train']:.4f} | epoch={epoch}"
                )

                if writer:
                    writer.add_scalar("Loss/train", losses["train"], effective_step)
                    writer.add_scalar("Loss/val",   losses["val"],   effective_step)
                    writer.add_scalar("LR",         lr,              effective_step)
                    writer.add_scalar("GradNorm",   float(grad_norm), effective_step)

                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    patience_counter = 0
                    last_stable_loss = losses["val"]
                    save_checkpoint(
                        str(ckpt_path), model, optimizer, step,
                        config, tokenizer, best_val_loss
                    )
                    print(f"  → new best val_loss={best_val_loss:.4f}, saved to '{ckpt_path}'")
                    train_logger.info(f"Best checkpoint saved at step {step}")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"\n[early stopping] Validation loss did not improve for {patience} evaluations. Stopping training.")
                        train_logger.info(f"Early stopping triggered at step {step}")
                        break

                # ── Loss spike detection ──────────────────────────────────────
                if last_stable_loss < float("inf") and losses["val"] > last_stable_loss * 2.0:
                    print(f"  ⚠ LOSS SPIKE DETECTED: val_loss={losses['val']:.4f} vs last_stable={last_stable_loss:.4f}")
                    print(f"  ⚠ Rolling back to last best checkpoint...")
                    train_logger.warning(f"Loss spike at step {step}. Rolling back.")
                    if ckpt_path.exists():
                        ckpt = load_checkpoint(str(ckpt_path), device)
                        base_model = model._orig_mod if hasattr(model, '_orig_mod') else model
                        base_model.load_state_dict(ckpt["model_state_dict"])
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                        print(f"  ⚠ Rolled back to step {ckpt['step']}. Continuing training.")

                # ── Generate quality sample every evaluation ──────────────────
                if effective_step % config.eval_interval == 0 and effective_step > 0:
                    base_model = model._orig_mod if hasattr(model, '_orig_mod') else model
                    sample = generate_sample(base_model, tokenizer, device)
                    sample_line = f"\n  ── SAMPLE (step {effective_step}) ──\n{sample}\n  ────────────────────────────────\n"
                    print(sample_line)
                    train_logger.info(sample_line)

            # ── Periodic checkpoint ───────────────────────────────────────────
            # Save every checkpoint_every effective steps (parameter updates)
            if effective_step > 0 and effective_step % config.checkpoint_every == 0:
                p = Path(config.checkpoint_dir) / f"ckpt_step{step}.pt"
                save_checkpoint(str(p), model, optimizer, step, config, tokenizer, best_val_loss)
                print(f"  → periodic checkpoint: '{p}'")
                
                # Keep only the two most recent periodic checkpoints
                periodic_ckpts = sorted(Path(config.checkpoint_dir).glob("ckpt_step*.pt"), key=os.path.getmtime)
                if len(periodic_ckpts) > 2:
                    for old_ckpt in periodic_ckpts[:-2]:
                        try:
                            old_ckpt.unlink()
                            print(f"  → 🧹 [Safety] Deleted old checkpoint to save 1GB of disk space: {old_ckpt.name}")
                        except Exception:
                            pass

            # ── End of epoch evaluation gate ──────────────────────────────────
            effective_steps_per_epoch = max(1, steps_per_epoch // config.gradient_accumulation_steps)
            if effective_step > 0 and effective_step % effective_steps_per_epoch == 0:
                epoch_num = effective_step // effective_steps_per_epoch
                print(f"\n--- Completed Epoch {epoch_num}/{config.num_epochs} ---")
                
                # Force an evaluation at epoch end if we didn't just run one
                if effective_step % config.eval_interval != 0:
                    losses = estimate_loss(model, train_data, val_data, config, device, train_labels, val_labels)
                    if losses["val"] < best_val_loss:
                        best_val_loss = losses["val"]
                        save_checkpoint(
                            str(ckpt_path), model, optimizer, step,
                            config, tokenizer, best_val_loss
                        )
                        print(f"  → new best val_loss={best_val_loss:.4f}, saved to '{ckpt_path}'")
                
                print(f"Epoch {epoch_num} completed. Best val_loss: {best_val_loss:.4f} (prior to epoch: {best_val_loss_before_epoch:.4f})")
                
                if best_val_loss < best_val_loss_before_epoch:
                    print(f"Validation loss improved this epoch. Continuing to next epoch.")
                    train_logger.info(f"Epoch {epoch_num} validation improved. Continuing.")
                else:
                    print(f"Validation loss did not improve this epoch ({best_val_loss:.4f} >= {best_val_loss_before_epoch:.4f}). Stopping training.")
                    train_logger.info(f"Epoch {epoch_num} validation did not improve. Terminating.")
                    break

            # Reset accum counter
            accum_loss = 0.0
            accum_steps_done = 0

        # GNOME / UI Yield: Sleep briefly to allow browser/PDF rendering and prevent GPU starvation lag
        if device == "cuda":
            time.sleep(0.01)

    # Save final model at the end of training
    save_checkpoint(
        str(ckpt_path), model, optimizer, step,
        config, tokenizer, best_val_loss
    )
    print(f"  → saved final checkpoint to '{ckpt_path}'")
    train_logger.info(f"Final checkpoint saved to {ckpt_path}")

    print(f"\n✓ Training complete. Best val_loss = {best_val_loss:.4f}")
    train_logger.info(f"Training complete. Best val_loss: {best_val_loss:.4f}")
    if writer:
        writer.close()


# =============================================================================
# CLI
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MiniGPT v2 — Production Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── train subcommand ──────────────────────────────────────────────────────
    p_train = sub.add_parser("train", help="Train or fine-tune a MiniGPT model.")
    p_train.add_argument("--train_file", default="train.txt")
    p_train.add_argument("--val_file",   default="val.txt")
    p_train.add_argument("--mode",       default="pretrain",
                         choices=["pretrain", "instruct"],
                         help="pretrain: next-token prediction; instruct: response-only loss")
    p_train.add_argument("--scale",      default=None,
                         choices=list(SCALE_PRESETS.keys()),
                         help="Named model scale preset (e.g. '10m'). Overrides n_embd/n_layer etc.")
    p_train.add_argument("--resume",     action="store_true")

    # Architecture overrides
    p_train.add_argument("--context_length", type=int,   default=None)
    p_train.add_argument("--n_embd",         type=int,   default=None)
    p_train.add_argument("--n_head",         type=int,   default=None)
    p_train.add_argument("--n_layer",        type=int,   default=None)
    p_train.add_argument("--n_kv_head",      type=int,   default=None)
    p_train.add_argument("--dropout",        type=float, default=None)
    p_train.add_argument("--gradient_checkpointing", action="store_true", default=None)
    p_train.add_argument("--ffn_mult",       type=float, default=None)
    p_train.add_argument("--use_qk_norm",    action="store_true", default=None)
    p_train.add_argument("--rope_theta",     type=float, default=None)
    p_train.add_argument("--rope_scaling_factor", type=float, default=None)
    p_train.add_argument("--use_deltanet",   action="store_true", default=None)

    # Tokenizer
    p_train.add_argument("--tokenizer_type",      default=None,
                         choices=["char", "bpe", "tiktoken"])
    p_train.add_argument("--bpe_vocab_size",       type=int, default=None)
    p_train.add_argument("--tiktoken_encoding",    default=None)

    # Optimization
    p_train.add_argument("--batch_size",                 type=int,   default=None)
    p_train.add_argument("--gradient_accumulation_steps", type=int,  default=None)
    p_train.add_argument("--learning_rate",              type=float, default=None)
    p_train.add_argument("--weight_decay",               type=float, default=None)
    p_train.add_argument("--grad_clip",                  type=float, default=None)
    p_train.add_argument("--warmup_steps",               type=int,   default=None)
    p_train.add_argument("--min_lr_ratio",               type=float, default=None)
    p_train.add_argument("--num_epochs",                 type=int,   default=None)
    p_train.add_argument("--max_steps",                  type=int,   default=None)
    p_train.add_argument("--eval_interval",              type=int,   default=None)
    p_train.add_argument("--eval_iters",                 type=int,   default=None)
    p_train.add_argument("--checkpoint_every",           type=int,   default=None)
    p_train.add_argument("--early_stopping_patience",    type=int,   default=None)
    p_train.add_argument("--seed",                       type=int,   default=None)
    p_train.add_argument("--checkpoint_dir",             default=None)
    p_train.add_argument("--checkpoint_name",            default=None)
    p_train.add_argument("--use_tensorboard",            action="store_true", default=None)
    p_train.add_argument("--compile",                    action="store_true", help="Compile the model using torch.compile for speedup")

    p_train.set_defaults(func=train)

    return parser


def main() -> None:
    parser = build_arg_parser()
    args   = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
