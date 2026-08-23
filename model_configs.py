"""
=============================================================================
model_configs.py — Configurable Model Scale Presets
=============================================================================

Defines named configuration presets for scaling the MiniGPT architecture
from 1M to 100M parameters. Each preset only varies:
    - n_embd      (embedding dimension / d_model)
    - n_head      (number of attention heads)
    - n_layer     (number of stacked transformer blocks)
    - context_length (max sequence length)
    - batch_size  (adjusted for VRAM at each scale)
    - learning_rate (scaled down slightly for larger models)

Everything else (RoPE, RMSNorm, SwiGLU, SDPA) is the same architecture.

MATHEMATICAL INTUITION FOR SCALING
------------------------------------
Parameter count for a decoder-only transformer is approximately:
    P ≈ vocab_size * n_embd                    # token embedding (shared w/ lm_head)
      + context_length * n_embd                # positional (if not RoPE)
      + n_layer * (
            4 * n_embd^2                       # Q, K, V, O projections
          + 3 * n_embd * (4 * n_embd)         # SwiGLU gate, up, down projections
          + 2 * n_embd                         # two RMSNorm scales
        )
      + n_embd                                 # final RMSNorm

With RoPE, positional embeddings are removed, saving context_length * n_embd params.

Scaling laws (Chinchilla): the optimal number of training tokens ≈ 20x the number
of parameters. So a 10M model should be trained on ~200M tokens for best results.

RTX 3050 VRAM GUIDANCE (4 GB)
-------------------------------
  1M  params → batch_size=64,  fits easily, fast iteration
  5M  params → batch_size=32,  comfortable
  10M params → batch_size=16,  good headroom
  25M params → batch_size=8,   moderate gradient accumulation needed
  50M params → batch_size=4,   gradient accumulation=8 recommended
  100M params→ batch_size=2,   gradient accumulation=16, bfloat16 required
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """
    Unified configuration for model architecture and training.
    Backward compatible: existing main.py reads these same fields.
    """

    # ── Architecture ───────────────────────────────────────────────────────────
    vocab_size: int = 65            # overwritten after tokenizer build
    context_length: int = 256       # max tokens attended to (block_size)
    n_embd: int = 256               # embedding / residual stream dimension
    n_head: int = 4                 # number of attention heads
    n_kv_head: Optional[int] = None # number of key/value heads for GQA/MQA (None = n_head / MHA)
    n_layer: int = 4                # number of stacked transformer blocks
    dropout: float = 0.1
    bias: bool = False              # biasless for modern transformer efficiency
    ffn_mult: float = 4.0           # FFN width scale multiplier (default 4.0; LLaMA uses 8/3)
    use_qk_norm: bool = False       # Apply RMSNorm to Query and Key projections
    rope_theta: float = 10000.0     # RoPE base frequency
    rope_scaling_factor: float = 1.0 # RoPE context scaling factor (NTK)

    # ── Modern architecture flags ──────────────────────────────────────────────
    use_rope: bool = True           # Rotary Positional Embeddings (replaces learned pos emb)
    use_rmsnorm: bool = True        # RMSNorm instead of LayerNorm
    use_swiglu: bool = True         # SwiGLU FFN instead of GELU FFN
    use_flash_attn: bool = True     # Use PyTorch scaled_dot_product_attention (Flash Attn)
    use_deltanet: bool = False      # DeltaNet Linear Attention (recurrent fast weight associative memory)
    deltanet_layers: Optional[List[int]] = None  # Specific layer indices for DeltaNet (None = all layers if use_deltanet)
    gradient_checkpointing: bool = False  # Trade compute for VRAM (checkpoint transformer blocks)

    # ── Training ───────────────────────────────────────────────────────────────
    batch_size: int = 64
    gradient_accumulation_steps: int = 1    # effective batch = batch_size * accum_steps
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 200
    min_lr_ratio: float = 0.1              # cosine decay floor fraction of learning_rate
    num_epochs: int = 20
    eval_interval: int = 200
    eval_iters: int = 50
    checkpoint_every: int = 500
    early_stopping_patience: int = 5       # Stop training if validation loss doesn't improve

    # ── Runtime ───────────────────────────────────────────────────────────────
    seed: int = 1337
    mixed_precision: bool = True           # FP16/BF16 via torch.amp.autocast
    device: str = "cuda"                   # "cuda" or "cpu"
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "ckpt.pt"
    log_dir: str = "logs"
    use_tensorboard: bool = True

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer_type: str = "char"           # "char" | "bpe" | "tiktoken"
    tiktoken_encoding: str = "gpt2"        # only used when tokenizer_type == "tiktoken"
    bpe_vocab_size: int = 16000             # only used when tokenizer_type == "bpe"
    max_steps: Optional[int] = None


# =============================================================================
# Named scale presets
# =============================================================================

def get_1m_config() -> ModelConfig:
    """
    ~1M parameter model.
    GPT-2 nano equivalent. Context: 256 tokens.
    Trains in minutes on an RTX 3050. Good for experimentation.
    """
    return ModelConfig(
        n_embd=128, n_head=4, n_layer=5, context_length=256,
        batch_size=64, gradient_accumulation_steps=1,
        learning_rate=3e-4, warmup_steps=100, num_epochs=20,
    )


def get_5m_config() -> ModelConfig:
    """
    ~5M parameter model.
    Context: 512 tokens. Requires ~400MB VRAM on RTX 3050.
    Begins to generate coherent English sentences.
    """
    return ModelConfig(
        n_embd=256, n_head=4, n_layer=6, context_length=512,
        batch_size=32, gradient_accumulation_steps=2,
        learning_rate=2e-4, warmup_steps=200, num_epochs=15,
    )


def get_10m_config() -> ModelConfig:
    """
    ~10M parameter model.
    Context: 512 tokens. ~900MB VRAM. Good paragraph coherence.
    Chinchilla optimal: ~200M training tokens.
    """
    return ModelConfig(
        n_embd=384, n_head=6, n_layer=6, context_length=512,
        batch_size=16, gradient_accumulation_steps=4,
        learning_rate=1.5e-4, warmup_steps=400, num_epochs=12,
    )


def get_25m_config() -> ModelConfig:
    """
    ~25M parameter model.
    Context: 1024 tokens. ~2GB VRAM with mixed precision.
    Visible stylistic consistency and longer-range coherence.
    """
    return ModelConfig(
        n_embd=512, n_head=8, n_layer=8, context_length=1024,
        batch_size=8, gradient_accumulation_steps=8,
        learning_rate=1e-4, warmup_steps=800, num_epochs=10,
    )


def get_50m_config() -> ModelConfig:
    """
    ~83M parameter model restored for high-quality BPE training.
    Context: 1024 tokens. Divisible by 12 heads.
    """
    return ModelConfig(
        n_embd=768, n_head=12, n_kv_head=2, n_layer=9, context_length=1024,
        batch_size=4, gradient_accumulation_steps=32,
        learning_rate=1e-4, warmup_steps=2000, num_epochs=3,
        ffn_mult=3.6667, use_qk_norm=True,
    )


def get_100m_config() -> ModelConfig:
    """
    ~100M parameter model.
    Context: 1024 tokens. 4GB VRAM boundary — requires bfloat16 + accum.
    Requires substantial dataset (>2B tokens) for full Chinchilla benefit.
    """
    return ModelConfig(
        n_embd=1024, n_head=16, n_layer=10, context_length=1024,
        batch_size=2, gradient_accumulation_steps=16,
        learning_rate=3e-5, warmup_steps=2000, num_epochs=5,
    )


SCALE_PRESETS = {
    "1m":   get_1m_config,
    "5m":   get_5m_config,
    "10m":  get_10m_config,
    "25m":  get_25m_config,
    "50m":  get_50m_config,
    "100m": get_100m_config,
}


def get_config_for_scale(scale: str) -> ModelConfig:
    """
    Retrieve a named configuration preset.

    Args:
        scale: One of "1m", "5m", "10m", "25m", "50m", "100m".

    Returns:
        A ModelConfig populated for the chosen scale.

    Example:
        >>> cfg = get_config_for_scale("10m")
        >>> print(cfg.n_embd, cfg.n_layer)
        384 6
    """
    key = scale.lower().strip()
    if key not in SCALE_PRESETS:
        raise ValueError(
            f"Unknown scale '{scale}'. Valid options: {list(SCALE_PRESETS.keys())}"
        )
    return SCALE_PRESETS[key]()


def estimate_parameters(cfg: ModelConfig, actual_vocab_size: int = None) -> int:
    """
    Estimate the total trainable parameter count for a given ModelConfig.

    Uses RoPE (no positional embedding table) and SwiGLU (3 matrices per FFN block)
    when those flags are set.

    Args:
        cfg:               A ModelConfig.
        actual_vocab_size: Override vocab_size for estimation (e.g. after tokenizer build).

    Returns:
        Estimated number of parameters as an int.
    """
    V = actual_vocab_size or cfg.vocab_size
    E = cfg.n_embd
    L = cfg.n_layer

    tok_emb = V * E                          # shared with lm_head (not counted twice)
    pos_emb = 0 if cfg.use_rope else cfg.context_length * E

    # Per-block parameters
    # Attention: Q, K, V, O  →  4 * E^2
    attn = 4 * E * E
    # FFN: SwiGLU has gate + up + down, standard GELU has up + down
    ffn = (3 * E * (4 * E)) if cfg.use_swiglu else (2 * E * (4 * E))
    # Norms: RMSNorm has only scale (1 param per dim), LayerNorm has scale + bias (2 per dim)
    norm_params = 2 * E if cfg.use_rmsnorm else 4 * E  # 2 norms per block
    per_block = attn + ffn + norm_params

    final_norm = E  # single final norm

    total = tok_emb + pos_emb + (per_block * L) + final_norm
    return total


def print_config_summary(cfg: ModelConfig, actual_vocab_size: int = None) -> None:
    """Pretty-print a summary of the model configuration and parameter estimates."""
    est_params = estimate_parameters(cfg, actual_vocab_size)
    print("=" * 68)
    print("MODEL CONFIGURATION SUMMARY")
    print("=" * 68)
    print(f"  Architecture:  n_embd={cfg.n_embd}, n_head={cfg.n_head}, "
          f"n_layer={cfg.n_layer}")
    print(f"  Context:       {cfg.context_length} tokens")
    print(f"  Vocab size:    {actual_vocab_size or cfg.vocab_size}")
    print(f"  Estimated params: ~{est_params:,} ({est_params/1e6:.2f}M)")
    print(f"  Flags:         RoPE={cfg.use_rope}, RMSNorm={cfg.use_rmsnorm}, "
          f"SwiGLU={cfg.use_swiglu}, FlashAttn={cfg.use_flash_attn}")
    print(f"  Training:      batch={cfg.batch_size} x accum={cfg.gradient_accumulation_steps}"
          f" (eff={cfg.batch_size * cfg.gradient_accumulation_steps})")
    print(f"  LR:            {cfg.learning_rate:.2e} → "
          f"{cfg.learning_rate * cfg.min_lr_ratio:.2e} (cosine)")
    print(f"  Mixed prec:    {cfg.mixed_precision}, Tokenizer: {cfg.tokenizer_type}")
    print("=" * 68)
