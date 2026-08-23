"""
=============================================================================
model.py — Upgraded Transformer Architecture (Production-Quality MiniGPT v2)
=============================================================================

This file upgrades the original MiniGPT architecture with:

  1. RMSNorm      — Faster normalization (no mean subtraction)
  2. RoPE         — Rotary Positional Embeddings (relative position, infinite context)
  3. SwiGLU       — Gated feed-forward (better gradient flow, used in LLaMA)
  4. PyTorch SDPA — Scaled Dot-Product Attention (Flash Attention when hardware supports it)
  5. KV Cache     — Cached Key/Value tensors for O(1) per-step inference
  6. Weight tying — Input embedding ↔ LM head (saves 30-40% params at small scale)

BACKWARD COMPATIBILITY
-----------------------
The checkpoint format is extended. Old character-tokenizer checkpoints from
main.py can still be loaded via the compatibility layer in inference.py.
The new model.py config uses ModelConfig from model_configs.py which is a
superset of the original GPTConfig dataclass fields.

ARCHITECTURAL MATH
-------------------

RMSNorm:
    y = x / RMS(x) * weight,  where RMS(x) = sqrt(mean(x^2) + ε)
    Removes mean-centering → ~15% faster than LayerNorm. No bias term needed.

RoPE (Rotary Positional Embedding):
    For Q/K head_dim vectors: apply a rotation matrix by angle θ_i = pos / (10000^(2i/head_dim))
    This encodes *relative* position: <Q_m, K_n> depends only on (m - n), not m or n alone.
    → Generalize to unseen sequence lengths, better length extrapolation.

SwiGLU:
    FFN(x) = SiLU(W_gate(x)) ⊙ W_up(x),  then W_down(...)
    The gate learns to selectively amplify useful features.
    SiLU(x) = x * sigmoid(x) — smooth, non-zero gradient everywhere.
    Used in PaLM, LLaMA, Mistral, Gemma.

PyTorch SDPA:
    torch.nn.functional.scaled_dot_product_attention(Q, K, V, attn_mask, dropout, is_causal)
    Automatically selects Flash Attention 2 kernel on Ampere+ GPUs (A100, 3080+),
    or efficient chunked attention on older hardware. Always numerically equivalent.

KV Cache:
    During autoregressive decoding, keys and values for positions 0..t-1 are
    identical at every step t. Cache them once, only compute for position t.
    → Reduces per-step complexity from O(T²) to O(T), critical for long generation.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_configs import ModelConfig


# =============================================================================
# RMSNorm
# =============================================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    WHY: Standard LayerNorm computes both mean and variance, then shifts.
    RMSNorm skips mean subtraction — empirically the re-centering adds little
    value at cost of extra compute. This makes RMSNorm ~15% faster than
    LayerNorm while achieving identical or better training stability in practice.
    Used in: LLaMA, Mistral, Gemma, Falcon.

    Formula: y_i = x_i / RMS(x) * γ_i
    where   RMS(x) = sqrt( (1/n) Σ x_i² + ε )
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # learnable scale (no bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS along last dim, normalize, then scale
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        x_norm = x.float() / rms
        return (x_norm * self.weight).to(x.dtype)


# =============================================================================
# Rotary Positional Embeddings (RoPE)
# =============================================================================

def _precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0
                            ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cosine and sine values for RoPE rotation.

    For each pair of dimensions (2i, 2i+1) in a head of dimension head_dim,
    the rotation frequency is:  θ_i = 1 / (theta ^ (2i / head_dim))

    This creates a geometric series of frequencies — low-index dims rotate
    fast (fine-grained position), high-index dims rotate slow (coarse position).
    Packing both scales into the same head vector allows the attention mechanism
    to simultaneously compare both fine and coarse positional relationships.

    Returns:
        cos_cached: (max_seq_len, head_dim/2)  — cosines at each position
        sin_cached: (max_seq_len, head_dim/2)  — sines at each position
    """
    # Frequencies: shape (head_dim // 2,)
    i = torch.arange(0, head_dim, 2, dtype=torch.float32)
    freqs = 1.0 / (theta ** (i / head_dim))

    # Positions: shape (max_seq_len,)
    t = torch.arange(max_seq_len, dtype=torch.float32)

    # Outer product: (max_seq_len, head_dim // 2)
    angles = torch.outer(t, freqs)

    cos = angles.cos()  # (max_seq_len, head_dim // 2)
    sin = angles.sin()  # (max_seq_len, head_dim // 2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary position embeddings to a Q or K tensor.

    RoPE rotates pairs of dimensions in the head vector by position-dependent
    angles. For adjacent pairs (x_1, x_2), the rotation is:
        (x_1 * cos - x_2 * sin,
         x_1 * sin + x_2 * cos)

    Crucially, when we compute the dot product Q·K after RoPE, the result
    depends only on (position_q - position_k), not on their absolute values.
    This is what gives RoPE length-generalization properties.

    Args:
        x:   (B, n_head, T, head_dim)
        cos: (T, head_dim // 2)  — precomputed from current sequence positions
        sin: (T, head_dim // 2)

    Returns:
        Rotated tensor of same shape as x.
    """
    B, H, T, D = x.shape
    assert D % 2 == 0, "head_dim must be even for RoPE"

    # Split into even/odd pairs along head_dim
    x1 = x[..., 0::2]  # (B, H, T, D/2)
    x2 = x[..., 1::2]  # (B, H, T, D/2)

    # Broadcast cos/sin from (T, D/2) to (1, 1, T, D/2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    s = sin[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)

    # Apply rotation
    x_rot_1 = x1 * c - x2 * s
    x_rot_2 = x1 * s + x2 * c

    # Interleave back: stack along new dim then reshape
    rotated = torch.stack([x_rot_1, x_rot_2], dim=-1)  # (B, H, T, D/2, 2)
    rotated = rotated.reshape(B, H, T, D)               # (B, H, T, D)
    return rotated.to(x.dtype)


# =============================================================================
# SwiGLU Feed-Forward Network
# =============================================================================

class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU (Swish-Gated Linear Unit) Feed-Forward Network.

    WHY: Standard GPT FFN: Linear → GELU → Linear (2 matrices).
    SwiGLU uses THREE linear projections:
        gate_proj:  x → gate vectors (then SiLU activation applied)
        up_proj:    x → content vectors (linear, no activation)
        down_proj:  gate ⊙ content → output  (element-wise product)

    The gating allows the network to suppress irrelevant features multiplicatively,
    rather than via learned weights that must fight activations. SiLU (Sigmoid
    Linear Unit = x * sigmoid(x)) is smooth and avoids dead neurons that plague ReLU.

    Used in: Google PaLM, Meta LLaMA / LLaMA-2 / LLaMA-3, Mistral, Gemma, Phi-2.

    Hidden dim convention: LLaMA uses (8/3) * n_embd (rounded to multiple of 256),
    but for simplicity we use 4 * n_embd here to preserve weight-count parity with the
    original GELU FFN.

    FFN dimensions:
        input:   (B, T, n_embd)
        hidden:  (B, T, 4*n_embd)  — after gate and up projections
        output:  (B, T, n_embd)    — after down projection
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        # Calculate hidden_dim using ffn_mult and align to multiple of 256
        mult = getattr(config, "ffn_mult", 4.0)
        hidden_dim = int(mult * config.n_embd)
        hidden_dim = ((hidden_dim + 255) // 256) * 256
        
        self.gate_proj = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.up_proj   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.down_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout   = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate: SiLU-activated selection mask
        gate = F.silu(self.gate_proj(x))
        # up: unactivated content features
        up   = self.up_proj(x)
        # element-wise gate: suppress irrelevant features
        return self.dropout(self.down_proj(gate * up))


class GELUFeedForward(nn.Module):
    """Standard GELU FFN (GPT-2 style). Kept for backward compatibility."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1     = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.fc2     = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.gelu(self.fc1(x))))


# =============================================================================
# Causal Self-Attention with SDPA + KV Cache
# =============================================================================

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with:
      - Optional RoPE applied to Q and K
      - PyTorch scaled_dot_product_attention (SDPA) for Flash Attention acceleration
      - KV Cache for O(1) per-step inference

    SDPA:
        torch.nn.functional.scaled_dot_product_attention automatically selects:
            * FlashAttention-2 kernel (Ampere+ GPU, head_dim ≤ 256): memory-efficient,
              operates in tiled blocks to avoid materializing full TxT attention matrix.
            * PyTorch C++ Math kernel (fallback): equivalent result, uses full matrix.
        Both paths give identical outputs. Flash path uses ~3x less VRAM.

    KV Cache:
        At inference step t, Q, K, V for position t are projected once.
        K and V at positions 0..t-1 are retrieved from `past_key_values` cache.
        The full attention matrix K_full = [K_cache || K_t], V_full = [V_cache || V_t].
        This eliminates redundant full-forward passes at each step during generation.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head   = config.n_head
        self.n_kv_head = getattr(config, "n_kv_head", None) or config.n_head
        assert self.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"
        
        self.n_embd   = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.num_queries_per_kv = self.n_head // self.n_kv_head
        self.dropout  = config.dropout
        self.use_rope = config.use_rope
        self.use_flash = config.use_flash_attn

        # Separate Q, K, V projections (NOT fused) for GQA support
        self.q_proj   = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=config.bias)
        self.k_proj   = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj   = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        
        # QK Normalization support
        self.use_qk_norm = getattr(config, "use_qk_norm", False)
        if self.use_qk_norm:
            norm_cls = RMSNorm if getattr(config, "use_rmsnorm", True) else nn.LayerNorm
            self.q_norm = norm_cls(self.head_dim)
            self.k_norm = norm_cls(self.head_dim)

        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask — fallback when SDPA is unavailable
        mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer("causal_mask",
                             mask.view(1, 1, config.context_length, config.context_length))

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x:               (B, T, C)  input hidden states
            rope_cos:        (max_T, head_dim/2) precomputed RoPE cosines
            rope_sin:        (max_T, head_dim/2) precomputed RoPE sines
            past_key_value:  (K_cache, V_cache) from previous step for KV caching
            use_cache:       if True, return updated KV cache for next step

        Returns:
            output:          (B, T, C)
            new_kv_cache:    (K, V) tuple if use_cache else None
        """
        B, T, C = x.shape

        # Project to Q, K, V then reshape to (B, head, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Apply QK Normalization
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # ── Apply RoPE to Q and K ──────────────────────────────────────────────
        if self.use_rope and rope_cos is not None and rope_sin is not None:
            # Determine positional offset for KV-cache scenario
            offset = 0
            if past_key_value is not None:
                offset = past_key_value[0].shape[2]  # cached sequence length

            # Build cos/sin slices for the NEW positions only (offset..offset+T-1)
            cos_slice = rope_cos[offset: offset + T]  # (T, head_dim/2)
            sin_slice = rope_sin[offset: offset + T]  # (T, head_dim/2)
            q = _apply_rope(q, cos_slice, sin_slice)
            k = _apply_rope(k, cos_slice, sin_slice)

        # ── Concatenate KV cache from previous steps ───────────────────────────
        if past_key_value is not None:
            k_cache, v_cache = past_key_value
            k = torch.cat([k_cache, k], dim=2)   # (B, n_kv_head, T_cache+T, head_dim)
            v = torch.cat([v_cache, v], dim=2)

        new_kv_cache = (k, v) if use_cache else None

        # ── Repeat keys/values if using GQA/MQA ──────────────────────────────────
        if self.n_kv_head != self.n_head:
            k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v = v.repeat_interleave(self.num_queries_per_kv, dim=1)

        # ── Attention ──────────────────────────────────────────────────────────
        T_full = k.shape[2]  # total key/value length (cache + current)

        # Determine if we need causal masking (only when processing a prompt sequence of T > 1)
        is_causal = (T > 1)

        if self.use_flash:
            # PyTorch SDPA — selects Flash Attention kernel when available.
            attn_dropout_p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=attn_dropout_p,
                is_causal=is_causal
            )
        else:
            # Manual fallback: explicit causal masking
            scale = 1.0 / math.sqrt(self.head_dim)
            att = (q @ k.transpose(-2, -1)) * scale            # (B, n_head, T, T_full)
            if is_causal:
                att = att.masked_fill(
                    self.causal_mask[:, :, :T, :T_full] == 0, float("-inf")
                )
            att = F.softmax(att, dim=-1)
            att = F.dropout(att, p=self.dropout, training=self.training)
            y = att @ v                                         # (B, n_head, T, head_dim)

        # Merge heads: (B, n_head, T, head_dim) → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.out_proj(y))
        return y, new_kv_cache


# =============================================================================
# Transformer Block
# =============================================================================

# =============================================================================
# DeltaNet: Delta-Rule Linear Attention
# =============================================================================

class DeltaNetAttention(nn.Module):
    """
    DeltaNet: Delta-Rule Linear Fast-Weight Programmers (Linear Attention).
    Replaces Softmax attention with an associative recurrent memory update rule:
        S_t = S_{t-1} * (I - beta_t * k_t * k_t^T) + beta_t * v_t * k_t^T
        y_t = S_t * q_t
    Maintains O(1) memory state during generation and O(T) compute without a TxT attention matrix.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.beta_proj = nn.Linear(config.n_embd, self.n_head, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim)
        beta = torch.sigmoid(self.beta_proj(x))

        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        if past_key_value is not None:
            S = past_key_value[0]
        else:
            S = torch.zeros(B, self.n_head, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype)

        outputs = []
        for t in range(T):
            q_t = q[:, t, :, :]
            k_t = k[:, t, :, :]
            v_t = v[:, t, :, :]
            b_t = beta[:, t, :].unsqueeze(-1).unsqueeze(-1)

            recalled = torch.matmul(S, k_t.unsqueeze(-1)).squeeze(-1)
            delta = v_t - recalled
            S = S + b_t * torch.matmul(delta.unsqueeze(-1), k_t.unsqueeze(-2))

            y_t = torch.matmul(S, q_t.unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1).view(B, T, C)
        out = self.dropout(self.out_proj(y))

        new_cache = (S, None) if use_cache else None
        return out, new_cache


class Block(nn.Module):
    """
    One transformer decoder block:
        Norm → Attention (CausalSoftmax or DeltaNet) → Residual
        Norm → FFN                                  → Residual
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        norm_cls = RMSNorm if config.use_rmsnorm else nn.LayerNorm
        self.ln1 = norm_cls(config.n_embd)
        self.ln2 = norm_cls(config.n_embd)

        # Determine attention mechanism (DeltaNet vs CausalSelfAttention)
        is_deltanet = getattr(config, "use_deltanet", False)
        deltanet_layers = getattr(config, "deltanet_layers", None)
        if deltanet_layers is not None:
            is_deltanet = layer_idx in deltanet_layers

        if is_deltanet:
            self.attn = DeltaNetAttention(config)
        else:
            self.attn = CausalSelfAttention(config)

        self.mlp = SwiGLUFeedForward(config) if config.use_swiglu else GELUFeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        attn_out, new_kv = self.attn(
            self.ln1(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


# =============================================================================
# Full GPT Model
# =============================================================================

class GPT(nn.Module):
    """
    Full decoder-only GPT language model (v2 — modern architecture).

    Architecture:
        Token Embedding                  (vocab_size × n_embd)
        [optional Positional Embedding]  (context_length × n_embd)  — only when not using RoPE
        Dropout
        N × TransformerBlock             (RMSNorm + SDPA/RoPE + SwiGLU)
        Final RMSNorm
        LM Head                          (n_embd × vocab_size)  [weight-tied to token embedding]

    Weight tying: input embedding and output projection share the same weight
    matrix — they map between the same vocabulary space. This halves embedding
    parameter count and is a regularizer shown to improve perplexity.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)

        # Learned positional embedding only needed when NOT using RoPE
        if not config.use_rope:
            self.position_embedding = nn.Embedding(config.context_length, config.n_embd)

        self.dropout = nn.Dropout(config.dropout)
        self.blocks  = nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)])

        norm_cls = RMSNorm if config.use_rmsnorm else nn.LayerNorm
        self.ln_f    = norm_cls(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: embedding ↔ lm_head
        self.token_embedding.weight = self.lm_head.weight

        # Precompute RoPE freqs and register as buffers so they move with the model
        if config.use_rope:
            cos, sin = _precompute_rope_freqs(
                head_dim=config.n_embd // config.n_head,
                max_seq_len=config.context_length * 2,  # extra margin for generation
                theta=getattr(config, "rope_theta", 10000.0)
            )
            self.register_buffer("rope_cos", cos)  # (max_seq_len, head_dim/2)
            self.register_buffer("rope_sin", sin)
        else:
            self.rope_cos = None
            self.rope_sin = None

        # Weight initialization
        self.apply(self._init_weights)
        # GPT-2 scaled init for residual-stream-writing projections
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _update_rope_cache(self, seq_len: int, device: torch.device) -> None:
        """Dynamically expand RoPE cache if sequence length exceeds currently precomputed size."""
        current_len = self.rope_cos.shape[0]
        if seq_len > current_len:
            # Determine new size (expand by doubling or to the target length)
            new_len = max(seq_len, current_len * 2)
            
            # Apply NTK scaling if factor > 1.0 or dynamic NTK scaling is needed
            factor = getattr(self.config, "rope_scaling_factor", 1.0)
            base_theta = getattr(self.config, "rope_theta", 10000.0)
            
            # If sequence length is greater than context length, apply NTK-aware scaling dynamically
            if factor > 1.0 or (seq_len > self.config.context_length and factor == 1.0):
                # NTK-Aware scale theta
                scale = seq_len / self.config.context_length
                head_dim = self.config.n_embd // self.config.n_head
                theta = base_theta * (scale ** (head_dim / (head_dim - 2)))
            else:
                theta = base_theta
                
            cos, sin = _precompute_rope_freqs(
                head_dim=self.config.n_embd // self.config.n_head,
                max_seq_len=new_len,
                theta=theta
            )
            # Re-register/update the buffers
            self.register_buffer("rope_cos", cos.to(device), persistent=False)
            self.register_buffer("rope_sin", sin.to(device), persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        """Standard GPT-2-style initialization: small Gaussian weights, zero biases."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple]]]:
        """
        Args:
            idx:             (B, T) integer token ids
            targets:         (B, T) integer targets for next-token prediction, or None
            past_key_values: per-block KV caches from a previous step
            use_cache:       whether to return updated KV caches

        Returns:
            logits:              (B, T, vocab_size)
            loss:                scalar cross-entropy loss, or None
            new_past_key_values: updated KV cache list, or None
        """
        B, T = idx.shape
        device = idx.device

        tok_emb = self.token_embedding(idx)   # (B, T, n_embd)

        if self.config.use_rope:
            x = self.dropout(tok_emb)
            
            # Determine maximum sequence length needed including KV cache
            total_len = T
            if past_key_values is not None and len(past_key_values) > 0:
                total_len += past_key_values[0][0].shape[2]
                
            self._update_rope_cache(total_len, device)
            rope_cos = self.rope_cos
            rope_sin = self.rope_sin
        else:
            positions = torch.arange(T, device=device).unsqueeze(0)
            pos_emb = self.position_embedding(positions)
            x = self.dropout(tok_emb + pos_emb)
            rope_cos = None
            rope_sin = None

        new_past_key_values: List[Tuple] = []
        for i, block in enumerate(self.blocks):
            past_kv = past_key_values[i] if past_key_values else None
            
            if self.training and getattr(self.config, "gradient_checkpointing", False):
                # Helper wrapper for reentrant=False activation checkpointing
                def create_custom_forward(module):
                    def custom_forward(*args):
                        return module(*args)
                    return custom_forward
                
                x, new_kv = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x,
                    rope_cos,
                    rope_sin,
                    past_kv,
                    use_cache,
                    use_reentrant=False
                )
            else:
                x, new_kv = block(
                    x,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    past_key_value=past_kv,
                    use_cache=use_cache,
                )
            if use_cache:
                new_past_key_values.append(new_kv)

        x = self.ln_f(x)
        logits = self.lm_head(x)   # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy over (B*T,) predictions
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        kv_out = new_past_key_values if use_cache else None
        return logits, loss, kv_out

    def count_parameters(self) -> Tuple[int, int]:
        """Returns (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def print_summary(self) -> None:
        """Pretty-print per-submodule parameter breakdown."""
        total, trainable = self.count_parameters()
        print("=" * 72)
        print("MODEL SUMMARY (v2 — RoPE + RMSNorm + SwiGLU + SDPA)")
        print("=" * 72)
        for name, module in self.named_children():
            n = sum(p.numel() for p in module.parameters())
            note = ""
            if name == "lm_head":
                note = "  (tied to token_embedding — 0 unique params)"
            print(f"  {name:22s}  {n:>12,} params{note}")
        print("-" * 72)
        print(f"  {'TOTAL':22s}  {total:>12,} params  ({trainable:,} trainable)")
        cfg = self.config
        print(f"  n_embd={cfg.n_embd}  n_head={cfg.n_head}  n_layer={cfg.n_layer}  "
              f"ctx={cfg.context_length}")
        print(f"  RoPE={cfg.use_rope}  RMSNorm={cfg.use_rmsnorm}  "
              f"SwiGLU={cfg.use_swiglu}  FlashAttn={cfg.use_flash_attn}")
        print("=" * 72)
