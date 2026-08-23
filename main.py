"""
=============================================================================
MiniGPT — an educational, from-scratch, decoder-only GPT language model
=============================================================================

WHAT THIS FILE IS
------------------
A single, self-contained PyTorch implementation of a GPT-style transformer
(~1,000,000 parameters by default), built entirely from primitive layers
(nn.Linear, nn.Embedding, nn.Parameter) with NO reliance on external GPT
libraries, no HuggingFace `transformers`, no Trainer/Lightning/DeepSpeed/
accelerate, and no pretrained weights. Every mechanism a GPT needs —
embeddings, attention, feed-forward blocks, causal masking, training loop,
checkpointing, and sampling — is written out by hand and commented so that
reading top-to-bottom teaches you how GPT models actually work internally.

WHY IT'S SHAPED THIS WAY
-------------------------
The architecture follows the same overall design as GPT-2: pre-norm
transformer blocks, learned positional embeddings, and weight tying between
the input embedding and the output projection. This is the most well-studied
and stable GPT recipe, which makes it the best reference point for learning.

REQUIREMENTS
------------
    pip install torch

USAGE
-----
This script does NOT ship with a dataset. Provide your own plain text files
named `train.txt` and `val.txt` in the working directory (or point to other
paths with --train_file / --val_file), then:

    # Train from scratch
    python main.py train

    # Resume training from the last checkpoint
    python main.py train --resume

    # Override any hyperparameter from the CLI, e.g. to scale the model up
    python main.py train --n_embd 384 --n_layer 6 --n_head 6 --num_epochs 10

    # Generate text from a trained checkpoint
    python main.py generate --prompt "Once upon a time" --max_new_tokens 300 --stream

The default hyperparameters are chosen to land at roughly 1M parameters for
a typical character-level vocabulary (~60-100 unique characters). The exact
same code scales to 5M/25M/100M+ parameters simply by changing --n_embd,
--n_head, --n_layer, and --context_length on the command line — nothing in
the architecture is hard-coded to a particular size.
=============================================================================
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# SECTION 1: CONFIGURATION
# =============================================================================
#
# Every architectural and training knob lives in one dataclass. Dataclasses
# give us type-checked, self-documenting configuration objects "for free" —
# no boilerplate __init__, and the object can be trivially serialized to a
# dict (via `asdict`) for saving inside a checkpoint.


@dataclass
class GPTConfig:
    """
    Central configuration object for the MiniGPT model and its training run.

    Changing n_embd / n_head / n_layer / context_length is *all* that is
    needed to scale this exact architecture from ~1M parameters up to
    100M+ parameters. Everything downstream (attention, feed-forward,
    parameter counting) reads its sizes from this object.
    """

    # --- Data / vocabulary --------------------------------------------------
    # vocab_size is a placeholder here — the real value is always overwritten
    # at runtime once the character tokenizer has scanned the training text,
    # because the true vocabulary size depends on the dataset's contents.
    vocab_size: int = 65
    context_length: int = 128  # a.k.a. "block_size": max tokens attended over

    # --- Architecture ---------------------------------------------------
    n_embd: int = 128   # embedding dimension, a.k.a. d_model
    n_head: int = 4     # number of attention heads
    n_layer: int = 5    # number of stacked transformer blocks
    dropout: float = 0.1
    bias: bool = True   # whether Linear/LayerNorm layers carry a bias term

    # --- Optimization --------------------------------------------------
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1  # cosine decay floor, as a fraction of learning_rate

    # --- Training schedule -----------------------------------------------
    num_epochs: int = 20
    eval_interval: int = 100    # run a validation estimate every N steps
    eval_iters: int = 50        # batches averaged together for that estimate
    checkpoint_every: int = 200  # steps between periodic (non-best) checkpoints

    # --- Runtime ---------------------------------------------------------
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    seed: int = 1337
    mixed_precision: bool = True
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "ckpt.pt"


# =============================================================================
# SECTION 2: UTILITY FUNCTIONS
# =============================================================================


def set_seed(seed: int) -> None:
    """
    Seed every source of randomness we touch (Python's `random` and PyTorch's
    CPU/GPU generators). Reproducibility matters for debugging: if a training
    run behaves strangely, we need to be able to re-run the *exact* same
    sequence of batches and initializations to isolate the cause.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_parameters, trainable_parameters) for a module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_time(seconds: float) -> str:
    """Format a duration in seconds as a compact human-readable string."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def get_gpu_memory_str(device: str) -> str:
    """Report current GPU memory usage, or a placeholder when running on CPU."""
    if device != "cuda" or not torch.cuda.is_available():
        return "gpu_mem n/a"
    allocated = torch.cuda.memory_allocated() / 1024 ** 2
    reserved = torch.cuda.memory_reserved() / 1024 ** 2
    return f"gpu_mem {allocated:.0f}/{reserved:.0f}MB"


def get_lr(step: int, total_steps: int, config: GPTConfig) -> float:
    """
    Linear-warmup + cosine-decay learning rate schedule.

    WHY a warmup: at the very start of training, the model's weights are
    randomly initialized and gradients can be large/noisy. Taking a big
    optimizer step immediately can push the model into a bad region of the
    loss landscape it never recovers from. Linearly ramping the learning
    rate up over the first `warmup_steps` steps lets the model "settle" first.

    WHY cosine decay afterwards: rather than using a constant learning rate
    (which under-converges) or a hard step-decay (which is abrupt), a smooth
    cosine curve gradually reduces the step size as training progresses,
    letting the model make large updates early and fine, precise updates
    later — empirically this converges to lower loss than a flat schedule.
    """
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    if step > total_steps:
        return config.learning_rate * config.min_lr_ratio
    decay_ratio = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0 smoothly
    min_lr = config.learning_rate * config.min_lr_ratio
    return min_lr + coeff * (config.learning_rate - min_lr)


def print_model_summary(model: "GPT", config: GPTConfig) -> None:
    """Print a per-submodule parameter breakdown and the model's total size."""
    print("=" * 72)
    print("MODEL SUMMARY")
    print("=" * 72)
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        note = "  (shared with lm_head)" if name == "token_embedding" else ""
        note = "  (tied to token_embedding, adds 0 unique params)" if name == "lm_head" else note
        print(f"  {name:20s} {n_params:>14,d} params{note}")
    total, trainable = count_parameters(model)
    print("-" * 72)
    print(f"  {'TOTAL (deduplicated)':20s} {total:>14,d} params  ({trainable:,} trainable)")
    print(f"  context_length={config.context_length}  n_embd={config.n_embd}  "
          f"n_head={config.n_head}  n_layer={config.n_layer}")
    print(f"  vocab_size={config.vocab_size}  device={config.device}")
    print("=" * 72)


# =============================================================================
# SECTION 3: TOKENIZER
# =============================================================================


class CharTokenizer:
    """
    The simplest possible tokenizer: every unique character in the training
    corpus becomes one token. This keeps the vocabulary tiny (usually under
    100 tokens for English text), which is exactly why it's the standard
    choice for small educational language models — a larger vocabulary
    (like a BPE tokenizer would produce) would need a much bigger embedding
    table, working against our goal of a genuinely small, understandable
    ~1M-parameter model.
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size: int = len(chars)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> List[int]:
        """Map a string to a list of integer token ids."""
        return [self.stoi[c] for c in s]

    def decode(self, ids: List[int]) -> str:
        """Map a list of integer token ids back to a string."""
        return "".join(self.itos[i] for i in ids)

    @classmethod
    def from_vocab(cls, stoi: Dict[str, int], itos: Dict[int, str]) -> "CharTokenizer":
        """Reconstruct a tokenizer from a saved vocabulary (e.g. from a checkpoint)."""
        obj = cls.__new__(cls)
        obj.stoi = stoi
        obj.itos = itos
        obj.vocab_size = len(stoi)
        return obj


# =============================================================================
# SECTION 4: MODEL ARCHITECTURE
# =============================================================================


class LayerNorm(nn.Module):
    """
    Manual Layer Normalization.

    WHY LayerNorm exists: as signals pass through many stacked layers, their
    scale and distribution can drift wildly (too large, too small, wildly
    varying between examples), which makes gradients unstable and training
    slow or divergent. LayerNorm re-centers and re-scales each token's
    feature vector to zero mean / unit variance (then applies a learned
    scale `weight` and shift `bias`), giving every layer a consistent,
    well-behaved input distribution to work with regardless of what came
    before. Unlike BatchNorm, it normalizes across the *feature* dimension
    of a single example rather than across the batch, which is what makes
    it suitable for sequence models: it works identically whether batch
    size is 1 or 1000, and doesn't leak information between sequences in
    a batch.
    """

    def __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention, implemented from the ground
    up: separate Q/K/V projections, manual score computation, manual
    scaling, manual causal masking, manual softmax, and a manual output
    projection. No `nn.MultiheadAttention` is used anywhere.

    WHY attention is calculated at all: a language model must decide, for
    each position, *which other positions in the sequence are relevant* to
    predicting the next token. A fixed-size recurrent state (like an RNN)
    forces all history through one bottleneck vector. Attention instead lets
    every token directly look at every earlier token and learn a weighting
    over them — this is what allows transformers to model long-range
    dependencies so much more effectively.

    WHY scaling by sqrt(head_dim): the raw dot product Q·K grows in
    magnitude with the dimensionality of Q and K (the sum of `head_dim`
    independent products). Without correcting for this, scores would grow
    larger as we increase head_dim, pushing the softmax into a region where
    its gradient is nearly zero (extremely peaked distributions), which
    stalls learning. Dividing by sqrt(head_dim) keeps the pre-softmax score
    variance roughly constant regardless of head_dim.

    WHY masking is required: this is a *decoder-only* / autoregressive
    model — at position t it must predict token t+1 using only tokens
    0..t. If attention could see future tokens, the model could "cheat" by
    copying the answer directly from the input during training, and would
    be unusable for actual left-to-right generation (where future tokens
    don't exist yet). The causal mask sets all attention scores for
    "future" positions to -infinity before the softmax, so they receive
    exactly zero probability.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Separate learned linear projections for queries, keys, and values.
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Projects the concatenated per-head outputs back into model space.
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular matrix of 1s: causal_mask[i, j] == 1 iff j <= i.
        # Registered as a buffer (not a parameter) so it moves with
        # `.to(device)` calls but is never updated by the optimizer.
        mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer("causal_mask", mask.view(1, 1, config.context_length, config.context_length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, embedding dim

        # Project to Q/K/V, then reshape (B, T, C) -> (B, n_head, T, head_dim)
        # so every head can attend independently in parallel.
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Raw attention scores: how much does each query position "match"
        # each key position, for every head. Shape: (B, n_head, T, T).
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Block out attention to future positions before the softmax.
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        # Softmax turns scores into a probability distribution over the
        # positions each query is allowed to attend to.
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Weighted sum of value vectors according to the attention
        # distribution, then merge heads back into a single embedding.
        y = att @ v  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_dropout(self.out_proj(y))
        return y


class FeedForward(nn.Module):
    """
    The position-wise feed-forward network applied after attention in every
    block: Linear -> GELU -> Linear.

    WHY the hidden layer expands to 4x n_embd: attention is good at mixing
    *information between positions*, but it is a purely linear recombination
    of value vectors (before the output projection) — it cannot introduce
    new non-linear features. The feed-forward block is where per-token
    non-linear processing happens. Expanding to a wider intermediate
    dimension (the GPT-2 convention is 4x) gives the network more capacity
    to compute richer intermediate features before compressing back down to
    n_embd, in the same spirit as a wide hidden layer in any ordinary MLP.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """
    One transformer block: LayerNorm -> Attention -> residual add,
    followed by LayerNorm -> FeedForward -> residual add.

    WHY residual (skip) connections exist: stacking many layers naively
    makes gradients shrink or explode as they're back-propagated through
    each one (the vanishing/exploding gradient problem), which makes deep
    networks hard or impossible to train well. A residual connection
    `x = x + sublayer(x)` gives the gradient a direct, unobstructed path
    (the "+x" term) back to earlier layers, alongside the path through the
    sublayer. This means each block only has to learn a *correction* to
    its input rather than having to reproduce the input itself, which in
    practice makes very deep transformer stacks trainable.

    WHY LayerNorm is applied *before* the sublayer (pre-norm) rather than
    after: pre-norm keeps the residual "highway" (the `x +` path) completely
    free of normalization, so gradients flow through it unchanged all the
    way back to the embedding layer. This is more stable at initialization
    and is the convention used by GPT-2 and virtually all modern decoder
    transformers.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Nucleus (top-p) filtering: keep the smallest set of highest-probability
    tokens whose cumulative probability just exceeds `top_p`, and mask out
    everything else (set to -inf so softmax assigns it zero probability).
    This adapts the candidate pool size to the model's confidence at each
    step — a very peaked distribution keeps only 1-2 tokens, a flat/unsure
    distribution keeps many — unlike top-k, which always keeps a fixed count.
    """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    sorted_mask = cumulative_probs > top_p
    # Always keep at least the single most likely token.
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False

    mask = sorted_mask.scatter(-1, sorted_indices, sorted_mask)
    return logits.masked_fill(mask, float("-inf"))


class GPT(nn.Module):
    """
    The full decoder-only GPT language model:

        token embedding + positional embedding
            -> dropout
            -> N stacked transformer Blocks
            -> final LayerNorm
            -> linear LM head (tied to the token embedding weights)

    WHY weight tying (sharing weights between the input token embedding and
    the output LM head): the token embedding maps token id -> vector, and
    the LM head maps vector -> distribution over token ids — these are
    conceptually inverse operations over the *same* vocabulary space, so it
    is natural for them to share one weight matrix rather than learn two
    independent (vocab_size x n_embd) matrices. This roughly halves the
    parameter count spent on the (often vocab_size-dominated) embedding
    layer, which for a deliberately tiny model like this one is a
    significant fraction of the total budget, and empirically also acts as
    a helpful regularizer.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.context_length, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: point the embedding's weight at the same tensor as
        # the LM head's weight, so they are always identical and only
        # trained once.
        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # GPT-2 style scaled init: residual-stream-writing projections
        # (attention output projection, and the second feed-forward layer)
        # are initialized with a smaller std, scaled down by the number of
        # layers. Without this, the variance of the residual stream would
        # grow with depth (since every block adds to it), destabilizing
        # deep stacks.
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        """Standard GPT-2-style initialization: small Gaussian weights, zero biases."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        idx:     (B, T) integer token ids
        targets: (B, T) integer token ids to predict (idx shifted by 1), or None

        Returns (logits, loss). loss is None when targets is None (inference).
        """
        B, T = idx.shape
        assert T <= self.config.context_length, (
            f"sequence length {T} exceeds context_length {self.config.context_length}"
        )

        positions = torch.arange(0, T, device=idx.device).unsqueeze(0)  # (1, T)
        tok_emb = self.token_embedding(idx)         # (B, T, n_embd)
        pos_emb = self.position_embedding(positions)  # (1, T, n_embd), broadcasts over B

        x = self.dropout(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy over the flattened (B*T) predictions. This is
            # the standard "predict the next token" language modeling loss:
            # it measures how much probability mass the model assigned to
            # the actual next token, averaged over every position.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def _sample_next(
        self,
        idx: torch.Tensor,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        greedy: bool,
    ) -> torch.Tensor:
        """Compute the model's distribution over the next token and sample from it."""
        idx_cond = idx[:, -self.config.context_length:]  # crop to the context window
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-8)  # only need the last position

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        if top_p is not None:
            logits = top_p_filter(logits, top_p)

        probs = F.softmax(logits, dim=-1)
        if greedy:
            idx_next = torch.argmax(probs, dim=-1, keepdim=True)
        else:
            idx_next = torch.multinomial(probs, num_samples=1)
        return idx_next

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        greedy: bool = False,
    ) -> torch.Tensor:
        """Autoregressively generate `max_new_tokens` tokens and return the full sequence."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_next = self._sample_next(idx, temperature, top_k, top_p, greedy)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        greedy: bool = False,
    ):
        """Same as `generate`, but yields one new token id at a time as it's produced."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_next = self._sample_next(idx, temperature, top_k, top_p, greedy)
            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next.item()


# =============================================================================
# SECTION 5: DATA LOADING
# =============================================================================


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample a random batch of (input, target) sequence pairs from `data`.

    For each example, x = data[i : i+block_size] and y = data[i+1 : i+block_size+1]
    — i.e. y is x shifted one position to the right, so at every position t
    the model is trained to predict the token that actually comes next.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    config: GPTConfig,
    device: str,
) -> Dict[str, float]:
    """
    Average the loss over several randomly-sampled batches for both the
    train and validation splits. A single batch's loss is noisy; averaging
    `eval_iters` of them gives a much more stable estimate to log and to
    base "is this the best checkpoint so far" decisions on.
    """
    model.eval()
    out: Dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(config.eval_iters)
        for i in range(config.eval_iters):
            xb, yb = get_batch(data, config.batch_size, config.context_length, device)
            _, loss = model(xb, yb)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# =============================================================================
# SECTION 6: CHECKPOINTING
# =============================================================================


def save_checkpoint(
    path: str,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: GPTConfig,
    tokenizer: CharTokenizer,
    best_val_loss: float,
) -> None:
    """
    Save everything needed to exactly resume training or run inference later:
    model weights, optimizer state (momentum buffers etc.), the current step,
    the full config, and the tokenizer's vocabulary (so decoding is possible
    without needing the original training text again).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "config": asdict(config),
            "stoi": tokenizer.stoi,
            "itos": tokenizer.itos,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(path: str, device: str) -> dict:
    """Load a raw checkpoint dictionary from disk onto the given device."""
    return torch.load(path, map_location=device, weights_only=False)


# =============================================================================
# SECTION 7: TRAINING
# =============================================================================


def build_config_from_args(args: argparse.Namespace) -> GPTConfig:
    """Construct a GPTConfig, applying any CLI overrides on top of the defaults."""
    config = GPTConfig()
    for f in (
        "context_length", "n_embd", "n_head", "n_layer", "dropout", "bias",
        "batch_size", "learning_rate", "weight_decay", "grad_clip",
        "warmup_steps", "min_lr_ratio", "num_epochs", "eval_interval",
        "eval_iters", "checkpoint_every", "seed", "checkpoint_dir", "checkpoint_name",
    ):
        val = getattr(args, f, None)
        if val is not None:
            setattr(config, f, val)
    return config


# ---------------------------------------------------------------------------
# Pre-training safety checks
# ---------------------------------------------------------------------------

def _pre_training_safety_checks(config: GPTConfig, train_data_len: int, val_data_len: int) -> None:
    """
    Run safety checks before training begins. Raises RuntimeError with a
    clear explanation if anything is wrong, rather than crashing mid-training.
    """
    issues: List[str] = []

    # 1. GPU memory check
    if config.device == "cuda" and torch.cuda.is_available():
        try:
            free_mem = torch.cuda.mem_get_info(0)
            free_gb = free_mem[0] / 1024**3
            if free_gb < 0.3:
                issues.append(
                    f"GPU has only {free_gb:.2f} GB free. Training may OOM. "
                    "Close other GPU applications or reduce batch_size."
                )
        except Exception:
            pass  # mem_get_info not available on older CUDA

    # 2. Disk space check
    try:
        total, used, free = shutil.disk_usage(".")
        free_gb = free / 1024**3
        if free_gb < 0.5:
            issues.append(
                f"Only {free_gb:.2f} GB of disk space free. "
                "Checkpoints need ~15-200 MB each."
            )
    except Exception:
        pass

    # 3. Dataset not empty
    if train_data_len == 0:
        issues.append("train.txt is empty (0 tokens after encoding).")
    if val_data_len == 0:
        issues.append("val.txt is empty (0 tokens after encoding).")

    # 4. Dataset large enough for context_length
    if train_data_len <= config.context_length:
        issues.append(
            f"train.txt has only {train_data_len} tokens, but context_length is {config.context_length}. "
            "The dataset must be larger than context_length."
        )
    if val_data_len <= config.context_length:
        issues.append(
            f"val.txt has only {val_data_len} tokens, but context_length is {config.context_length}. "
            "The dataset must be larger than context_length."
        )

    # 5. Configuration validity
    if config.n_embd % config.n_head != 0:
        issues.append(
            f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})."
        )

    if issues:
        msg = "\n\nPRE-TRAINING SAFETY CHECK FAILED:\n"
        for i, issue in enumerate(issues, 1):
            msg += f"  {i}. {issue}\n"
        msg += "\nFix the issues above before starting training.\n"
        raise RuntimeError(msg)


def _setup_logging(log_dir: str = "logs") -> Tuple[logging.Logger, logging.Logger, logging.Logger]:
    """
    Set up file-based logging for training, validation, and errors.
    Returns (training_logger, validation_logger, error_logger).
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Training logger
    train_logger = logging.getLogger("minigpt.training")
    train_logger.setLevel(logging.INFO)
    train_handler = logging.FileHandler(log_path / "training.log", mode="a", encoding="utf-8")
    train_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    train_logger.addHandler(train_handler)

    # Validation logger
    val_logger = logging.getLogger("minigpt.validation")
    val_logger.setLevel(logging.INFO)
    val_handler = logging.FileHandler(log_path / "validation.log", mode="a", encoding="utf-8")
    val_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    val_logger.addHandler(val_handler)

    # Error logger
    err_logger = logging.getLogger("minigpt.errors")
    err_logger.setLevel(logging.WARNING)
    err_handler = logging.FileHandler(log_path / "errors.log", mode="a", encoding="utf-8")
    err_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    err_logger.addHandler(err_handler)

    return train_logger, val_logger, err_logger


def train(args: argparse.Namespace) -> None:
    config = build_config_from_args(args)
    set_seed(config.seed)
    device = config.device

    # Set up file logging
    train_logger, val_logger, err_logger = _setup_logging("logs")
    train_logger.info("=" * 60)
    train_logger.info("NEW TRAINING RUN")
    train_logger.info(f"Config: {asdict(config)}")
    train_logger.info("=" * 60)

    train_path = Path(args.train_file)
    val_path = Path(args.val_file)
    if not train_path.exists() or not val_path.exists():
        err_msg = (
            f"Expected training data at '{args.train_file}' and '{args.val_file}'. "
            "This script intentionally ships without a dataset — place your own "
            "plain-text training and validation files at those paths (or pass "
            "--train_file / --val_file) before running `train`."
        )
        err_logger.error(err_msg)
        raise FileNotFoundError(err_msg)

    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    # Build the vocabulary from both splits combined, so validation text never
    # contains a character the tokenizer has never seen.
    tokenizer = CharTokenizer(train_text + val_text)
    config.vocab_size = tokenizer.vocab_size

    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

    # --- Pre-training safety checks ---
    _pre_training_safety_checks(config, len(train_data), len(val_data))

    if len(train_data) <= config.context_length or len(val_data) <= config.context_length:
        err_msg = (
            "train.txt / val.txt must each contain more characters than "
            f"context_length ({config.context_length})."
        )
        err_logger.error(err_msg)
        raise ValueError(err_msg)

    train_logger.info(f"Dataset: train={len(train_data):,} tokens, val={len(val_data):,} tokens")
    train_logger.info(f"Tokenizer: vocab_size={tokenizer.vocab_size}")

    model = GPT(config).to(device)
    print_model_summary(model, config)

    total_params, trainable_params = count_parameters(model)
    train_logger.info(f"Model: {total_params:,} params ({trainable_params:,} trainable)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )

    use_amp = config.mixed_precision and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    steps_per_epoch = max(1, len(train_data) // (config.batch_size * config.context_length))
    total_steps = steps_per_epoch * config.num_epochs

    start_step = 0
    best_val_loss = float("inf")
    ckpt_path = Path(config.checkpoint_dir) / config.checkpoint_name

    if getattr(args, "resume", False) and ckpt_path.exists():
        checkpoint = load_checkpoint(str(ckpt_path), device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = checkpoint["step"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        resume_msg = f"Resumed from '{ckpt_path}' at step {start_step} (best_val_loss={best_val_loss:.4f})"
        print(resume_msg)
        train_logger.info(resume_msg)
    elif getattr(args, "resume", False):
        msg = f"--resume passed but no checkpoint found at '{ckpt_path}'; starting from scratch."
        print(msg)
        train_logger.info(msg)

    plan_msg = (
        f"Training plan: {config.num_epochs} epochs x {steps_per_epoch} steps/epoch "
        f"= {total_steps} total steps, starting at step {start_step}."
    )
    print(plan_msg)
    train_logger.info(plan_msg)
    t0 = time.time()

    for step in range(start_step, total_steps):
        lr = get_lr(step, total_steps, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(train_data, config.batch_size, config.context_length, device)

        with torch.amp.autocast(device_type=device, enabled=use_amp):
            _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # Gradient clipping: caps the total gradient norm so a single
        # unusually "surprising" batch can't take a destructively large
        # optimizer step and destabilize training.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        is_last_step = step == total_steps - 1
        if step % config.eval_interval == 0 or is_last_step:
            losses = estimate_loss(model, train_data, val_data, config, device)
            elapsed = time.time() - t0
            steps_done = step - start_step + 1
            eta = (elapsed / steps_done) * (total_steps - step - 1) if steps_done > 0 else 0.0
            epoch_num = step // steps_per_epoch + 1

            log_line = (
                f"epoch {epoch_num}/{config.num_epochs} | step {step}/{total_steps} | "
                f"train_loss {losses['train']:.4f} | val_loss {losses['val']:.4f} | "
                f"lr {lr:.2e} | grad_norm {float(grad_norm):.3f} | "
                f"{get_gpu_memory_str(device)} | elapsed {format_time(elapsed)} | "
                f"eta {format_time(eta)}"
            )
            print(log_line)
            train_logger.info(log_line)
            val_logger.info(
                f"step={step} | val_loss={losses['val']:.4f} | "
                f"train_loss={losses['train']:.4f} | epoch={epoch_num}"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(str(ckpt_path), model, optimizer, step, config, tokenizer, best_val_loss)
                ckpt_msg = f"  -> new best val_loss ({best_val_loss:.4f}); checkpoint saved to '{ckpt_path}'"
                print(ckpt_msg)
                train_logger.info(ckpt_msg)

        if step > 0 and step % config.checkpoint_every == 0:
            periodic_path = Path(config.checkpoint_dir) / f"ckpt_step{step}.pt"
            save_checkpoint(str(periodic_path), model, optimizer, step, config, tokenizer, best_val_loss)
            periodic_msg = f"  -> periodic checkpoint saved to '{periodic_path}'"
            print(periodic_msg)
            train_logger.info(periodic_msg)

    final_msg = f"Training complete. Best val_loss: {best_val_loss:.4f}"
    print(final_msg)
    train_logger.info(final_msg)


# =============================================================================
# SECTION 8: TEXT GENERATION (CLI ENTRY POINT)
# =============================================================================


def generate_text(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at '{ckpt_path}'. Train a model first with `python main.py train`."
        )

    checkpoint = load_checkpoint(str(ckpt_path), device="cpu")
    config = GPTConfig(**checkpoint["config"])
    config.device = "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"

    tokenizer = CharTokenizer.from_vocab(checkpoint["stoi"], checkpoint["itos"])

    model = GPT(config).to(config.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint '{ckpt_path}' (step {checkpoint['step']}, "
          f"best_val_loss {checkpoint['best_val_loss']:.4f}) onto {config.device}.")

    prompt_ids = tokenizer.encode(args.prompt) if args.prompt else [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=config.device)

    print("-" * 72)
    if args.stream:
        print(args.prompt, end="", flush=True)
        for token_id in model.generate_stream(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
        ):
            print(tokenizer.itos[token_id], end="", flush=True)
        print()
    else:
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
        )
        print(tokenizer.decode(out[0].tolist()))
    print("-" * 72)


# =============================================================================
# SECTION 9: CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MiniGPT: an educational, from-scratch decoder-only GPT language model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- train subcommand ---------------------------------------------------
    p_train = subparsers.add_parser("train", help="Train a MiniGPT model on train.txt / val.txt.")
    p_train.add_argument("--train_file", type=str, default="train.txt")
    p_train.add_argument("--val_file", type=str, default="val.txt")
    p_train.add_argument("--resume", action="store_true", help="Resume from the last checkpoint.")

    # Architecture overrides — changing these is how you scale the model.
    p_train.add_argument("--context_length", type=int, default=None)
    p_train.add_argument("--n_embd", type=int, default=None)
    p_train.add_argument("--n_head", type=int, default=None)
    p_train.add_argument("--n_layer", type=int, default=None)
    p_train.add_argument("--dropout", type=float, default=None)
    p_train.add_argument("--bias", type=lambda v: v.lower() == "true", default=None)

    # Optimization / schedule overrides.
    p_train.add_argument("--batch_size", type=int, default=None)
    p_train.add_argument("--learning_rate", type=float, default=None)
    p_train.add_argument("--weight_decay", type=float, default=None)
    p_train.add_argument("--grad_clip", type=float, default=None)
    p_train.add_argument("--warmup_steps", type=int, default=None)
    p_train.add_argument("--min_lr_ratio", type=float, default=None)
    p_train.add_argument("--num_epochs", type=int, default=None)
    p_train.add_argument("--eval_interval", type=int, default=None)
    p_train.add_argument("--eval_iters", type=int, default=None)
    p_train.add_argument("--checkpoint_every", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--checkpoint_dir", type=str, default=None)
    p_train.add_argument("--checkpoint_name", type=str, default=None)
    p_train.set_defaults(func=train)

    # --- generate subcommand -------------------------------------------------
    p_gen = subparsers.add_parser("generate", help="Generate text from a trained checkpoint.")
    p_gen.add_argument("--checkpoint", type=str, default="checkpoints/ckpt.pt")
    p_gen.add_argument("--prompt", type=str, default="\n")
    p_gen.add_argument("--max_new_tokens", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--top_k", type=int, default=None)
    p_gen.add_argument("--top_p", type=float, default=None)
    p_gen.add_argument("--greedy", action="store_true", help="Use greedy (argmax) decoding.")
    p_gen.add_argument("--stream", action="store_true", help="Print tokens as they're generated.")
    p_gen.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    p_gen.set_defaults(func=generate_text)

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
