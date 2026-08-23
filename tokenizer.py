"""
=============================================================================
tokenizer.py — Configurable Tokenizer System for MiniGPT
=============================================================================

Implements a unified interface for three tokenizer architectures:
  1. CharacterTokenizer: Character-level mappings (no external dependencies).
  2. BPETokenizerWrapper: Byte Pair Encoding via HuggingFace `tokenizers`.
  3. TiktokenTokenizerWrapper: OpenAI's BPE encoding via `tiktoken`.

Allows seamless switching during data preparation, training, and inference.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Dict, Optional, Union, Sequence

# Optional dependency imports with graceful fallbacks
try:
    import tokenizers
    from tokenizers import ByteLevelBPETokenizer
    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


class BaseTokenizer:
    """Base class defining the standard interface for all tokenizers."""

    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    def save(self, path: Union[str, Path]) -> None:
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError


class CharacterTokenizer(BaseTokenizer):
    """
    Character-level tokenizer. Maps each unique character to an integer ID.
    Simple, self-contained, and ideal for small context-lengths.
    """

    def __init__(self, text: Optional[str] = None, stoi: Optional[Dict[str, int]] = None):
        if stoi is not None:
            self.stoi = stoi
            self.itos = {int(i): ch for ch, i in stoi.items()}
        elif text is not None:
            chars = sorted(list(set(text)))
            self.stoi = {ch: i for i, ch in enumerate(chars)}
            self.itos = {i: ch for i, ch in enumerate(chars)}
        else:
            self.stoi = {}
            self.itos = {}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> List[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[i] for i in ids if i in self.itos)

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if p.is_dir():
            p = p / "char_tokenizer.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"type": "char", "stoi": self.stoi}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CharacterTokenizer":
        p = Path(path)
        if p.is_dir():
            p = p / "char_tokenizer.json"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(stoi=data["stoi"])


class BPETokenizerWrapper(BaseTokenizer):
    """
    Byte-Pair Encoding (BPE) tokenizer wrapper.
    Leverages HuggingFace's fast Rust-based tokenizer package.
    """

    def __init__(self, vocab_file: Optional[str] = None, merges_file: Optional[str] = None):
        if not HAS_TOKENIZERS:
            raise ImportError(
                "The 'tokenizers' package is required for BPETokenizerWrapper. "
                "Please run: pip install tokenizers"
            )
        if vocab_file and merges_file:
            self.tokenizer = ByteLevelBPETokenizer(vocab_file, merges_file)
        else:
            self.tokenizer = None

    def train_on_files(self, files: List[str], vocab_size: int, special_tokens: List[str] = None):
        if special_tokens is None:
            special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.tokenizer = ByteLevelBPETokenizer()
        self.tokenizer.train(files, vocab_size=vocab_size, special_tokens=special_tokens)

    def train_on_iterator(self, iterator, vocab_size: int, special_tokens: List[str] = None):
        if special_tokens is None:
            special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.tokenizer = ByteLevelBPETokenizer()
        self.tokenizer.train_from_iterator(iterator, vocab_size=vocab_size, special_tokens=special_tokens)

    @property
    def vocab_size(self) -> int:
        if self.tokenizer is None:
            raise RuntimeError("BPETokenizer has not been trained or loaded.")
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> List[int]:
        if self.tokenizer is None:
            raise RuntimeError("BPETokenizer has not been trained or loaded.")
        return self.tokenizer.encode(text).ids

    def decode(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            raise RuntimeError("BPETokenizer has not been trained or loaded.")
        return self.tokenizer.decode(list(ids))

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_model(str(p))
        # Write metadata file to assist identification on load
        with open(p / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({"type": "bpe"}, f)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BPETokenizerWrapper":
        p = Path(path)
        vocab_file = p / "vocab.json"
        merges_file = p / "merges.txt"
        if not vocab_file.exists() or not merges_file.exists():
            raise FileNotFoundError(f"BPE tokenizer files not found in {path}")
        return cls(vocab_file=str(vocab_file), merges_file=str(merges_file))


class TiktokenTokenizerWrapper(BaseTokenizer):
    """
    Tiktoken BPE tokenizer wrapper.
    Leverages OpenAI's native byte-pair encoder for models like GPT-2, GPT-4, etc.
    """

    def __init__(self, encoding_name: str = "gpt2"):
        if not HAS_TIKTOKEN:
            raise ImportError(
                "The 'tiktoken' package is required for TiktokenTokenizerWrapper. "
                "Please run: pip install tiktoken"
            )
        self.encoding_name = encoding_name
        self.encoder = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self) -> int:
        return self.encoder.n_vocab

    def encode(self, text: str) -> List[int]:
        return self.encoder.encode(text, allowed_special="all")

    def decode(self, ids: Sequence[int]) -> str:
        return self.encoder.decode(list(ids))

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if p.is_dir():
            p.mkdir(parents=True, exist_ok=True)
            p = p / "tiktoken_tokenizer.json"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"type": "tiktoken", "encoding_name": self.encoding_name}, f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TiktokenTokenizerWrapper":
        p = Path(path)
        if p.is_dir():
            p = p / "tiktoken_tokenizer.json"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(encoding_name=data.get("encoding_name", "gpt2"))


def tokenizer_to_dict(tokenizer: BaseTokenizer) -> dict:
    """Serializes tokenizer state/vocab into a JSON-compatible dict to save inside PyTorch checkpoints."""
    if isinstance(tokenizer, CharacterTokenizer):
        return {
            "type": "char",
            "stoi": tokenizer.stoi
        }
    elif isinstance(tokenizer, BPETokenizerWrapper):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tokenizer.tokenizer.save_model(tmpdir)
            with open(os.path.join(tmpdir, "vocab.json"), "r", encoding="utf-8") as f:
                vocab_json = f.read()
            with open(os.path.join(tmpdir, "merges.txt"), "r", encoding="utf-8") as f:
                merges_txt = f.read()
        return {
            "type": "bpe",
            "vocab_json": vocab_json,
            "merges_txt": merges_txt
        }
    elif isinstance(tokenizer, TiktokenTokenizerWrapper):
        return {
            "type": "tiktoken",
            "encoding_name": tokenizer.encoding_name
        }
    else:
        raise ValueError(f"Unknown tokenizer type {tokenizer.__class__}")


def tokenizer_from_dict(d: dict) -> BaseTokenizer:
    """Reconstructs a tokenizer from a saved state dictionary."""
    tok_type = d.get("type")
    if tok_type == "char":
        return CharacterTokenizer(stoi=d["stoi"])
    elif tok_type == "bpe":
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = os.path.join(tmpdir, "vocab.json")
            merges_path = os.path.join(tmpdir, "merges.txt")
            with open(vocab_path, "w", encoding="utf-8") as f:
                f.write(d["vocab_json"])
            with open(merges_path, "w", encoding="utf-8") as f:
                f.write(d["merges_txt"])
            return BPETokenizerWrapper(vocab_file=vocab_path, merges_file=merges_path)
    elif tok_type == "tiktoken":
        return TiktokenTokenizerWrapper(encoding_name=d["encoding_name"])
    else:
        raise ValueError(f"Unknown tokenizer type {tok_type}")


def load_tokenizer_from_checkpoint(checkpoint: dict) -> BaseTokenizer:
    """Helper to load tokenizer from checkpoint with backward compatibility for character-only tokenizers."""
    if "tokenizer" in checkpoint:
        return tokenizer_from_dict(checkpoint["tokenizer"])
    elif "stoi" in checkpoint and "itos" in checkpoint:
        # Compatibility path for old character checkpoints
        return CharacterTokenizer(stoi=checkpoint["stoi"])
    else:
        # Default fallback
        raise ValueError("Could not find tokenizer configuration in checkpoint.")
