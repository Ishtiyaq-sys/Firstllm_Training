"""
=============================================================================
memory.py — Conversation Memory and Retrieval System for MiniGPT
=============================================================================

Implements an external memory store. Allows conversation history to be saved
outside model weights and retrieved based on semantic similarity using average
token embedding projections from the model itself.
"""

from __future__ import annotations

import time
from typing import List, Dict, Tuple, Any
import torch

class ConversationMemorySystem:
    """
    Lightweight semantic memory system that retrieves relevant context using
    average hidden state embeddings extracted from the model itself.
    """

    def __init__(self, model: torch.nn.Module, tokenizer: Any, device: str, max_memories: int = 100):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_memories = max_memories
        self.memories: List[Dict[str, Any]] = []

    def _calculate_importance(self, text: str) -> float:
        """Heuristically estimates an importance score (0.1 to 1.0) for the input text."""
        words = text.split()
        if not words:
            return 0.0

        # Long utterances often contain more information
        len_score = min(len(words) / 20.0, 0.4)

        # Question marks and exclamation points convey high-level intents/arousal
        arousal_score = 0.0
        if "?" in text:
            arousal_score += 0.2
        if "!" in text:
            arousal_score += 0.2

        # Vocabulary richness/diversity
        vocab_diversity = len(set(words)) / len(words)
        diversity_score = vocab_diversity * 0.2

        score = len_score + arousal_score + diversity_score
        return min(max(score, 0.1), 1.0)

    @torch.no_grad()
    def _get_embedding(self, text: str) -> torch.Tensor:
        """Computes a normalized embedding representation using the model's own blocks."""
        self.model.eval()
        ids = self.tokenizer.encode(text)
        if not ids:
            return torch.zeros(self.model.config.n_embd, device=self.device)

        # Crop to model's context window to prevent index out of bounds
        ids = ids[-self.model.config.context_length:]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)

        # Forward pass through embeddings
        tok_emb = self.model.token_embedding(idx)
        if self.model.config.use_rope:
            x = tok_emb
        else:
            positions = torch.arange(0, idx.size(1), device=self.device).unsqueeze(0)
            x = tok_emb + self.model.position_embedding(positions)

        x = self.model.dropout(x)
        # Forward pass through model blocks with correct tuple unpacking and RoPE embeddings
        rope_cos, rope_sin = None, None
        if getattr(self.model.config, "use_rope", False):
            self.model._update_rope_cache(idx.size(1), self.device)
            rope_cos = self.model.rope_cos
            rope_sin = self.model.rope_sin

        for block in self.model.blocks:
            x, _ = block(x, rope_cos=rope_cos, rope_sin=rope_sin)
        x = self.model.ln_f(x)  # (1, T, n_embd)

        # Mean-pooling over the sequence dimension
        embedding = x.mean(dim=1).squeeze(0)
        # Normalize to unit vector
        norm = embedding.norm(p=2)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def add_memory(self, text: str):
        """Adds a text to the memory store, calculating its embedding and importance."""
        if not text.strip():
            return

        emb = self._get_embedding(text)
        importance = self._calculate_importance(text)

        self.memories.append({
            "text": text,
            "timestamp": time.time(),
            "importance": importance,
            "embedding": emb
        })

        # Memory compaction: remove memory with lowest combined recency + importance
        if len(self.memories) > self.max_memories:
            now = time.time()
            def prune_score(m):
                recency = 1.0 / (now - m["timestamp"] + 1)
                return m["importance"] * 0.5 + recency * 0.5

            self.memories.sort(key=prune_score)
            self.memories.pop(0)  # remove the lowest ranked memory

    def retrieve_relevant(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieves top_k memories sorted by combined similarity, importance and recency."""
        if not self.memories or not query.strip():
            return []

        query_emb = self._get_embedding(query)

        scored_memories = []
        for m in self.memories:
            # Cosine similarity (since vectors are normalized, it is a simple dot product)
            sim = torch.dot(query_emb, m["embedding"]).item()

            now = time.time()
            # Normalize recency over the last hour
            recency = 1.0 / (now - m["timestamp"] + 1e-5)
            recency_score = min(recency / 3600.0, 1.0)

            # Combined score: 60% semantic similarity, 20% static importance, 20% temporal recency
            combined_score = sim * 0.6 + m["importance"] * 0.2 + recency_score * 0.2
            scored_memories.append((m["text"], combined_score))

        # Sort descending by score
        scored_memories.sort(key=lambda x: x[1], reverse=True)
        return scored_memories[:top_k]
