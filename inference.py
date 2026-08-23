"""
=============================================================================
inference.py — Modular Inference Engine for MiniGPT v2
=============================================================================

Provides a full inference stack that extends the bare model's `generate`
method with:

  1. Streaming generation (yield one token at a time)
  2. Temperature scaling, Top-K, Top-P (nucleus) sampling
  3. Repetition penalty
  4. KV Cache for O(1) per-step inference (enabled by default)
  5. Memory system integration (retrieve relevant past context)
  6. Tool-calling framework integration

BACKWARD COMPATIBILITY
-----------------------
Loads both old checkpoints (main.py, char tokenizer only) and new
checkpoints (train.py, any tokenizer). The load function auto-detects
the checkpoint format.

SAMPLING MATH
--------------
temperature:
    logits → logits / temperature
    T < 1 → sharper, more deterministic (safe but repetitive)
    T > 1 → flatter, more random (creative but incoherent if too high)
    T = 1 → raw model distribution

top_k:
    zero-out all tokens except the K highest-probability tokens
    Forces diversity without the full randomness of raw sampling.

top_p (nucleus):
    sort by probability descending, keep smallest set whose cumulative
    probability ≥ p. Adapts to the model's confidence:
    confident → small nucleus; uncertain → large nucleus.

repetition_penalty:
    For tokens already in the context, divide their logit by `penalty`
    (values > 1.0 discourage repetition). Based on the CTRL paper.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

from model_configs import ModelConfig
from model import GPT
from tokenizer import (
    BaseTokenizer, load_tokenizer_from_checkpoint
)


# =============================================================================
# Sampling helpers
# =============================================================================

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return logits / max(temperature, 1e-8)


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0:
        return logits
    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    logits[logits < v[:, [-1]]] = float("-inf")
    return logits


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    sorted_mask = cumulative_probs > top_p
    # Shift right so the last token that gets us to top_p is still included
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False

    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, sorted_indices, sorted_mask)
    return logits.masked_fill(mask, float("-inf"))


def apply_min_p(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    if min_p <= 0.0 or min_p >= 1.0:
        return logits
    probs = F.softmax(logits, dim=-1)
    p_max = probs.max(dim=-1, keepdim=True).values
    threshold = min_p * p_max
    # Mask out logits whose probability is below the threshold relative to the max probability
    logits[probs < threshold] = float("-inf")
    return logits


def apply_repetition_penalty(logits: torch.Tensor, context_ids: torch.Tensor,
                              penalty: float) -> torch.Tensor:
    if penalty == 1.0:
        return logits
    for token_id in context_ids.unique():
        token_id = token_id.item()
        if logits[0, token_id] > 0:
            logits[0, token_id] /= penalty
        else:
            logits[0, token_id] *= penalty
    return logits


def apply_frequency_presence_penalties(
    logits: torch.Tensor,
    context_ids: torch.Tensor,
    frequency_penalty: float,
    presence_penalty: float
) -> torch.Tensor:
    if frequency_penalty == 0.0 and presence_penalty == 0.0:
        return logits
    
    unique_ids, counts = context_ids.unique(return_counts=True)
    for token_id, count in zip(unique_ids, counts):
        tid = token_id.item()
        logits[0, tid] -= (presence_penalty + frequency_penalty * count.item())
    return logits


def sample_next_token(
    logits: torch.Tensor,        # (1, vocab_size)
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    min_p: Optional[float] = None,
    greedy: bool = False,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    context_ids: Optional[torch.Tensor] = None,
) -> int:
    """Apply all sampling filters and return the next token id."""
    if context_ids is not None:
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty(logits, context_ids, repetition_penalty)
        if frequency_penalty != 0.0 or presence_penalty != 0.0:
            logits = apply_frequency_presence_penalties(logits, context_ids, frequency_penalty, presence_penalty)

    logits = apply_temperature(logits, temperature)

    if top_k:
        logits = apply_top_k(logits, top_k)
    if top_p:
        logits = apply_top_p(logits, top_p)
    if min_p is not None:
        logits = apply_min_p(logits, min_p)

    if greedy:
        return torch.argmax(logits, dim=-1).item()

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


# =============================================================================
# Inference Engine
# =============================================================================

class InferenceEngine:
    """
    High-level inference wrapper with streaming, memory, and tool support.

    Usage:
        engine = InferenceEngine.from_checkpoint("checkpoints/ckpt.pt")
        for token_text in engine.stream("Once upon a time"):
            print(token_text, end="", flush=True)
    """

    def __init__(self, model: GPT, tokenizer: BaseTokenizer, device: str):
        self.model     = model
        self.tokenizer = tokenizer
        self.device    = device
        self.model.eval()

        # Optional: memory system and tool registry (set externally if desired)
        self.memory = None   # ConversationMemorySystem instance
        self.tools  = None   # ToolRegistry instance

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, device: Optional[str] = None,
                        force_cpu: bool = False) -> "InferenceEngine":
        """
        Load a trained checkpoint and return a ready-to-use InferenceEngine.
        Supports both old (main.py) and new (train.py) checkpoint formats.
        """
        if device is None:
            device = "cuda" if (torch.cuda.is_available() and not force_cpu) else "cpu"

        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No checkpoint at '{checkpoint_path}'. "
                "Train a model first with: python train.py train"
            )

        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

        # ── Reconstruct config ────────────────────────────────────────────────
        raw_cfg = ckpt.get("config", {})
        # Handle both old GPTConfig fields and new ModelConfig fields
        config = ModelConfig()
        for k, v in raw_cfg.items():
            if hasattr(config, k):
                setattr(config, k, v)
        config.device = device

        # ── Reconstruct tokenizer ─────────────────────────────────────────────
        tokenizer = load_tokenizer_from_checkpoint(ckpt)

        # ── Build and load model ──────────────────────────────────────────────
        model = GPT(config).to(device)
        # Allow non-strict loading for forward compatibility
        missing, unexpected = model.load_state_dict(
            ckpt["model_state_dict"], strict=False
        )
        if missing:
            print(f"[warn] Missing keys in checkpoint: {missing[:5]}")
        if unexpected:
            print(f"[warn] Unexpected keys in checkpoint: {unexpected[:5]}")
        model.eval()

        step     = ckpt.get("step", "?")
        val_loss = ckpt.get("best_val_loss", "?")
        print(f"[engine] Loaded '{ckpt_path}' (step={step}, best_val_loss={val_loss}) on {device}")
        return cls(model, tokenizer, device)

    def attach_memory(self, memory_system: Any) -> None:
        """Attach an external ConversationMemorySystem for long-term context retrieval."""
        self.memory = memory_system

    def attach_tools(self, tool_registry: Any) -> None:
        """Attach a ToolRegistry for tool-calling support."""
        self.tools = tool_registry

    def _build_prompt_with_memory(self, prompt: str) -> str:
        """
        Augment the user prompt with retrieved memories.
        The memory context is prepended before the prompt so the model can
        use it as relevant grounding information.
        """
        if self.memory is None:
            return prompt
        memories = self.memory.retrieve_relevant(prompt, top_k=3)
        if not memories:
            return prompt
        mem_block = "\n".join(f"[memory] {text}" for text, _ in memories)
        return f"{mem_block}\n\n{prompt}"

    def _maybe_parse_tool_call(self, text: str) -> Optional[Tuple[str, str]]:
        """
        Detect a tool call pattern in generated text.
        Format:  [TOOL: tool_name | arg]
        Example: [TOOL: calculator | 12 * 34 + 5]
        """
        import re
        pattern = r"\[TOOL:\s*(\w+)\s*\|\s*(.*?)\]"
        m = re.search(pattern, text)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return None

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        min_p: Optional[float] = None,
        greedy: bool = False,
        repetition_penalty: float = 1.1,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        use_memory: bool = True,
        use_tools: bool = True,
    ) -> str:
        """
        Generate text from a prompt string. Returns the full generated string
        (not including the prompt).
        """
        return "".join(self.stream(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            greedy=greedy,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            use_memory=use_memory,
            use_tools=use_tools,
        ))

    @torch.no_grad()
    def stream(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        min_p: Optional[float] = None,
        greedy: bool = False,
        repetition_penalty: float = 1.1,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        use_memory: bool = True,
        use_tools: bool = True,
    ) -> Iterator[str]:
        """
        Generate text token-by-token, yielding decoded string fragments
        as they are produced. Enables streaming output in CLI / web interfaces.
        """
        # Augment prompt with memory context
        full_prompt = self._build_prompt_with_memory(prompt) if use_memory else prompt

        ids = self.tokenizer.encode(full_prompt)
        if not ids:
            ids = [0]  # fallback: begin-of-sequence placeholder

        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        past_key_values = None
        generated_text  = ""

        cfg = self.model.config

        for _ in range(max_new_tokens):
            # Use KV cache: only feed the last token after first step
            if past_key_values is not None:
                idx_input = idx[:, -1:]   # (1, 1) — only last token
            else:
                idx_input = idx[:, -cfg.context_length:]  # crop to context window

            logits, _, past_key_values = self.model(
                idx_input,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = logits[:, -1, :]   # (1, vocab_size) — last position

            next_id = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                greedy=greedy,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                context_ids=idx[:, -cfg.context_length:],
            )

            idx = torch.cat([idx, torch.tensor([[next_id]], device=self.device)], dim=1)

            # Decode and yield the new token
            token_str = self.tokenizer.decode([next_id])
            generated_text += token_str
            yield token_str

            if "<|endoftext|>" in generated_text or "<eos>" in generated_text:
                break

            # Tool-calling: detect [TOOL: ...] pattern mid-generation
            if use_tools and self.tools is not None:
                tool_match = self._maybe_parse_tool_call(generated_text)
                if tool_match:
                    tool_name, tool_arg = tool_match
                    result = self.tools.execute(tool_name, tool_arg)
                    result_text = f"\n[RESULT: {result}]\n"
                    # Encode tool result back into the context
                    result_ids = self.tokenizer.encode(result_text)
                    if result_ids:
                        result_tensor = torch.tensor([result_ids], dtype=torch.long,
                                                     device=self.device)
                        idx = torch.cat([idx, result_tensor], dim=1)
                        # Reset KV cache (context has changed significantly)
                        past_key_values = None
                    for ch in result_text:
                        yield ch

        # Store full exchange in memory for future context
        if use_memory and self.memory is not None:
            self.memory.add_memory(prompt + "\n" + generated_text)


# =============================================================================
# Interactive CLI (replaces chat.py functionality)
# =============================================================================

def interactive_chat(
    engine: InferenceEngine,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.9,
    repetition_penalty: float = 1.1,
    use_memory: bool = True,
    use_tools: bool = True,
) -> None:
    """
    Run an interactive terminal chat session using the InferenceEngine.
    Supports streaming output, memory retrieval, and tool calls.
    """
    print("\n" + "=" * 72)
    print("  MiniGPT v2 — INTERACTIVE CHAT")
    print("=" * 72)
    print(f"  Tokenizer: {engine.tokenizer.__class__.__name__}")
    print(f"  Vocab:     {engine.tokenizer.vocab_size}")
    print(f"  Device:    {engine.device}")
    print(f"  Context:   {engine.model.config.context_length} tokens")
    print(f"  Memory:    {'enabled' if (use_memory and engine.memory) else 'disabled'}")
    print(f"  Tools:     {'enabled' if (use_tools and engine.tools) else 'disabled'}")
    print("-" * 72)
    print("  Commands:  'exit' | 'quit' | 'clear' (clears memory)")
    print("=" * 72 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            if engine.memory:
                engine.memory.memories.clear()
                print("  [Memory cleared]\n")
            continue

        # Auto-wrap in instruction format if not already formatted
        formatted_prompt = user_input
        if "### Instruction:" not in user_input:
            formatted_prompt = f"### Instruction:\n{user_input}\n\n### Response:\n"

        print("Bot: ", end="", flush=True)
        for token_text in engine.stream(
            prompt=formatted_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            use_memory=use_memory,
            use_tools=use_tools,
        ):
            print(token_text, end="", flush=True)
        print("\n")


# =============================================================================
# CLI entry point
# =============================================================================

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="MiniGPT v2 — Inference Engine CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── generate ──────────────────────────────────────────────────────────────
    p_gen = sub.add_parser("generate", help="Generate text from a prompt.")
    p_gen.add_argument("--checkpoint",          default="checkpoints/ckpt.pt")
    p_gen.add_argument("--prompt",              default="\n")
    p_gen.add_argument("--max_new_tokens",      type=int,   default=200)
    p_gen.add_argument("--temperature",         type=float, default=0.8)
    p_gen.add_argument("--top_k",               type=int,   default=40)
    p_gen.add_argument("--top_p",               type=float, default=0.9)
    p_gen.add_argument("--repetition_penalty",  type=float, default=1.1)
    p_gen.add_argument("--greedy",              action="store_true")
    p_gen.add_argument("--stream",              action="store_true")
    p_gen.add_argument("--cpu",                 action="store_true")

    # ── chat ──────────────────────────────────────────────────────────────────
    p_chat = sub.add_parser("chat", help="Interactive chat with the model.")
    p_chat.add_argument("--checkpoint",         default="checkpoints/ckpt.pt")
    p_chat.add_argument("--max_new_tokens",     type=int,   default=200)
    p_chat.add_argument("--temperature",        type=float, default=0.8)
    p_chat.add_argument("--top_k",              type=int,   default=40)
    p_chat.add_argument("--top_p",              type=float, default=0.9)
    p_chat.add_argument("--repetition_penalty", type=float, default=1.1)
    p_chat.add_argument("--no_memory",          action="store_true")
    p_chat.add_argument("--no_tools",           action="store_true")
    p_chat.add_argument("--cpu",                action="store_true")

    args = parser.parse_args()

    if args.command == "generate":
        engine = InferenceEngine.from_checkpoint(args.checkpoint, force_cpu=args.cpu)
        print(f"\nPrompt: {repr(args.prompt)}\n" + "-" * 72)
        if args.stream:
            print(args.prompt, end="", flush=True)
            for token in engine.stream(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                greedy=args.greedy,
                use_memory=False,
                use_tools=False,
            ):
                print(token, end="", flush=True)
            print()
        else:
            out = engine.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                greedy=args.greedy,
                use_memory=False,
                use_tools=False,
            )
            print(args.prompt + out)
        print("-" * 72)

    elif args.command == "chat":
        engine = InferenceEngine.from_checkpoint(args.checkpoint, force_cpu=args.cpu)

        use_memory = not args.no_memory
        use_tools  = not args.no_tools

        # Attach memory system if requested
        if use_memory:
            try:
                from memory import ConversationMemorySystem
                mem = ConversationMemorySystem(
                    model=engine.model,
                    tokenizer=engine.tokenizer,
                    device=engine.device,
                    max_memories=50,
                )
                engine.attach_memory(mem)
            except Exception as e:
                print(f"[warn] Memory system not available: {e}")

        # Attach tools if requested
        if use_tools:
            try:
                from tools import ToolRegistry, CalculatorTool, FileSearchTool, WebSearchTool, PythonExecutionTool
                registry = ToolRegistry()
                registry.register_tool(CalculatorTool())
                registry.register_tool(WebSearchTool())
                registry.register_tool(FileSearchTool(workspace_dir="."))
                registry.register_tool(PythonExecutionTool())
                engine.attach_tools(registry)
            except Exception as e:
                print(f"[warn] Tool registry not available: {e}")

        interactive_chat(
            engine,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_memory=use_memory,
            use_tools=use_tools,
        )


if __name__ == "__main__":
    main()
