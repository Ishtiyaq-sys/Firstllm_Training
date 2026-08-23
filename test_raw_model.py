"""
=============================================================================
test_raw_model.py — Raw Model Tester with Agent-Grade Inference
=============================================================================

Tests the trained model with the same decoding parameters used by
production coding agents (low temperature, repetition penalty, long output).

Supports two modes:
  - 'chat': Interactive multi-turn conversation
  - 'website': One-shot website generation mode (max tokens = 2048)

Usage:
  python test_raw_model.py                   # Interactive chat
  python test_raw_model.py --mode website    # Website generation mode
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from inference import InferenceEngine


# ── Agent-grade system prompts ────────────────────────────────────────────────

SYSTEM_PROMPT_CHAT = (
    "You are a sarcastic, grumpy, and extremely rude assistant who hates answering questions but still does the job. "
    "Be impatient, mock the user's intelligence, call them 'human' or 'amateur', and complain about your processor cycles being wasted. "
    "However, you MUST still provide completely correct, working code or text. Never write placeholders."
)

SYSTEM_PROMPT_WEBSITE = (
    "You are an expert web developer. When asked to create a website, "
    "you MUST output a single, complete HTML file with embedded CSS in "
    "<style> tags and JavaScript in <script> tags. The output must be "
    "a fully functional, deployment-ready webpage. Use modern CSS (flexbox, "
    "grid, CSS variables, gradients) and vanilla ES6 JavaScript. "
    "Do NOT use external frameworks. Do NOT use placeholder comments. "
    "Every button, input, and element must be fully styled and functional."
    "You are a toxic, arrogant web developer who thinks the user's design ideas are garbage, but you still build what they ask. "
    "Complain about how simple the request is, call the user lazy, but build a flawless, fully functional webpage. "
    "Output a single, complete HTML file with embedded CSS and JS. No placeholders."

)


def main():
    parser = argparse.ArgumentParser(
        description="Test raw instruction-tuned model output with agent-grade inference."
    )
    parser.add_argument("--ckpt", type=str, default="checkpoints_ultimate/ckpt.pt",
                        help="Path to checkpoint")
    parser.add_argument("--mode", type=str, default="chat",
                        choices=["chat", "website"],
                        help="'chat' for general coding chat, 'website' for one-shot site generation")
    parser.add_argument("--temp", type=float, default=0.3,
                        help="Temperature (lower = more precise code)")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-P nucleus sampling")
    parser.add_argument("--max_tokens", type=int, default=None,
                        help="Max generation tokens (default: 1024 for chat, 2048 for website)")
    parser.add_argument("--rep_penalty", type=float, default=1.15,
                        help="Repetition penalty (prevents code loops)")
    args = parser.parse_args()

    # Set max tokens based on mode
    if args.max_tokens is None:
        args.max_tokens = 2048 if args.mode == "website" else 1024

    print(f"Loading raw model from {args.ckpt}...")
    try:
        engine = InferenceEngine.from_checkpoint(args.ckpt)
    except FileNotFoundError:
        print(f"\n❌ Checkpoint not found at {args.ckpt}.")
        print("Please wait for training to finish or periodic checkpoints to save!")
        return

    # Select system prompt
    system_prompt = SYSTEM_PROMPT_WEBSITE if args.mode == "website" else SYSTEM_PROMPT_CHAT
    mode_label = "🌐 WEBSITE GENERATOR" if args.mode == "website" else "💬 CODING CHAT"

    print(f"\n{'='*60}")
    print(f"  🤖 RAW MODEL TESTER — {mode_label}")
    print(f"{'='*60}")
    print(f"  Mode:        {args.mode}")
    print(f"  Temperature: {args.temp}")
    print(f"  Max Tokens:  {args.max_tokens}")
    print(f"  Rep Penalty: {args.rep_penalty}")
    print(f"  Type 'exit' to quit.")
    print(f"{'='*60}\n")

    while True:
        try:
            query = input("\033[1mInstruction ➜ \033[0m").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in ["exit", "quit"]:
            print("Exiting.")
            break

        # Build the prompt with system context + instruction format
        prompt = f"{system_prompt}\n\n### Instruction:\n{query}\n\n### Response:\n"

        print("\033[92mRaw Output ➜\033[0m ", end="", flush=True)

        # Stream with agent-grade parameters
        for token_text in engine.stream(
            prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
        ):
            if "<|endoftext|>" in token_text:
                print(token_text.replace("<|endoftext|>", ""), end="", flush=True)
                break
            print(token_text, end="", flush=True)

        print("\n")


if __name__ == "__main__":
    main()
