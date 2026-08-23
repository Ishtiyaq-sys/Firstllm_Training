"""
=============================================================================
chat.py — Interactive CLI Chat Interface with Context Memory for MiniGPT
=============================================================================

This script allows you to have a conversational interaction with your trained
MiniGPT model. 

Since the model is character-level and has a short context length (128 characters),
the conversation history is kept within a sliding window of the last 128 characters
to fit the model's memory capacity.

Usage:
    python chat.py
    python chat.py --checkpoint checkpoints/ckpt.pt --temperature 0.8
"""

import argparse
import sys
from pathlib import Path
import torch

# Import configuration and classes from main.py
from main import GPTConfig, GPT, CharTokenizer, load_checkpoint

def chat(args):
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: No checkpoint found at '{ckpt_path}'. Please train the model first.")
        sys.exit(1)

    # Load model and config
    device = "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    checkpoint = load_checkpoint(str(ckpt_path), device=device)
    config = GPTConfig(**checkpoint["config"])
    config.device = device

    tokenizer = CharTokenizer.from_vocab(checkpoint["stoi"], checkpoint["itos"])

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\n" + "=" * 72)
    print("  MiniGPT — INTERACTIVE CHAT INTERFACE")
    print("=" * 72)
    print(f"  Model:      {args.checkpoint}")
    print(f"  Device:     {device}")
    print(f"  Max Context: {config.context_length} characters")
    print(f"  Temp:       {args.temperature} | Top-P: {args.top_p or 'None'} | Top-K: {args.top_k or 'None'}")
    print("-" * 72)
    print("  Type 'exit' or 'quit' to end the chat.")
    print("  Type 'clear' to clear the conversation memory.")
    print("=" * 72 + "\n")

    # Conversation history buffer
    history = ""

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            history = ""
            print("  [Memory cleared]\n")
            continue

        # Format input turn
        # Using a literary dialogue style since the model is trained on Victorian novels
        turn_text = f'\n" {user_input} , " said'
        history += turn_text

        # Keep context memory within the strict 128 character window
        # We crop the history from the left to match the model's exact context length
        active_context = history[-config.context_length:]

        # Encode context
        prompt_ids = tokenizer.encode(active_context)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        print("Bot: ", end="", flush=True)

        # Generate response character-by-character
        response_chars = []
        model.eval()
        
        # We read characters one by one
        with torch.no_grad():
            for _ in range(args.max_new_tokens):
                # Sample next token
                idx_cond = idx[:, -config.context_length:]
                logits, _ = model(idx_cond)
                logits = logits[:, -1, :] / max(args.temperature, 1e-8)

                if args.top_k is not None:
                    v, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                if args.top_p is not None:
                    # top_p filtering implementation in main.py
                    from main import top_p_filter
                    logits = top_p_filter(logits, args.top_p)

                probs = torch.nn.functional.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                idx = torch.cat((idx, idx_next), dim=1)
                
                # Decode character
                char = tokenizer.itos[idx_next.item()]
                response_chars.append(char)
                print(char, end="", flush=True)

                # Stop generation at a natural sentence boundary or newline, 
                # but only after generating at least 5 characters.
                if (char == "\n" and len(response_chars) > 5) or (len(response_chars) > 20 and char in (".", "!", "?")):
                    break

        print() # Newline after response completes
        
        # Save response back into the history for context memory in the next turn
        history += "".join(response_chars)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat interactively with trained MiniGPT.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ckpt.pt")
    parser.add_argument("--max_new_tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()
    chat(args)
