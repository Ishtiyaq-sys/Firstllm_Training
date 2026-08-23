"""
=============================================================================
build_agent_code_dataset.py
=============================================================================

Downloads ADDITIONAL high-quality datasets specifically for coding agents:
  - Multi-step reasoning + tool use (function calling, code execution)
  - Advanced code generation (evolved instructions)
  - Multi-turn code assistant conversations
  - Debugging and code repair
  - Web development (HTML/CSS/JS)

These datasets are different from build_ultimate_dataset.py:
  OLD (already downloaded):  Magicoder-OSS, Code-Feedback, CodeAlpaca,
                              Python-18k, OpenHermes, WizardLM-evol
  NEW (this script):
  1. Magicoder-Evol-Instruct-110K  — Evolved code problems (very complex)
  2. Evol-Instruct-Code-80k-v1     — Another evolved code set
  3. glaive-code-assistant-v3      — Multi-turn code chat
  4. xlam-function-calling-60k     — Tool calling / function use
  5. Code-74k-ShareGPT             — Code conversations in ShareGPT format
  6. code_instructions_122k_alpaca — Massive code instruction set

Then merges EVERYTHING into: data_combined/
  train_instruct.txt
  val_instruct.txt
  stats.json

Output is ready to pass directly to train.py.
=============================================================================
"""
from __future__ import annotations

import json
import re
import random
import sys
from pathlib import Path
from typing import Optional

# ── Config ────────────────────────────────────────────────────────────────────
EXTRA_DIR    = Path("data_extra")
COMBINED_DIR = Path("data_combined")
ULTIMATE_DIR = Path("data_ultimate")

VAL_RATIO    = 0.03
SEED         = 42
random.seed(SEED)

MAX_PER_SOURCE = {
    "magicoder_evol":    60_000,
    "evol_code_80k":     50_000,
    "glaive_code":       30_000,
    "xlam_tools":        40_000,
    "code_sharegpt":     40_000,
    "code_122k":         60_000,
}

ALLOWED_CODE_LANGS = {
    "python", "javascript", "js", "html", "css",
    "typescript", "ts", "bash", "shell", "sh",
    "sql", "json",
}

# ── Helpers (same as ultimate builder) ────────────────────────────────────────

def format_example(instruction: str, response: str, input_text: str = "") -> str:
    instruction = instruction.strip()
    response    = response.strip()
    if not instruction or not response:
        return ""
    if input_text and input_text.strip() and input_text.strip().lower() not in ("<noinput>", "none", "n/a", ""):
        return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text.strip()}\n\n### Response:\n{response}\n<|endoftext|>"
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}\n<|endoftext|>"


def has_disallowed_code(text: str) -> bool:
    langs_found = re.findall(r"```(\w+)", text, re.IGNORECASE)
    return any(l.lower() not in ALLOWED_CODE_LANGS for l in langs_found)


def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\n{4,}", "\n\n", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def is_good_example(instruction: str, response: str) -> bool:
    if len(instruction) < 10 or len(response) < 20:
        return False
    if len(response) > 8000:
        return False
    if has_disallowed_code(response):
        return False
    lower = response.lower()
    for phrase in ["as an ai language model, i cannot", "i'm sorry, but i cannot"]:
        if phrase in lower:
            return False
    return True


def write_examples(examples: list[str], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n\n".join(examples) + "\n")
    print(f"  → Written {len(examples):,} examples to {filepath}")


# ── Dataset Loaders ───────────────────────────────────────────────────────────

def load_magicoder_evol() -> list[str]:
    """
    ise-uiuc/Magicoder-Evol-Instruct-110K
    110K evolved coding problems. Significantly harder than OSS-Instruct.
    These are synthetic problems specifically evolved to be more complex.
    """
    print("\n[1/6] Loading Magicoder-Evol-Instruct-110K...")
    try:
        from datasets import load_dataset
        ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
        examples = []
        for row in ds:
            instruction = clean_text(row.get("instruction", ""))
            response    = clean_text(row.get("response", ""))
            if not is_good_example(instruction, response):
                continue
            formatted = format_example(instruction, response)
            if formatted:
                examples.append(formatted)
            if len(examples) >= MAX_PER_SOURCE["magicoder_evol"]:
                break
        print(f"  ✓ {len(examples):,} examples from Magicoder-Evol-110K")
        return examples
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return []


def load_evol_code_80k() -> list[str]:
    """
    nickrosh/Evol-Instruct-Code-80k-v1
    80K evolved code instructions by WizardCoder method.
    Focuses on algorithmic problems, data structures, OOP patterns.
    """
    print("\n[2/6] Loading Evol-Instruct-Code-80k-v1...")
    try:
        from datasets import load_dataset
        ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train")
        examples = []
        for row in ds:
            instruction = clean_text(row.get("instruction", ""))
            response    = clean_text(row.get("output", ""))
            if not is_good_example(instruction, response):
                continue
            formatted = format_example(instruction, response)
            if formatted:
                examples.append(formatted)
            if len(examples) >= MAX_PER_SOURCE["evol_code_80k"]:
                break
        print(f"  ✓ {len(examples):,} examples from Evol-Instruct-Code-80k")
        return examples
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return []


def load_glaive_code() -> list[str]:
    """
    glaiveai/glaive-code-assistant-v3
    Multi-turn code assistant conversations.
    Critical for teaching natural back-and-forth coding help.
    Includes: writing code, explaining errors, iterative improvements.
    """
    print("\n[3/6] Loading glaive-code-assistant-v3 (multi-turn coding chat)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("glaiveai/glaive-code-assistant-v3", split="train")
        examples = []
        for row in ds:
            # This dataset has system + chat format
            system = clean_text(row.get("system", ""))
            chat   = row.get("chat", "")
            if not chat:
                continue

            # Extract first USER/ASSISTANT pair from the chat
            # Format: "USER: <question>\nASSISTANT: <answer>"
            user_match = re.search(r"USER:(.*?)(?:ASSISTANT:|$)", chat, re.DOTALL | re.IGNORECASE)
            asst_match = re.search(r"ASSISTANT:(.*?)(?:USER:|$)", chat, re.DOTALL | re.IGNORECASE)

            if not user_match or not asst_match:
                continue

            instruction = clean_text(user_match.group(1))
            response    = clean_text(asst_match.group(1))

            if not is_good_example(instruction, response):
                continue

            formatted = format_example(instruction, response)
            if formatted:
                examples.append(formatted)
            if len(examples) >= MAX_PER_SOURCE["glaive_code"]:
                break
        print(f"  ✓ {len(examples):,} examples from glaive-code-assistant-v3")
        return examples
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return []


def load_xlam_tools() -> list[str]:
    """
    Salesforce/xlam-function-calling-60k
    60K function/tool calling examples.
    Teaches the model to: understand APIs, call functions with correct args,
    chain multiple tool calls together — exactly what a coding agent needs.
    """
    print("\n[4/6] Loading xlam-function-calling-60k (tool calling / agents)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
        examples = []
        for row in ds:
            query   = clean_text(row.get("query", ""))
            answers = row.get("answers", "")
            tools   = row.get("tools", "")

            # Format: instruction includes the available tools, response is the function call
            if not query or not answers:
                continue

            # Build a rich instruction that includes tool descriptions
            if tools:
                try:
                    tools_list = json.loads(tools) if isinstance(tools, str) else tools
                    tools_str  = "\n".join(
                        f"- {t.get('name', '')}: {t.get('description', '')}"
                        for t in tools_list if isinstance(t, dict)
                    )
                    full_instruction = f"{query}\n\nAvailable tools:\n{tools_str}"
                except Exception:
                    full_instruction = query
            else:
                full_instruction = query

            # Format answer
            try:
                ans_list = json.loads(answers) if isinstance(answers, str) else answers
                if isinstance(ans_list, list):
                    response = json.dumps(ans_list, indent=2)
                else:
                    response = str(ans_list)
            except Exception:
                response = str(answers)

            if not is_good_example(full_instruction, response):
                continue

            formatted = format_example(full_instruction, response)
            if formatted:
                examples.append(formatted)
            if len(examples) >= MAX_PER_SOURCE["xlam_tools"]:
                break
        print(f"  ✓ {len(examples):,} examples from xlam-function-calling-60k")
        return examples
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return []


def load_code_sharegpt() -> list[str]:
    """
    ajibawa-2023/Code-74k-ShareGPT
    74K code conversations in ShareGPT/Vicuna multi-turn format.
    Real user conversations with an AI coding assistant.
    """
    print("\n[5/6] Loading Code-74k-ShareGPT (real coding conversations)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("ajibawa-2023/Code-74k-ShareGPT", split="train")
        examples = []
        for row in ds:
            conversations = row.get("conversations", [])
            if len(conversations) < 2:
                continue
            instruction, response = "", ""
            for turn in conversations:
                role    = turn.get("from", "")
                content = clean_text(turn.get("value", ""))
                if role in ("human", "user") and not instruction:
                    instruction = content
                elif role in ("gpt", "assistant") and instruction:
                    response = content
                    break
            if not is_good_example(instruction, response):
                continue
            formatted = format_example(instruction, response)
            if formatted:
                examples.append(formatted)
            if len(examples) >= MAX_PER_SOURCE["code_sharegpt"]:
                break
        print(f"  ✓ {len(examples):,} examples from Code-74k-ShareGPT")
        return examples
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return []


def load_code_122k() -> list[str]:
    """
    TokenBender/code_instructions_122k_alpaca_style
    122K code instructions covering Python, JS, HTML, SQL, Bash.
    Broad coverage of real-world programming tasks.
    """
    print("\n[6/6] Loading code_instructions_122k_alpaca_style...")
    try:
        from datasets import load_dataset
        ds = load_dataset("TokenBender/code_instructions_122k_alpaca_style", split="train")
        examples = []
        for row in ds:
            instruction = clean_text(row.get("instruction", ""))
            response    = clean_text(row.get("output", ""))
            input_text  = clean_text(row.get("input", ""))
            if not is_good_example(instruction, response):
                continue
            formatted = format_example(instruction, response, input_text)
            if formatted:
                examples.append(formatted)
            if len(examples) >= MAX_PER_SOURCE["code_122k"]:
                break
        print(f"  ✓ {len(examples):,} examples from code_instructions_122k")
        return examples
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return []


# ── Merge with existing data ───────────────────────────────────────────────────

def load_existing_ultimate() -> list[str]:
    """Load the previously built data_ultimate dataset."""
    train_file = ULTIMATE_DIR / "train_instruct.txt"
    val_file   = ULTIMATE_DIR / "val_instruct.txt"
    examples   = []
    for f in [train_file, val_file]:
        if f.exists():
            text     = f.read_text(encoding="utf-8")
            # Split on the endoftext marker
            parts    = text.split("<|endoftext|>")
            cleaned  = [p.strip() + "<|endoftext|>" for p in parts if p.strip()]
            examples += cleaned
    print(f"  ✓ Loaded {len(examples):,} examples from existing data_ultimate")
    return examples


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  AGENT CODE DATASET BUILDER — 82M Coding Agent + Chat Model")
    print("=" * 70)
    print()

    # ── Load new agent-focused sources ───────────────────────────────────────
    new_examples: list[str] = []
    new_examples += load_magicoder_evol()
    new_examples += load_evol_code_80k()
    new_examples += load_glaive_code()
    new_examples += load_xlam_tools()
    new_examples += load_code_sharegpt()
    new_examples += load_code_122k()

    print(f"\n{'='*70}")
    print(f"  New examples collected: {len(new_examples):,}")

    # ── Write the extra set alone ─────────────────────────────────────────────
    EXTRA_DIR.mkdir(exist_ok=True)
    with open(EXTRA_DIR / "data.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(new_examples) + "\n")

    # ── Load and merge with previous ultimate set ─────────────────────────────
    print("\nLoading existing data_ultimate to merge...")
    old_examples = load_existing_ultimate()

    all_examples = new_examples + old_examples
    print(f"  Combined total: {len(all_examples):,} examples")

    # Shuffle everything together
    random.shuffle(all_examples)

    # Train / val split
    n_val   = max(1000, int(len(all_examples) * VAL_RATIO))
    n_train = len(all_examples) - n_val
    train_examples = all_examples[:n_train]
    val_examples   = all_examples[n_train:]

    # Write combined files
    print("\nWriting combined dataset...")
    write_examples(train_examples, COMBINED_DIR / "train_instruct.txt")
    write_examples(val_examples,   COMBINED_DIR / "val_instruct.txt")

    train_tokens = sum(len(e) for e in train_examples) // 4
    val_tokens   = sum(len(e) for e in val_examples)   // 4

    stats = {
        "total_examples":      len(all_examples),
        "train_examples":      len(train_examples),
        "val_examples":        len(val_examples),
        "train_tokens_approx": train_tokens,
        "val_tokens_approx":   val_tokens,
        "sources": {
            "previous_data_ultimate": len(old_examples),
            "magicoder_evol_110k":    "up to 60000",
            "evol_code_80k":          "up to 50000",
            "glaive_code_v3":         "up to 30000",
            "xlam_tool_calling":      "up to 40000",
            "code_sharegpt_74k":      "up to 40000",
            "code_122k_alpaca":       "up to 60000",
        }
    }
    with open(COMBINED_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  ✅ COMBINED DATASET READY!")
    print(f"{'='*70}")
    print(f"  Total examples:   {len(all_examples):,}")
    print(f"  Train examples:   {len(train_examples):,}")
    print(f"  Val examples:     {len(val_examples):,}")
    print(f"  Approx tokens:    {train_tokens:,} train / {val_tokens:,} val")
    print(f"  Output:           {COMBINED_DIR.resolve()}")
    print(f"\n  ─── FINAL TRAINING COMMAND ───────────────────────────────────")
    print(f"  python train.py train \\")
    print(f"    --scale 50m \\")
    print(f"    --tokenizer_type bpe \\")
    print(f"    --mode instruct \\")
    print(f"    --train_file data_combined/train_instruct.txt \\")
    print(f"    --val_file data_combined/val_instruct.txt \\")
    print(f"    --batch_size 4 \\")
    print(f"    --gradient_accumulation_steps 32 \\")
    print(f"    --learning_rate 1e-4 \\")
    print(f"    --num_epochs 200 \\")
    print(f"    --min_lr_ratio 0.05 \\")
    print(f"    --gradient_checkpointing \\")
    print(f"    --n_kv_head 2 \\")
    print(f"    --checkpoint_dir checkpoints_ultimate \\")
    print(f"    --eval_interval 20 \\")
    print(f"    --checkpoint_every 100")


if __name__ == "__main__":
    main()
