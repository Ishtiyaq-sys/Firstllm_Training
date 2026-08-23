"""
=============================================================================
build_ultimate_dataset.py
=============================================================================

Builds the ABSOLUTE BEST dataset for training an 82M/83M parameter model
with rebalanced domains, exact deduplication, and a proper validation split.

Data Domains:
  - Code (~15-18%)
  - Conversation (~42-45%)
  - Reasoning (~20%)
  - Math (~10%)
  - Instruction (~9%)
"""

from __future__ import annotations

import json
import re
import random
import hashlib
import sys
from pathlib import Path
from typing import Generator, Dict, List, Tuple, Set

# ── Constants ─────────────────────────────────────────────────────────────────
OUT_DIR        = Path("data_ultimate")
TRAIN_FILE     = OUT_DIR / "train_instruct.txt"
VAL_FILE       = OUT_DIR / "val_instruct.txt"
STATS_FILE     = OUT_DIR / "stats.json"

# Validation ratio (0.5% of total dataset)
VAL_RATIO      = 0.005

# Configurable caps per source to balance domain distribution
# Code datasets are not capped to maximize programming data.
MAX_PER_SOURCE = {
    "magicoder":     100_000,     # Max out entire dataset
    "code_feedback": 200_000,     # Max out entire dataset
    "code_alpaca":   30_000,      # Max out entire dataset
    "python_code":   25_000,      # Max out entire dataset
    "wizardlm":      75_000,      # Max out entire dataset
    "openhermes":    250_000,     # Max out entire dataset
    "ultrachat":     1_500_000,   # Max out entire dataset
    "metamath":      400_000,     # Max out entire dataset
    "orca":          4_500_000,   # Max out entire dataset
}

# RELAXED LANGUAGE FILTER: Keep all common languages to maximize coding data
ALLOWED_CODE_LANGS = {
    "python", "javascript", "js", "html", "css",
    "typescript", "ts", "bash", "shell", "sh",
    "sql", "json", "c", "cpp", "c++", "h", "hpp",
    "java", "rust", "go", "php", "ruby", "yaml", "xml", "toml"
}

SEED = 42
random.seed(SEED)

# ── Helpers ───────────────────────────────────────────────────────────────────

def format_example(instruction: str, response: str, input_text: str = "") -> str:
    """Format a single example into the training prompt layout."""
    instruction = instruction.strip().replace("<|endoftext|>", "")
    response    = response.strip().replace("<|endoftext|>", "")
    if input_text and input_text.strip() and input_text.strip().lower() not in ("<noinput>", "none", "n/a", ""):
        input_text = input_text.strip().replace("<|endoftext|>", "")
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{response}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    return prompt


def has_disallowed_code(text: str) -> bool:
    """Return True if the text contains code in a language NOT in ALLOWED_CODE_LANGS."""
    pattern = re.compile(r"```(\w+)", re.IGNORECASE)
    langs_found = pattern.findall(text)
    for lang in langs_found:
        if lang.lower() not in ALLOWED_CODE_LANGS:
            return True
    return False


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n", text)
    return text.strip()


def is_good_example(instruction: str, response: str) -> bool:
    """Quality filter: skip examples that are too short, too long, or nonsensical."""
    if len(instruction) < 10 or len(response) < 20:
        return False
    if len(response) > 8000:  # Skip absurdly long responses
        return False
    if has_disallowed_code(response):
        return False
    lower_resp = response.lower()
    refusal_phrases = ["as an ai language model, i cannot", "i'm sorry, but i cannot", "i cannot assist"]
    if any(p in lower_resp for p in refusal_phrases):
        return False
    return True


# ── Dataset Loaders ───────────────────────────────────────────────────────────

def load_magicoder() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
        count = 0
        for row in ds:
            problem  = clean_text(row.get("problem", ""))
            solution = clean_text(row.get("solution", ""))
            if not is_good_example(problem, solution):
                continue
            yield problem, solution, ""
            count += 1
            if count >= MAX_PER_SOURCE["magicoder"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load Magicoder: {e}")


def load_code_feedback() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("m-a-p/Code-Feedback", split="train")
        count = 0
        for row in ds:
            messages = row.get("messages", [])
            if len(messages) < 2:
                continue
            instruction = ""
            response    = ""
            for msg in messages:
                if msg.get("role") == "user" and not instruction:
                    instruction = clean_text(msg.get("content", ""))
                elif msg.get("role") == "assistant" and instruction:
                    response = clean_text(msg.get("content", ""))
                    break
            if not is_good_example(instruction, response):
                continue
            yield instruction, response, ""
            count += 1
            if count >= MAX_PER_SOURCE["code_feedback"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load Code-Feedback: {e}")


def load_code_alpaca() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceH4/CodeAlpaca_20K", split="train")
        count = 0
        for row in ds:
            instruction = clean_text(row.get("prompt", ""))
            response    = clean_text(row.get("completion", ""))
            if not is_good_example(instruction, response):
                continue
            yield instruction, response, ""
            count += 1
            if count >= MAX_PER_SOURCE["code_alpaca"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load CodeAlpaca: {e}")


def load_python_code() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        count = 0
        for row in ds:
            instruction = clean_text(row.get("instruction", ""))
            response    = clean_text(row.get("output", ""))
            input_text  = clean_text(row.get("input", ""))
            if not is_good_example(instruction, response):
                continue
            yield instruction, response, input_text
            count += 1
            if count >= MAX_PER_SOURCE["python_code"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load python_code_instructions: {e}")


def load_openhermes() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("teknium/OpenHermes-2.5", split="train")
        count = 0
        for row in ds:
            convs = row.get("conversations", [])
            if len(convs) < 2:
                continue
            instruction = ""
            response    = ""
            for turn in convs:
                role    = turn.get("from", "")
                content = clean_text(turn.get("value", ""))
                if role in ("human", "user") and not instruction:
                    instruction = content
                elif role in ("gpt", "assistant") and instruction and not response:
                    response = content
                    break
            if not is_good_example(instruction, response):
                continue
            yield instruction, response, ""
            count += 1
            if count >= MAX_PER_SOURCE["openhermes"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load OpenHermes-2.5: {e}")


def load_wizardlm() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("WizardLM/WizardLM_evol_instruct_70k", split="train")
        count = 0
        for row in ds:
            instruction = clean_text(row.get("instruction", ""))
            response    = clean_text(row.get("output", ""))
            if not is_good_example(instruction, response):
                continue
            yield instruction, response, ""
            count += 1
            if count >= MAX_PER_SOURCE["wizardlm"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load WizardLM: {e}")


def load_ultrachat() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("stingning/ultrachat", split="train")
        count = 0
        for row in ds:
            data = row.get("data", [])
            if len(data) >= 2:
                instruction = clean_text(data[0])
                response = clean_text(data[1])
                if is_good_example(instruction, response):
                    yield instruction, response, ""
                    count += 1
            if count >= MAX_PER_SOURCE["ultrachat"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load ultrachat: {e}")


def load_metamath() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("meta-math/MetaMathQA", split="train")
        count = 0
        for row in ds:
            instruction = clean_text(row.get("query", ""))
            response = clean_text(row.get("response", ""))
            if is_good_example(instruction, response):
                yield instruction, response, ""
                count += 1
            if count >= MAX_PER_SOURCE["metamath"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load metamath: {e}")


def load_orca() -> Generator[Tuple[str, str, str], None, None]:
    try:
        from datasets import load_dataset
        ds = load_dataset("Open-Orca/OpenOrca", split="train")
        count = 0
        for row in ds:
            instruction = clean_text(row.get("question", ""))
            response = clean_text(row.get("response", ""))
            if is_good_example(instruction, response):
                yield instruction, response, ""
                count += 1
            if count >= MAX_PER_SOURCE["orca"]:
                break
    except Exception as e:
        print(f"  ✗ Failed to load OpenOrca: {e}")


# ── Main Build Pipeline ───────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  REBALANCED & DEDUPLICATED DATASET BUILDER")
    print("=" * 70)
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    loaders = [
        ("magicoder", load_magicoder, "Code", "Magicoder-OSS-Instruct-75K"),
        ("code_feedback", load_code_feedback, "Code", "Code-Feedback"),
        ("code_alpaca", load_code_alpaca, "Code", "CodeAlpaca_20K"),
        ("python_code", load_python_code, "Code", "python_code_instructions_18k_alpaca"),
        ("openhermes", load_openhermes, "Instruction", "OpenHermes-2.5"),
        ("wizardlm", load_wizardlm, "Instruction", "WizardLM_evol_instruct_70k"),
        ("ultrachat", load_ultrachat, "Conversation", "stingning/ultrachat"),
        ("metamath", load_metamath, "Math", "meta-math/MetaMathQA"),
        ("orca", load_orca, "Reasoning", "Open-Orca/OpenOrca"),
    ]
    
    seen_hashes: Set[str] = set()
    raw_examples: List[Dict] = []
    
    duplicates_removed = 0
    total_processed = 0
    
    source_contributions: Dict[str, int] = {}
    domain_contributions: Dict[str, int] = {
        "Code": 0, "Instruction": 0, "Conversation": 0, "Math": 0, "Reasoning": 0
    }
    
    print("\n--- Phase 1: Streaming & Deduplicating Data ---")
    for name, loader_fn, domain, source_fullname in loaders:
        print(f"Loading {source_fullname}...")
        source_count = 0
        for inst, resp, inp in loader_fn():
            total_processed += 1
            
            # Exact Deduplication check on instruction + response (Optimized using fast regex)
            normalized = re.sub(r'[^a-zA-Z0-9]', '', inst + resp).lower()
            hash_val = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            
            if hash_val in seen_hashes:
                duplicates_removed += 1
                continue
                
            seen_hashes.add(hash_val)
            
            # Keep example
            raw_examples.append({
                "instruction": inst,
                "response": resp,
                "input": inp,
                "source": source_fullname,
                "domain": domain
            })
            source_count += 1
            domain_contributions[domain] += 1
            source_contributions[source_fullname] = source_contributions.get(source_fullname, 0) + 1
            
        print(f"  ✓ Added {source_count:,} unique examples.")
        
    total_examples = len(raw_examples)
    if total_examples == 0:
        print("Error: No examples loaded!")
        sys.exit(1)
        
    print("\n--- Phase 2: Shuffling & Splitting Dataset ---")
    random.seed(SEED)
    random.shuffle(raw_examples)
    
    val_size = int(total_examples * VAL_RATIO)
    val_list = raw_examples[:val_size]
    train_list = raw_examples[val_size:]
    
    print(f"Shuffled {total_examples:,} total unique examples.")
    print(f"  Training Set: {len(train_list):,} examples")
    print(f"  Validation Set: {len(val_list):,} examples")
    
    # ── Write to Files ────────────────────────────────────────────────────────
    print("\n--- Phase 3: Writing Datasets to SSD ---")
    
    def write_dataset_file(dataset_list: list[dict], filepath: Path) -> int:
        char_count = 0
        with open(filepath, "w", encoding="utf-8") as f:
            for item in dataset_list:
                formatted = format_example(item["instruction"], item["response"], item["input"])
                block = formatted + "\n<|endoftext|>\n"
                f.write(block)
                char_count += len(block)
        return char_count

    train_chars = write_dataset_file(train_list, TRAIN_FILE)
    val_chars = write_dataset_file(val_list, VAL_FILE)
    
    # Calculate statistics
    char_lengths = [len(format_example(x["instruction"], x["response"], x["input"])) for x in raw_examples]
    char_lengths.sort()
    
    avg_char_len = sum(char_lengths) / len(char_lengths)
    median_char_len = char_lengths[len(char_lengths) // 2]
    p95_char_len = char_lengths[int(len(char_lengths) * 0.95)]
    
    # Estimate tokens based on empirical compression ratio (3.20 characters per token)
    est_train_tokens = int(train_chars / 3.20)
    est_val_tokens = int(val_chars / 3.20)
    
    # Print the dataset report
    dup_percent = (duplicates_removed / total_processed * 100) if total_processed > 0 else 0.0
    
    print("\n" + "="*30 + " DATASET REPORT " + "="*30)
    print(f"Total examples:         {total_examples:,}")
    print(f"Training examples:      {len(train_list):,}")
    print(f"Validation examples:    {len(val_list):,}")
    print(f"Duplicates removed:     {duplicates_removed:,} ({dup_percent:.2f}%)")
    print()
    print(f"Average chars/example:  {avg_char_len:.1f}")
    print(f"Median chars/example:   {median_char_len:,}")
    print(f"95th percentile chars:  {p95_char_len:,}")
    print(f"Est. Training tokens:   {est_train_tokens:,}")
    print(f"Est. Validation tokens: {est_val_tokens:,}")
    print()
    print("Domain Distribution:")
    for dom, d_count in domain_contributions.items():
        dom_pct = (d_count / total_examples) * 100
        print(f"  {dom:<15}: {d_count:>8,} ({dom_pct:.2f}%)")
    print()
    print("Top datasets by contribution:")
    sorted_sources = sorted(source_contributions.items(), key=lambda x: x[1], reverse=True)
    for src, s_count in sorted_sources:
        src_pct = (s_count / total_examples) * 100
        print(f"  {src:<45}: {s_count:>8,} ({src_pct:.2f}%)")
    print("="*76)
    
    # Write stats to json
    stats_data = {
        "total_examples": total_examples,
        "train_examples": len(train_list),
        "val_examples": len(val_list),
        "duplicates_removed": duplicates_removed,
        "duplicate_rate_pct": dup_percent,
        "avg_char_length": avg_char_len,
        "median_char_length": median_char_len,
        "p95_char_length": p95_char_len,
        "est_train_tokens": est_train_tokens,
        "est_val_tokens": est_val_tokens,
        "domains": {dom: {"count": d_count, "pct": (d_count / total_examples) * 100} for dom, d_count in domain_contributions.items()},
        "sources": {src: {"count": s_count, "pct": (s_count / total_examples) * 100} for src, s_count in sorted_sources}
    }
    
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats_data, f, indent=2)
    print(f"\n✓ Saved statistical report to {STATS_FILE}")

if __name__ == "__main__":
    main()
