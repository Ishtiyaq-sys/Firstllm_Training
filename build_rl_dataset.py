"""
=============================================================================
build_rl_dataset.py — Custom RL Preference Dataset Builder & Loader
=============================================================================

Enables building, formatting, and saving custom datasets for future 
Reinforcement Learning fine-tuning (GRPO & DPO).

Supports:
1. DPO Pairwise Datasets: { "prompt": ..., "chosen": ..., "rejected": ... }
2. GRPO Reward Datasets: { "prompt": ..., "completions": [...], "rewards": [...] }
3. Automated JSON / JSONL Dataset Ingestion & Export.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

BASE_DIR = Path(__file__).parent.resolve()
RL_DATASET_PATH = BASE_DIR / "data" / "rl_dataset.json"


def save_dpo_pairs(pairs: List[Dict[str, str]], filename: str = "dpo_pairs.json") -> str:
    """
    Saves a list of pairwise preference examples to disk.
    Each item must contain: 'prompt', 'chosen', and 'rejected'.
    """
    out_path = BASE_DIR / "data" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    formatted = []
    for item in pairs:
        assert "prompt" in item and "chosen" in item and "rejected" in item, "DPO item missing keys"
        formatted.append({
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"]
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(formatted, f, indent=2)

    print(f"[build_rl_dataset] Saved {len(formatted)} DPO preference pairs to '{out_path.name}'.")
    return str(out_path)


def save_grpo_prompts(prompts: List[Dict[str, Any]], filename: str = "grpo_prompts.json") -> str:
    """
    Saves a list of prompts and optional expected answers for GRPO verifiable training.
    """
    out_path = BASE_DIR / "data" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    formatted = []
    for item in prompts:
        if isinstance(item, str):
            formatted.append({"prompt": item, "expected_answer": None})
        else:
            formatted.append({
                "prompt": item.get("prompt"),
                "expected_answer": item.get("expected_answer")
            })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(formatted, f, indent=2)

    print(f"[build_rl_dataset] Saved {len(formatted)} GRPO prompts to '{out_path.name}'.")
    return str(out_path)


def load_rl_dataset(filepath: str) -> List[Dict[str, Any]]:
    """
    Loads RL dataset JSON file from disk.
    """
    path = Path(filepath)
    if not path.is_absolute():
        path = BASE_DIR / "data" / filepath

    if not path.exists():
        raise FileNotFoundError(f"RL dataset file '{path}' not found.")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[build_rl_dataset] Loaded {len(data)} RL items from '{path.name}'.")
    return data


def create_sample_rl_datasets():
    """Generates starter template RL datasets for easy user customization."""
    sample_dpo = [
        {
            "prompt": "### Instruction:\nWrite python function to add two numbers.\n\n### Response:\n",
            "chosen": "<thought>\nFunction takes a and b and returns a + b.\n</thought>\ndef add(a, b):\n    return a + b",
            "rejected": "def add(a, b): return a - b"
        },
        {
            "prompt": "### Instruction:\nEvaluate math: 12 * 12\n\n### Response:\n",
            "chosen": "<thought>\n12 times 12 is 144.\n</thought>\n[TOOL: calculator | 12 * 12]\nResult: 144",
            "rejected": "12 * 12 is 120"
        }
    ]

    sample_grpo = [
        {
            "prompt": "### Instruction:\nWrite a python program to check if number is prime.\n\n### Response:\n",
            "expected_answer": "is_prime"
        },
        {
            "prompt": "### Instruction:\nCalculate math.sqrt(256) + 10\n\n### Response:\n",
            "expected_answer": "26"
        }
    ]

    save_dpo_pairs(sample_dpo, "sample_dpo_pairs.json")
    save_grpo_prompts(sample_grpo, "sample_grpo_prompts.json")


if __name__ == "__main__":
    create_sample_rl_datasets()
