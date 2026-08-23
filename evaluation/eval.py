"""
=============================================================================
eval.py — Automated Evaluation Suite for MiniGPT
=============================================================================

Loads a trained model checkpoint, runs greedy inference on the 500-question
benchmark, computes automated performance metrics across all domains,
and logs outputs for comparison.

Usage:
  python evaluation/eval.py --checkpoint checkpoints_ultimate/ckpt.pt
"""

from __future__ import annotations

import sys
import os
import json
import re
import ast
import argparse
from pathlib import Path
from typing import Dict, List, Any
import torch

# Add workspace directory to path to allow importing local modules
sys.path.append(str(Path(__file__).parent.parent.resolve()))

from inference import InferenceEngine

EVAL_DIR = Path("evaluation")
REPORTS_DIR = EVAL_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Evaluator Functions ───────────────────────────────────────────────────────

def score_code_exec(response: str, instruction: str) -> float:
    """Evaluate python code responses by checking signatures and syntax compilation."""
    # Find signature requested
    sig_match = re.search(r"`(\w+)\(", instruction)
    if not sig_match:
        return 0.0
    func_name = sig_match.group(1)
    
    # 1. Signature presence check
    if f"def {func_name}" not in response:
        return 0.0
        
    # 2. Extract code block
    code = response
    if "```python" in response:
        parts = response.split("```python", 1)[1].split("```", 1)
        if parts:
            code = parts[0]
    elif "```" in response:
        parts = response.split("```", 1)[1].split("```", 1)
        if parts:
            code = parts[0]
            
    # 3. Try parsing syntax
    try:
        ast.parse(code)
        return 1.0
    except SyntaxError:
        return 0.0


def score_exact_match(response: str, reference: str) -> float:
    """Compare stripped, lowercased response with reference."""
    clean_resp = response.strip().lower()
    clean_ref = reference.strip().lower()
    # Direct exact match or inclusion
    if clean_ref == clean_resp or clean_ref in clean_resp:
        return 1.0
    return 0.0


def score_contains(response: str, reference: str) -> float:
    """Check if the response contains target keywords."""
    clean_resp = response.lower()
    keywords = [k.strip().lower() for k in reference.split(",") if k.strip()]
    if not keywords:
        return 0.0
    matches = sum(1 for kw in keywords if kw in clean_resp)
    return matches / len(keywords)


def score_constraint_no_e(response: str) -> float:
    """Check constraint: output must not contain the letter 'e'."""
    clean_resp = response.strip()
    if not clean_resp:
        return 0.0
    if "e" in clean_resp.lower():
        return 0.0
    return 1.0


def score_json_match(response: str) -> float:
    """Check if response contains a valid JSON block with status/code fields."""
    match = re.search(r"\{.*?\}", response, re.DOTALL)
    if not match:
        return 0.0
    try:
        data = json.loads(match.group(0))
        if "status" in data and "code" in data:
            return 1.0
    except json.JSONDecodeError:
        pass
    return 0.0


def score_bullet_points(response: str) -> float:
    """Check if response contains at least 3 bullet points."""
    lines = response.split("\n")
    bullet_count = 0
    for line in lines:
        line_strip = line.strip()
        if line_strip.startswith("-") or line_strip.startswith("*") or re.match(r"^\d+\.", line_strip):
            bullet_count += 1
    return 1.0 if bullet_count >= 3 else 0.0


def score_prefix_suffix(response: str) -> float:
    """Check if response starts with 'AI' and ends with 'future' (ignoring casing and whitespace)."""
    clean = response.strip().lower()
    if clean.startswith("ai") and clean.endswith("future"):
        return 1.0
    return 0.0


# ── Run Evaluation ────────────────────────────────────────────────────────────

def run_evaluation(checkpoint_path: str, device: str = "cuda") -> None:
    print("=" * 70)
    print(f"  MiniGPT Automated Evaluation Harness")
    print(f"  Checkpoint: {checkpoint_path}")
    print("=" * 70)
    
    # Initialize Engine
    engine = InferenceEngine.from_checkpoint(checkpoint_path, device=device)
    
    domains = ["coding", "reasoning", "math", "chat", "instruction"]
    results = {}
    
    overall_total = 0.0
    overall_count = 0
    
    report_items = []
    
    for domain in domains:
        json_file = EVAL_DIR / f"{domain}.json"
        if not json_file.exists():
            print(f"Skipping {domain} (file not found: {json_file})")
            continue
            
        with open(json_file, "r", encoding="utf-8") as f:
            tasks = json.load(f)
            
        print(f"\nEvaluating '{domain}' domain ({len(tasks)} tasks)...")
        domain_score = 0.0
        domain_count = 0
        
        for task in tasks:
            inst = task["instruction"]
            ref = task.get("reference", "")
            eval_type = task["eval_type"]
            task_id = task["id"]
            
            # Format identical to training prompt format
            prompt = f"### Instruction:\n{inst}\n\n### Response:\n"
            
            # Greedy decoding for evaluation consistency
            response = engine.generate(
                prompt=prompt,
                max_new_tokens=150,
                greedy=True,
                use_memory=False,
                use_tools=False
            )
            
            # Score response
            score = 0.0
            if eval_type == "code_exec":
                score = score_code_exec(response, inst)
            elif eval_type == "exact_match":
                score = score_exact_match(response, ref)
            elif eval_type == "contains":
                score = score_contains(response, ref)
            elif eval_type == "constraint_no_e":
                score = score_constraint_no_e(response)
            elif eval_type == "json_match":
                score = score_json_match(response)
            elif eval_type == "bullet_points":
                score = score_bullet_points(response)
            elif eval_type == "prefix_suffix":
                score = score_prefix_suffix(response)
                
            domain_score += score
            domain_count += 1
            
            report_items.append({
                "id": task_id,
                "domain": domain,
                "instruction": inst,
                "reference": ref,
                "response": response,
                "eval_type": eval_type,
                "score": score
            })
            
        avg_score = (domain_score / domain_count) if domain_count > 0 else 0.0
        results[domain] = {
            "score": domain_score,
            "count": domain_count,
            "pct": avg_score * 100
        }
        
        overall_total += domain_score
        overall_count += domain_count
        print(f"  -> {domain.capitalize()} Score: {domain_score:.1f}/{domain_count} ({avg_score*100:.1f}%)")
        
    overall_pct = (overall_total / overall_count * 100) if overall_count > 0 else 0.0
    
    print("\n" + "="*30 + " EVALUATION REPORT " + "="*30)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Total Score: {overall_total:.1f}/{overall_count} ({overall_pct:.2f}%)")
    print("-" * 76)
    for dom, metrics in results.items():
        print(f"  {dom.capitalize():<15}: {metrics['score']:.1f}/{metrics['count']} ({metrics['pct']:.1f}%)")
    print("="*76)
    
    # Save Report File named after step or filename
    step = "unknown"
    ckpt_name = Path(checkpoint_path).stem
    step_match = re.search(r"step(\d+)", ckpt_name)
    if step_match:
        step = step_match.group(1)
        
    report_file = REPORTS_DIR / f"eval_report_step_{step}.json"
    report_data = {
        "checkpoint": checkpoint_path,
        "step": step,
        "overall_score": overall_total,
        "overall_count": overall_count,
        "overall_pct": overall_pct,
        "domain_scores": results,
        "results": report_items
    }
    
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"\n✓ Saved evaluation log to {report_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Evaluation Suite")
    parser.add_argument("--checkpoint", default="checkpoints_ultimate/ckpt_step85599.pt", help="Path to checkpoint model file")
    parser.add_argument("--cpu", action="store_true", help="Force run on CPU")
    args = parser.parse_args()
    
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    run_evaluation(args.checkpoint, device=device)
