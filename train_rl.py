"""
=============================================================================
train_rl.py — SOTA Reinforcement Learning Alignment Pipeline (GRPO + DPO)
=============================================================================

Implements modern Reinforcement Learning from Verifiable Rewards (RLVR):
1. GRPO (Group Relative Policy Optimization - DeepSeek R1 Alignment Style)
2. DPO (Direct Preference Optimization - Pairwise Preference Alignment)
3. Verifiable Rule-Based Reward Engine (Format, Execution, & Correctness)

Designed for easy future fine-tuning on user custom preference datasets.
"""

from __future__ import annotations
import os
import sys
import json
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

from model import GPT
from model_configs import ModelConfig, get_1m_config
from tokenizer import CharacterTokenizer, BaseTokenizer


# =============================================================================
# 1. Verifiable Reward Functions
# =============================================================================

class VerifiableRewardEngine:
    """
    Computes rule-based, verifiable rewards for generated completions:
    1. Format Reward: Check for thought process <thought> and valid tool calling tags.
    2. Python Code Execution Reward: Test if code snippets execute cleanly.
    3. Accuracy Reward: Check exact answer or string matching.
    """

    @staticmethod
    def format_reward(completion: str) -> float:
        reward = 0.0
        if "<thought>" in completion and "</thought>" in completion:
            reward += 0.5
        if "[TOOL:" in completion or "```python" in completion or "### Response:" in completion:
            reward += 0.5
        return reward

    @staticmethod
    def code_execution_reward(completion: str) -> float:
        import io
        import contextlib
        
        # Extract python code blocks if present
        code = completion
        if "```python" in completion:
            code = completion.split("```python")[1].split("```")[0]
        elif "[TOOL: python |" in completion:
            code = completion.split("[TOOL: python |")[1].split("]")[0]
            
        code = code.strip()
        if not code or len(code) < 3:
            return 0.0

        # Safe execution check
        if any(bad in code for bad in ["import os", "sys.exit", "rmdir", "subprocess"]):
            return -0.5

        f_out = io.StringIO()
        try:
            with contextlib.redirect_stdout(f_out):
                exec(code, {"__builtins__": __builtins__, "math": math})
            return 1.0  # Clean execution bonus
        except Exception:
            return -0.5 # Syntax or runtime error penalty

    @staticmethod
    def compute_total_reward(prompt: str, completion: str, expected_answer: Optional[str] = None) -> float:
        r_format = VerifiableRewardEngine.format_reward(completion)
        r_code = VerifiableRewardEngine.code_execution_reward(completion)
        r_correct = 0.0
        if expected_answer and expected_answer.strip().lower() in completion.strip().lower():
            r_correct = 1.0

        return r_format + r_code + r_correct


# =============================================================================
# 2. GRPO & DPO Loss Computations
# =============================================================================

def compute_grpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    input_ids: torch.Tensor,
    rewards: torch.Tensor,
    kl_weight: float = 0.05,
    clip_eps: float = 0.2
) -> torch.Tensor:
    """
    GRPO (Group Relative Policy Optimization) Loss computation.
    
    Args:
        policy_logits: (G, T, V) logits from policy model
        ref_logits:    (G, T, V) logits from reference baseline model
        input_ids:     (G, T) sequence token IDs
        rewards:       (G,) raw float rewards for each candidate in group
        kl_weight:     KL divergence penalty coefficient
        clip_eps:      PPO clipping parameter
    """
    G, T, V = policy_logits.shape

    # Normalize group rewards: A_i = (r_i - mean(r)) / (std(r) + 1e-8)
    r_mean = rewards.mean()
    r_std = rewards.std() + 1e-8
    advantages = (rewards - r_mean) / r_std # (G,)

    # Log probabilities of sequence tokens
    policy_log_probs = F.log_softmax(policy_logits, dim=-1)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)

    # Gather target token log probs: (G, T-1)
    target_ids = input_ids[:, 1:].unsqueeze(-1)
    policy_token_log_probs = policy_log_probs[:, :-1].gather(-1, target_ids).squeeze(-1)
    ref_token_log_probs = ref_log_probs[:, :-1].gather(-1, target_ids).squeeze(-1)

    # Ratio r_t = exp(log_p_new - log_p_old)
    log_ratio = policy_token_log_probs - ref_token_log_probs.detach()
    ratio = torch.exp(log_ratio)

    # Clipped advantage loss per token
    adv_expanded = advantages.unsqueeze(-1).expand_as(ratio)
    surr1 = ratio * adv_expanded
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_expanded
    policy_loss = -torch.min(surr1, surr2).mean()

    # Per-token KL penalty: KL = exp(log_ref - log_policy) - (log_ref - log_policy) - 1
    kl_div = torch.exp(-log_ratio) + log_ratio - 1.0
    kl_loss = kl_div.mean()

    total_loss = policy_loss + kl_weight * kl_loss
    return total_loss


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1
) -> torch.Tensor:
    """
    Direct Preference Optimization (DPO) Loss over paired samples.
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits).mean()
    return loss


# =============================================================================
# 3. RL Training Loop
# =============================================================================

def train_grpo_step(
    policy_model: GPT,
    ref_model: GPT,
    optimizer: torch.optim.Optimizer,
    tokenizer: BaseTokenizer,
    prompt: str,
    group_size: int = 4,
    max_gen_tokens: int = 64,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Executes one GRPO reinforcement learning step for a given prompt:
    1. Sample G completions from policy_model
    2. Compute verifiable rewards
    3. Calculate GRPO advantage loss & update policy weights
    """
    policy_model.train()
    ref_model.eval()

    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # 1. Sample completions
    completions = []
    generated_tensors = []
    with torch.no_grad():
        for _ in range(group_size):
            curr_tensor = prompt_tensor.clone()
            for _ in range(max_gen_tokens):
                logits, _, _ = policy_model(curr_tensor)
                next_token_logits = logits[:, -1, :] / 0.7 # temp=0.7
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                curr_tensor = torch.cat((curr_tensor, next_token), dim=1)
            
            gen_text = tokenizer.decode(curr_tensor[0, len(prompt_ids):].tolist())
            completions.append(gen_text)
            generated_tensors.append(curr_tensor)

    # Stack full group sequence batch: (G, T_seq)
    input_ids = torch.cat(generated_tensors, dim=0)

    # 2. Compute verifiable rewards
    rewards_list = [VerifiableRewardEngine.compute_total_reward(prompt, c) for c in completions]
    rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)

    # 3. Policy & Reference Forward Pass
    policy_logits, _, _ = policy_model(input_ids)
    with torch.no_grad():
        ref_logits, _, _ = ref_model(input_ids)

    # 4. GRPO Loss & Backpropagation
    loss = compute_grpo_loss(policy_logits, ref_logits, input_ids, rewards)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        "grpo_loss": loss.item(),
        "mean_reward": rewards.mean().item(),
        "max_reward": rewards.max().item(),
        "sample_completion": completions[0][:100]
    }


# =============================================================================
# 4. Interactive Command Line & RL Verification
# =============================================================================

def main():
    print("====================================================================")
    print("  REINFORCEMENT LEARNING ALIGNMENT ENGINE (GRPO / DPO)")
    print("====================================================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = get_1m_config()
    sample_corpus = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 #:_()-=\n+*<|>!/.'\"`[]{};,?"
    tokenizer = CharacterTokenizer(text=sample_corpus)
    config.vocab_size = tokenizer.vocab_size

    print(f"[init] Policy model on {device} (vocab_size={config.vocab_size})...")
    policy_model = GPT(config).to(device)
    ref_model = copy.deepcopy(policy_model)
    ref_model.eval()

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=1e-5)

    test_prompt = "### Instruction:\nWrite a python script to calculate 5 factorial.\n\n### Response:\n"
    print(f"[train] Executing GRPO RL Step on test prompt...")
    metrics = train_grpo_step(policy_model, ref_model, optimizer, tokenizer, test_prompt, group_size=4, max_gen_tokens=32, device=device)

    print("\n✓ RL Step Executed Successfully!")
    print(f"  GRPO Loss   : {metrics['grpo_loss']:.4f}")
    print(f"  Mean Reward : {metrics['mean_reward']:.2f}")
    print(f"  Max Reward  : {metrics['max_reward']:.2f}")
    print(f"  Sample Gen  : {metrics['sample_completion']!r}")


if __name__ == "__main__":
    main()
