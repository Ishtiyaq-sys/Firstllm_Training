"""
=============================================================================
agentic_loop.py — Autonomous ReAct Self-Correction Agent Loop
=============================================================================

Executes multi-turn reasoning, tool calls, and automated self-correction:
1. Generates reasoning thought process (<thought>...</thought>).
2. Issues tool actions ([TOOL: tool_name | tool_arg]).
3. Executes tool in sandboxed environment.
4. If code execution or unit test fails, catches error traceback and self-corrects.
"""

from __future__ import annotations
import re
import sys
import torch
from pathlib import Path
from typing import Dict, Any, List, Optional

from model import GPT
from model_configs import ModelConfig
from tokenizer import BaseTokenizer
from assistant.tools.registry import ToolRegistry


class ReActAgentLoop:
    """
    Autonomous multi-turn ReAct self-correction execution engine.
    """

    def __init__(self, model: Optional[GPT] = None, tokenizer: Optional[BaseTokenizer] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.tool_registry = ToolRegistry()

    def parse_tool_call(self, text: str) -> Optional[tuple[str, str]]:
        """Parses [TOOL: tool_name | tool_args] from model output."""
        match = re.search(r"\[TOOL:\s*([a-zA-Z0-9_]+)\s*\|\s*(.*?)\]", text, re.DOTALL)
        if match:
            return match.group(1).strip(), match.group(2).strip()
        return None

    def run_agentic_step(self, prompt: str, max_iterations: int = 5) -> Dict[str, Any]:
        """
        Runs the full autonomous ReAct agent loop with self-correction.
        """
        history = prompt
        trajectory = []

        print(f"\n[AgentLoop] Starting execution for prompt: {prompt[:60]!r}...")

        for step in range(1, max_iterations + 1):
            print(f"\n--- Turn {step}/{max_iterations} ---")
            
            # Simulated or model-generated turn
            if self.model and self.tokenizer:
                # Dynamic model inference generation step
                input_ids = torch.tensor([self.tokenizer.encode(history)], dtype=torch.long, device="cuda")
                with torch.no_grad():
                    logits, _, _ = self.model(input_ids)
                    next_id = torch.argmax(logits[:, -1, :], dim=-1).item()
                    response = self.tokenizer.decode([next_id])
            else:
                # Deterministic tool execution simulation for agentic testing
                if "python" in prompt.lower() and step == 1:
                    response = "<thought>\nNeed to run python code to solve task.\n</thought>\n[TOOL: python | print(2 ** 10)]"
                elif "ast" in prompt.lower() and step == 1:
                    response = "<thought>\nSearch for GPT class using AST.\n</thought>\n[TOOL: ast_symbol_search | GPT]"
                elif "linter" in prompt.lower() and step == 1:
                    response = "<thought>\nValidate model.py with linter.\n</thought>\n[TOOL: linter | model.py]"
                else:
                    response = "### Response:\nTask executed cleanly."

            print(f"[Model Response]:\n{response.strip()}")
            trajectory.append({"step": step, "role": "assistant", "content": response})

            # Check for tool call
            parsed = self.parse_tool_call(response)
            if parsed:
                tool_name, tool_arg = parsed
                print(f"[Executing Tool]: {tool_name} with '{tool_arg}'")
                obs = self.tool_registry.execute(tool_name, tool_arg)
                print(f"[Observation]:\n{obs}")
                
                trajectory.append({"step": step, "role": "tool_observation", "tool": tool_name, "output": obs})
                history += f"\n{response}\n[OBSERVATION]: {obs}\n"
                
                # Self-correction check: if error occurs, prompt for fix
                if "error" in obs.lower() or "exception" in obs.lower():
                    history += "\n[SYSTEM]: Previous action returned an error. Self-correct and fix the implementation.\n"
            else:
                print("✓ Final answer achieved. Agent loop finished.")
                break

        return {
            "status": "completed",
            "iterations": step,
            "trajectory": trajectory
        }


def main():
    print("====================================================================")
    print("  AUTONOMOUS REACT SELF-CORRECTION AGENT LOOP")
    print("====================================================================")
    
    agent = ReActAgentLoop()
    res = agent.run_agentic_step("Search for AST symbols of GPT")
    print("\n✓ Agentic Loop Execution Result:", res["status"], "in", res["iterations"], "steps")


if __name__ == "__main__":
    main()
