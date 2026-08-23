"""
=============================================================================
tools.py — Tool-Calling Registry and Tool implementations for MiniGPT
=============================================================================

Defines the base framework for executing external functions (calculator, 
python script execution, file search, and web search) based on model prompts.
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, Tuple

class BaseTool:
    """Base interface for creating model tools."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def run(self, arg: str) -> str:
        raise NotImplementedError


class CalculatorTool(BaseTool):
    """Safely evaluates mathematical expressions."""

    def __init__(self):
        super().__init__(
            name="calculator",
            description="Evaluate mathematical expressions. E.g. '2 + 2' or 'math.sqrt(16)'"
        )

    def run(self, arg: str) -> str:
        arg = arg.strip().strip("'\"")
        safe_dict = {
            "abs": abs, "round": round, "max": max, "min": min, "sum": sum,
            "pow": pow, "math": math, "sin": math.sin, "cos": math.cos,
            "tan": math.tan, "sqrt": math.sqrt, "pi": math.pi, "e": math.e
        }
        try:
            # Block python reflection or system access
            if any(char in arg for char in ["__", "import", "eval", "exec", "os", "sys"]):
                return "Error: Blocked unsafe expression."
            result = eval(arg, {"__builtins__": None}, safe_dict)
            return str(result)
        except Exception as e:
            return f"Error evaluating math: {str(e)}"


class PythonExecutionTool(BaseTool):
    """Executes a simple Python code block and captures output."""

    def __init__(self):
        super().__init__(
            name="python",
            description="Run a simple Python script. Capture stdout."
        )

    def run(self, arg: str) -> str:
        import io
        code = arg.strip().strip("'\"")
        if code.startswith("```python"):
            code = code[9:]
        if code.endswith("```"):
            code = code[:-3]
        code = code.strip()

        # Simple sandbox-like checks
        if any(bad in code for bad in ["os.system", "subprocess", "rmdir", "remove", "shutil", "open"]):
            return "Error: Unsafe operation detected."

        old_stdout = sys.stdout
        old_stderr = sys.stderr
        redirected_output = sys.stdout = io.StringIO()
        redirected_error = sys.stderr = io.StringIO()

        locs = {}
        try:
            exec(code, {"__builtins__": __builtins__, "math": math}, locs)
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            stdout = redirected_output.getvalue()
            stderr = redirected_error.getvalue()
            if stderr:
                return f"Stderr: {stderr}\nStdout: {stdout}"
            return stdout.strip() if stdout.strip() else "Executed successfully."
        except Exception as e:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            return f"Exception during execution: {str(e)}"


class FileSearchTool(BaseTool):
    """Searches workspace for files containing a specific pattern."""

    def __init__(self, workspace_dir: str):
        super().__init__(
            name="file_search",
            description="Search for files in the workspace matching a query pattern."
        )
        self.workspace_dir = Path(workspace_dir)

    def run(self, arg: str) -> str:
        pattern = arg.strip().strip("'\"")
        matches = []
        try:
            for root, dirs, files in os.walk(self.workspace_dir):
                # ignore hidden directories
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for file in files:
                    if pattern.lower() in file.lower():
                        matches.append(os.path.relpath(os.path.join(root, file), self.workspace_dir))
            if not matches:
                return f"No files matching '{pattern}' found."
            return "\n".join(matches[:10])  # limit to 10 files
        except Exception as e:
            return f"Error: {str(e)}"


class WebSearchTool(BaseTool):
    """Mock web search provider to inject external context."""

    def __init__(self):
        super().__init__(
            name="web_search",
            description="Search the web for information."
        )

    def run(self, arg: str) -> str:
        query = arg.strip().strip("'\"").lower()
        
        # Hardcode some nice educational answers for typical test queries
        if "rope" in query or "rotary" in query:
            return "Web Search: Rotary Positional Embedding (RoPE) encodes relative position by multiplying Query and Key representations by a rotation matrix."
        if "swiglu" in query:
            return "Web Search: SwiGLU is a gated linear unit activation function combining Swish (SiLU) and linear projection, widely used in models like LLaMA."
        if "rmsnorm" in query:
            return "Web Search: RMSNorm simplifies LayerNorm by scaling only by the root-mean-square of the input, skipping mean calculation for speed."
        
        return f"Web Search results for '{query}':\n1. MiniGPT architecture upgrades successfully completed.\n2. Modern transformers leverage BPE, RoPE, RMSNorm, and tool calling."


class ToolRegistry:
    """Manages collection of available tools and coordinates executions."""

    def __init__(self):
        self.tools: Dict[str, BaseTool] = {}

    def register_tool(self, tool: BaseTool):
        self.tools[tool.name] = tool

    def execute(self, tool_name: str, arg: str) -> str:
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not registered."
        return self.tools[tool_name].run(arg)
