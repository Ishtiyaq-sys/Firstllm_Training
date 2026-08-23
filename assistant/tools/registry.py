import math
import os
import re
import sys
import subprocess
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Dict, Tuple, Any
from datetime import datetime

from assistant.config import BASE_DIR
from assistant.database import get_db_connection

class BaseTool:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def run(self, arg: str) -> str:
        raise NotImplementedError

class CalculatorTool(BaseTool):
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
            if any(char in arg for char in ["__", "import", "eval", "exec", "os", "sys"]):
                return "Error: Blocked unsafe expression."
            result = eval(arg, {"__builtins__": None}, safe_dict)
            return str(result)
        except Exception as e:
            return f"Error: {e}"

class PythonExecutionTool(BaseTool):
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

        if any(bad in code for bad in ["os.system", "subprocess", "rmdir", "remove", "shutil"]):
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
            return f"Exception during execution: {e}"

class FileSearchTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="file_search",
            description="Search for files in the workspace matching a query pattern."
        )

    def run(self, arg: str) -> str:
        pattern = arg.strip().strip("'\"")
        matches = []
        try:
            for root, dirs, files in os.walk(BASE_DIR):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for file in files:
                    if pattern.lower() in file.lower():
                        matches.append(os.path.relpath(os.path.join(root, file), BASE_DIR))
            if not matches:
                return f"No files matching '{pattern}' found."
            return "\n".join(matches[:10])
        except Exception as e:
            return f"Error: {e}"

class TerminalTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="terminal",
            description="Execute basic terminal commands (e.g. 'ls', 'git log'). Unsafe system commands are blocked."
        )

    def run(self, arg: str) -> str:
        cmd = arg.strip().strip("'\"")
        blocked_keywords = ["rm", "mv", "sudo", "apt", "shutdown", "dd", "format", "reboot", "kill", "chmod"]
        if any(w in cmd.split() for w in blocked_keywords):
            return "Error: Command contains unsafe keywords and was blocked."
        
        try:
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5, cwd=str(BASE_DIR))
            output = res.stdout.strip()
            err = res.stderr.strip()
            if err:
                return f"Stderr: {err}\nStdout: {output}"
            return output if output else "Done (No output)."
        except subprocess.TimeoutExpired:
            return "Error: Command timed out."
        except Exception as e:
            return f"Error running terminal: {e}"

class WebSearchTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="web_search",
            description="Search the web (DuckDuckGo scraper). Returns raw snippets."
        )

    def run(self, arg: str) -> str:
        query = arg.strip().strip("'\"")
        
        # 1. Check SQLite Cache first
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT results_summary FROM search_cache WHERE query = ?", (query.lower(),))
        cached = cursor.fetchone()
        if cached:
            conn.close()
            return f"[cached] {cached['results_summary']}"

        # 2. Live DDG Scrape
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                html = response.read().decode('utf-8', errors='ignore')
                snippets = re.findall(r'<a class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL)
                
                results = []
                for s in snippets:
                    clean_s = re.sub(r'<[^>]+>', '', s).strip()
                    results.append(clean_s)
                
                summary = "\n\n".join(results[:3]) if results else "No results found."
                
                # Update Cache
                cursor.execute(
                    "INSERT OR REPLACE INTO search_cache (query, results_summary, timestamp) VALUES (?, ?, ?)",
                    (query.lower(), summary, datetime.now().isoformat())
                )
                conn.commit()
                conn.close()
                return summary
        except Exception as e:
            conn.close()
            # If offline, fall back to offline dictionary
            fallback_dict = {
                "rope": "Rotary Positional Embeddings encode position coordinates using 2D rotation matrices on query/key pairs.",
                "swiglu": "SwiGLU is a Gated Linear Unit activation with SiLU gating, improving training convergence.",
                "rmsnorm": "RMSNorm is a computationally efficient normalization method that skips mean-offset operations."
            }
            for k, val in fallback_dict.items():
                if k in query.lower():
                    return f"[offline-fallback] {val}"
            return f"Error: Cannot connect to search engine: {e}"

class ReplaceFileContentTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="replace_file_content",
            description="Replace target line content in a file. Format: 'filepath|start_line|end_line|target_str|replacement_str'"
        )

    def run(self, arg: str) -> str:
        parts = arg.split("|")
        if len(parts) < 5:
            return "Error: Expected format 'filepath|start_line|end_line|target_str|replacement_str'"
        filepath_str, start_s, end_s, target_str, replacement_str = parts[0], parts[1], parts[2], parts[3], "|".join(parts[4:])
        
        target_path = Path(BASE_DIR) / filepath_str.strip()
        if not target_path.exists():
            return f"Error: File '{filepath_str}' not found."
            
        try:
            start_line = int(start_s)
            end_line = int(end_s)
            with open(target_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            content_block = "".join(lines[max(0, start_line-1):min(len(lines), end_line)])
            if target_str not in content_block:
                return f"Error: Target string not found in lines {start_line}-{end_line}."
                
            new_block = content_block.replace(target_str, replacement_str, 1)
            lines[max(0, start_line-1):min(len(lines), end_line)] = [new_block]
            
            with open(target_path, "w", encoding="utf-8") as f:
                f.writelines(lines)
            return f"Successfully updated '{filepath_str}'."
        except Exception as e:
            return f"Error modifying file: {e}"


class ASTSymbolSearchTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="ast_symbol_search",
            description="Search for class or function definitions across Python files using AST parsing."
        )

    def run(self, arg: str) -> str:
        import ast
        symbol_query = arg.strip().lower()
        found_symbols = []
        
        for root, _, files in os.walk(BASE_DIR):
            for file in files:
                if file.endswith(".py"):
                    rel_path = os.path.relpath(os.path.join(root, file), BASE_DIR)
                    full_path = os.path.join(root, file)
                    try:
                        with open(full_path, "r", encoding="utf-8") as f:
                            tree = ast.parse(f.read(), filename=file)
                        for node in ast.walk(tree):
                            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                                if symbol_query in node.name.lower():
                                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                                    found_symbols.append(f"{kind} `{node.name}` at {rel_path}:{node.lineno}")
                    except Exception:
                        pass
        if not found_symbols:
            return f"No AST symbols matching '{arg}' found."
        return "\n".join(found_symbols[:15])


class TestRunnerTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="test_runner",
            description="Run unit test suite (e.g. 'pytest' or 'python -m unittest'). Parse results."
        )

    def run(self, arg: str) -> str:
        cmd = arg.strip() if arg.strip() else "python -m unittest discover"
        try:
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=str(BASE_DIR))
            out = res.stdout.strip()
            err = res.stderr.strip()
            status = "PASSED" if res.returncode == 0 else "FAILED"
            return f"Test Run [{status}]\nStdout:\n{out}\nStderr:\n{err}"
        except Exception as e:
            return f"Error executing tests: {e}"


class LinterTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="linter",
            description="Run py_compile syntax validation on a target python file."
        )

    def run(self, arg: str) -> str:
        import py_compile
        filepath = arg.strip()
        full_path = Path(BASE_DIR) / filepath
        if not full_path.exists():
            return f"Error: File '{filepath}' does not exist."
        try:
            py_compile.compile(str(full_path), doraise=True)
            return f"Syntax OK: '{filepath}' compiled cleanly."
        except py_compile.PyCompileError as e:
            return f"Syntax Error in '{filepath}':\n{e}"


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, BaseTool] = {}
        self._register_default_tools()

    def _register_default_tools(self):
        self.register_tool(CalculatorTool())
        self.register_tool(PythonExecutionTool())
        self.register_tool(FileSearchTool())
        self.register_tool(TerminalTool())
        self.register_tool(WebSearchTool())
        self.register_tool(ReplaceFileContentTool())
        self.register_tool(ASTSymbolSearchTool())
        self.register_tool(TestRunnerTool())
        self.register_tool(LinterTool())

    def register_tool(self, tool: BaseTool):
        self.tools[tool.name] = tool

    def execute(self, tool_name: str, arg: str) -> str:
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not registered."
        print(f"[tool] Running {tool_name} with args: '{arg}'")
        return self.tools[tool_name].run(arg)

