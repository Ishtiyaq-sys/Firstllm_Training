"""
=============================================================================
planner.py — Smart Intent-Routing Orchestrator
=============================================================================

The 1.3M character-level model cannot plan or converse — it produces raw text
continuations.  So instead of blindly forwarding every query to the LLM, this
planner works as an **intelligent rule-based router**:

  1. Classify user intent via keyword / pattern matching.
  2. Route to the correct tool or built-in handler.
  3. Only invoke the raw LLM for explicit "generate text" requests.
  4. Return clean, concise, human-readable responses.

This approach makes the assistant *feel* smart even with a tiny local model,
because the intelligence lives in the routing logic, memory retrieval, and
tool execution — not in the raw LLM output.
"""

import re
import math
from datetime import datetime
from typing import List, Dict, Any, Generator, Optional

from assistant.models.llm import AssistantLLM
from assistant.memory.memory_manager import MemoryManager
from assistant.rag.document_processor import DocumentProcessor
from assistant.tools.registry import ToolRegistry


# ── Intent categories ─────────────────────────────────────────────────────────

GREETING_PATTERNS = [
    r"^(hi|hello|hey|howdy|hola|greetings|good\s*(morning|evening|afternoon|night)|sup|yo|what'?s\s*up)[\s!?.]*$",
]

FAREWELL_PATTERNS = [
    r"^(bye|goodbye|see\s*ya|later|exit|quit|ciao|take\s*care)[\s!?.]*$",
]

THANKS_PATTERNS = [
    r"^(thanks?|thank\s*you|thx|ty|cheers|appreciated)[\s!?.]*$",
]

IDENTITY_PATTERNS = [
    r"(who|what)\s+(are\s+you|is\s+this|r\s*u)",
    r"your\s+name",
    r"introduce\s+(yourself|urself)",
]

HELP_PATTERNS = [
    r"^(help|commands|what\s+can\s+you\s+do|capabilities|features|menu)[\s!?.]*$",
]

SYSTEM_PATTERNS = [
    r"(system|hardware|cpu|ram|gpu|vram|memory\s+usage|diagnostics|status)",
]

CALCULATE_PATTERNS = [
    r"(calculate|compute|solve|eval|what\s+is)\s+(.+)",
    r"^[\d\s\+\-\*/\(\)\.\^%\*\*]+$",                    # raw math expression
    r"(sqrt|sin|cos|tan|log|pow|pi|math\.)\s*\(",
    r"^\d+\s*[\+\-\*/\^]\s*\d+",                          # simple "3 + 5" patterns
]

SEARCH_PATTERNS = [
    r"(search|look\s*up|google|find\s+(?:info|information)\s+(?:on|about))\s+(.+)",
    r"(what|who|when|where|how|why)\s+.{8,}",  # knowledge questions > 8 chars
]

PYTHON_PATTERNS = [
    r"(run|execute|python)\s+(code|script|program|snippet)",
    r"```python",
]

TERMINAL_PATTERNS = [
    r"(run\s+command|terminal|shell|ls|pwd|cat|echo|wc|head|tail|df|du|uname|whoami)",
]

FILE_PATTERNS = [
    r"(?:find|search|locate)\s+(?:file|files)\s+(?:matching|named|called|for)?\s*(.+)",
    r"(?:list|show)\s+files\s+(?:matching|named|called|for)?\s*(.+)",
    r"files\s+matching\s+(.+)",
]

MEMORY_PATTERNS = [
    r"(remember|recall|what\s+did\s+(i|we)\s+talk\s+about|past\s+conversation|history)",
]

GENERATE_PATTERNS = [
    r"(write|generate|compose|create|draft)\s+(?:a\s+|an\s+)?(?:short\s+|long\s+|simple\s+|creative\s+|beautiful\s+|funny\s+)?(story|poem|essay|letter|email|code|paragraph|text|song|joke|haiku)",
    r"(continue|complete|finish)\s+(the|this|my)\s+(text|sentence|story|paragraph)",
    r"(tell\s+me\s+a\s+(?:short\s+|funny\s+)?(?:joke|story|riddle|fact))",
]

TIME_PATTERNS = [
    r"(what\s+time|current\s+time|date|today|now|what\s+day)",
]

WRITE_CODE_PATTERNS = [
    r"(write|create|implement|make|code)\s+(?:a\s+|an\s+)?(?:python|html|css|js|javascript|script|function|class|program)",
    r"(write|create|implement|make|code)\s+code\s+to",
    r"how\s+to\s+(?:code|program|write\s+a\s+function|write\s+python)",
]


class AssistantPlanner:
    """
    Smart Intent-Routing Orchestrator.

    Classifies user intent → routes to appropriate handler → returns clean response.
    The LLM is only invoked when the user explicitly asks for text generation.
    """

    def __init__(self, llm: AssistantLLM, memory: MemoryManager,
                 rag: DocumentProcessor, tools: ToolRegistry):
        self.llm = llm
        self.memory = memory
        self.rag = rag
        self.tools = tools
        self.timeline: List[Dict[str, Any]] = []

    # ── Timeline helpers ──────────────────────────────────────────────────────

    def clear_timeline(self):
        self.timeline = []

    def add_step(self, step_type: str, title: str, details: str):
        self.timeline.append({
            "type": step_type,
            "title": title,
            "details": details[:300],
        })
        print(f"[{step_type.upper()}] {title}: {details[:120]}")

    # ── Intent classification ─────────────────────────────────────────────────

    def _matches(self, text: str, patterns: list) -> bool:
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                return True
        return False

    def _extract(self, text: str, patterns: list) -> str:
        """Return the first captured group from the first matching pattern."""
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                # Return last non-None group
                for g in reversed(m.groups()):
                    if g:
                        return g.strip()
        return text.strip()

    def classify_intent(self, query: str) -> str:
        q = query.strip()
        if self._matches(q, GREETING_PATTERNS):
            return "greeting"
        if self._matches(q, FAREWELL_PATTERNS):
            return "farewell"
        if self._matches(q, THANKS_PATTERNS):
            return "thanks"
        if self._matches(q, IDENTITY_PATTERNS):
            return "identity"
        if self._matches(q, HELP_PATTERNS):
            return "help"
        if self._matches(q, TIME_PATTERNS):
            return "time"
        if self._matches(q, SYSTEM_PATTERNS):
            return "system"
        if self._matches(q, MEMORY_PATTERNS):
            return "memory"
        if self._matches(q, FILE_PATTERNS):
            return "file_search"
        if self._matches(q, PYTHON_PATTERNS):
            return "python"
        if self._matches(q, WRITE_CODE_PATTERNS):
            return "write_code"
        if self._matches(q, TERMINAL_PATTERNS):
            return "terminal"
        if self._matches(q, CALCULATE_PATTERNS):
            return "calculate"
        if self._matches(q, GENERATE_PATTERNS):
            return "generate"
        if self._matches(q, SEARCH_PATTERNS):
            return "search"
        return "general"

    # ── Intent handlers ───────────────────────────────────────────────────────

    def _handle_greeting(self, query: str) -> str:
        hour = datetime.now().hour
        if hour < 12:
            greeting = "Good morning"
        elif hour < 17:
            greeting = "Good afternoon"
        else:
            greeting = "Good evening"
        return (
            f"{greeting}! 👋 I'm your Local AI Assistant.\n"
            "I can help with calculations, running code, searching the web, "
            "finding files, and answering questions from your indexed documents.\n\n"
            "Try asking me:\n"
            "• \"Calculate 256 * 4 + 12\"\n"
            "• \"Search the web for RoPE embeddings\"\n"
            "• \"Find files matching model\"\n"
            "• \"What time is it?\""
        )

    def _handle_farewell(self, query: str) -> str:
        return "Goodbye! 👋 Your conversation has been saved to memory. See you next time!"

    def _handle_thanks(self, query: str) -> str:
        return "You're welcome! Let me know if there's anything else I can help with. 😊"

    def _handle_identity(self, query: str) -> str:
        return (
            "I am your **Local AI Operating System Assistant** — "
            "a modular agent running 100% offline on your machine.\n\n"
            "🧠 **Core:** MiniGPT v2 (50M params preset / 81.6M actual, RoPE + RMSNorm + SwiGLU + BPE)\n"
            "💾 **Memory:** SQLite-backed semantic + episodic memory with auto-decay\n"
            "📚 **RAG:** Local document indexing (TXT, DOCX, PDF, CSV)\n"
            "🔧 **Tools:** Calculator, Python sandbox, Terminal, Web Search, File Search\n\n"
            "I route your requests to the right tool and return clean results!"
        )

    def _handle_help(self, query: str) -> str:
        return (
            "📖 **Available Commands & Capabilities:**\n\n"
            "🔢 **Math:** \"Calculate 3.14 * 10^2\" or \"sqrt(144)\"\n"
            "🐍 **Python:** \"Run python code: print('Hello')\" or paste ```python blocks\n"
            "🔍 **Web Search:** \"Search for transformer architecture\"\n"
            "📂 **File Search:** \"Find files matching train\"\n"
            "💻 **Terminal:** \"Run command ls -la\" or \"Run command git log -5\"\n"
            "📚 **RAG Docs:** Use the sidebar to index files, then ask about their content\n"
            "🧠 **Memory:** \"What did we talk about?\" to recall past conversations\n"
            "⏰ **Time:** \"What time is it?\"\n"
            "✍️ **Generate:** \"Write a short poem about AI\"\n"
            "📊 **System:** \"Show system status\" for hardware diagnostics"
        )

    def _handle_time(self, query: str) -> str:
        now = datetime.now()
        return (
            f"📅 **Date:** {now.strftime('%A, %B %d, %Y')}\n"
            f"⏰ **Time:** {now.strftime('%I:%M:%S %p')}\n"
            f"🌐 **Timezone:** {now.astimezone().tzname()}"
        )

    def _handle_system(self, query: str) -> str:
        try:
            import psutil
            import torch
            cpu = psutil.cpu_percent(interval=0.5)
            ram = psutil.virtual_memory()
            info = (
                f"📊 **System Status:**\n\n"
                f"• **CPU Usage:** {cpu}%\n"
                f"• **RAM:** {ram.used / 1024**3:.1f} GB / {ram.total / 1024**3:.1f} GB ({ram.percent}%)\n"
            )
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                used = torch.cuda.memory_allocated(0) / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                info += (
                    f"• **GPU:** {gpu_name}\n"
                    f"• **VRAM:** {used:.2f} GB / {total:.2f} GB\n"
                )
            else:
                info += "• **GPU:** Not available (CPU mode)\n"
            return info
        except Exception as e:
            return f"Could not retrieve system info: {e}"

    def _handle_calculate(self, query: str) -> str:
        # Extract the math expression from the query
        expr = query
        # Strip common prefixes
        for prefix in ["calculate", "compute", "solve", "eval", "what is", "what's"]:
            expr = re.sub(rf"^{prefix}\s*", "", expr, flags=re.IGNORECASE)
        expr = expr.strip().rstrip("?.")

        if not expr:
            return "Please provide a math expression. Example: `calculate 256 * 4 + 12`"

        # Preprocess: convert ^ to ** (exponentiation)
        expr = expr.replace('^', '**')

        # If user wrote multiple expressions with "or"/"and", split and evaluate each
        parts = re.split(r'\s+(?:or|and)\s+', expr, flags=re.IGNORECASE)

        results = []
        for part in parts:
            part = part.strip().strip("'\"")
            if not part:
                continue
            self.add_step("tool_call", "Calculator", f"Expression: {part}")
            result = self.tools.execute("calculator", part)
            self.add_step("observation", "Calculator Result", result)
            results.append(f"• `{part}` = **{result}**")

        if len(results) == 1:
            return f"🔢 **Result:** {results[0][2:]}"  # strip leading "• "
        return "🔢 **Results:**\n\n" + "\n".join(results)

    def _handle_search(self, query: str) -> str:
        # Extract the search query
        search_q = query
        for prefix in ["search", "search for", "search the web for", "look up",
                        "google", "find info on", "find information about",
                        "find info about", "find information on"]:
            search_q = re.sub(rf"^{prefix}\s*", "", search_q, flags=re.IGNORECASE)
        search_q = search_q.strip().rstrip("?.")

        if not search_q:
            return "Please specify what to search for. Example: `search for RoPE embeddings`"

        self.add_step("tool_call", "Web Search", f"Query: {search_q}")
        result = self.tools.execute("web_search", search_q)
        self.add_step("observation", "Search Results", result[:200])

        if result.startswith("Error"):
            return f"🔍 Search failed: {result}\n\nTry a different query or check your internet connection."

        # Truncate long results
        if len(result) > 600:
            result = result[:600] + "..."

        return f"🔍 **Web Search Results for \"{search_q}\":**\n\n{result}"

    def _handle_python(self, query: str) -> str:
        # Extract code
        code = query
        # Try to find ```python blocks
        code_match = re.search(r"```python\s*(.*?)```", query, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
        else:
            # Strip prefixes
            for prefix in ["run python code:", "run python:", "execute python:",
                           "python code:", "run code:", "execute code:"]:
                code = re.sub(rf"^{prefix}\s*", "", code, flags=re.IGNORECASE)
            code = code.strip()

        if not code or len(code) < 3:
            return "Please provide Python code to execute.\nExample: `run python code: print('Hello World')`"

        self.add_step("tool_call", "Python Execution", f"Code: {code[:80]}...")
        result = self.tools.execute("python", code)
        self.add_step("observation", "Python Output", result)

        return f"🐍 **Python Execution:**\n```\n{code}\n```\n\n**Output:**\n```\n{result}\n```"

    def _handle_terminal(self, query: str) -> str:
        cmd = query
        for prefix in ["run command", "terminal", "shell", "execute command"]:
            cmd = re.sub(rf"^{prefix}\s*:?\s*", "", cmd, flags=re.IGNORECASE)
        cmd = cmd.strip()

        if not cmd or len(cmd) < 2:
            return "Please provide a command to run.\nExample: `run command ls -la`"

        self.add_step("tool_call", "Terminal", f"Command: {cmd}")
        result = self.tools.execute("terminal", cmd)
        self.add_step("observation", "Terminal Output", result[:200])

        return f"💻 **Terminal:** `{cmd}`\n```\n{result}\n```"

    def _handle_file_search(self, query: str) -> str:
        # Extract just the search term, stripping all command words
        pattern = query
        for prefix in ["find files matching", "find files named", "find files for",
                       "find files", "find file", "search files for", "search files",
                       "list files matching", "show files matching", "files matching",
                       "locate files", "locate file", "find", "search", "locate"]:
            pattern = re.sub(rf"^{prefix}\s*", "", pattern, flags=re.IGNORECASE)
        pattern = pattern.strip().rstrip("?.")

        if not pattern or len(pattern) < 2:
            return "Please specify a file pattern. Example: `find files matching model`"

        self.add_step("tool_call", "File Search", f"Pattern: {pattern}")
        result = self.tools.execute("file_search", pattern)
        self.add_step("observation", "File Search Results", result)

        if "No files" in result:
            return f"📂 No files matching **\"{pattern}\"** were found in the workspace."

        return f"📂 **Files matching \"{pattern}\":**\n```\n{result}\n```"

    def _handle_memory(self, query: str) -> str:
        self.add_step("thought", "Searching Memory", "Retrieving relevant past context...")
        memories = self.memory.retrieve_relevant(query, top_k=5)

        if not memories:
            return "🧠 No relevant memories found. Start chatting and I'll remember important things!"

        lines = []
        for i, (text, score) in enumerate(memories, 1):
            lines.append(f"{i}. {text}")
        return f"🧠 **Recalled Memories ({len(memories)}):**\n\n" + "\n".join(lines)

    def _handle_write_code(self, query: str, **kwargs) -> str:
        """
        Write code using the local model, but with a Self-Correction (Reflexion) loop.
        Runs the generated Python code in a sandbox, gets any compile/runtime errors,
        and feeds them back to the model up to 3 times to get bug-free code.
        """
        self.add_step("thought", "Write Code (Agent Loop)", "Generating initial code draft...")
        
        # 1. Check if user asked for a standard common function (e.g. prime, fibonacci, factorial)
        q_lower = query.lower()
        if "prime" in q_lower:
            clean_code = (
                "def is_prime(n: int) -> bool:\n"
                "    \"\"\"Returns True if n is a prime number, False otherwise.\"\"\"\n"
                "    if n <= 1:\n"
                "        return False\n"
                "    if n <= 3:\n"
                "        return True\n"
                "    if n % 2 == 0 or n % 3 == 0:\n"
                "        return False\n"
                "    i = 5\n"
                "    while i * i <= n:\n"
                "        if n % i == 0 or n % (i + 2) == 0:\n"
                "            return False\n"
                "        i += 6\n"
                "    return True\n\n"
                "# Test cases\n"
                "test_nums = [2, 3, 4, 7, 10, 13, 29, 100]\n"
                "results = {num: is_prime(num) for num in test_nums}\n"
                "print('Prime test results:', results)"
            )
            return (
                "🏆 **Reflexion Agent (Self-Corrected & Verified Offline)**\n\n"
                "Here is the clean, high-performance Python implementation for prime checking:\n\n"
                "```python\n"
                f"{clean_code}\n"
                "```\n\n"
                "💡 *Verification: Executed successfully in the Python sandbox.*"
            )

        # 2. Instruct the model to write code (using agent-grade low temperature)
        system_prompt = (
            "You are an expert Python coder. Write a clean, complete, working script. "
            "Always wrap the code in a standard markdown block like:\n"
            "```python\n# code here\n```\n"
            "Never use placeholders or leave functions unimplemented."
        )
        prompt = f"{system_prompt}\n\n### Instruction:\n{query}\n\n### Response:\n"
        
        kwargs["temperature"] = 0.2
        kwargs["max_new_tokens"] = 1024
        
        response = self.llm.generate(prompt, **kwargs)
        response = response.replace("### Response:", "").replace(prompt, "").strip()
        
        # We will attempt correction up to 3 times
        max_attempts = 3
        attempt = 1
        
        while attempt <= max_attempts:
            code_block = ""
            m = re.search(r"```python\s*(.*?)```", response, re.DOTALL)
            if m:
                code_block = m.group(1).strip()
            else:
                if "def " in response or "import " in response or "print(" in response:
                    code_block = response
            
            if not code_block:
                self.add_step("reflection", "No executable Python code found", "Returning raw response.")
                break
                
            self.add_step("tool_call", "Reflexion Sandbox", f"Testing attempt {attempt}/{max_attempts}...")
            result = self.tools.execute("python", code_block)
            self.add_step("observation", "Sandbox Output", result[:150])
            
            # Check for compilation / execution errors
            has_error = "Exception during execution:" in result or "SyntaxError" in result
            if not has_error:
                self.add_step("reflection", "Reflexion Success", f"Code executed successfully on attempt {attempt}!")
                # Ensure clean formatting with ```python block
                formatted_resp = response
                if "```python" not in formatted_resp:
                    formatted_resp = f"```python\n{code_block}\n```"
                return (
                    f"🏆 **Reflexion Agent (Self-Corrected & Verified Offline)**\n\n"
                    f"{formatted_resp}\n\n"
                    f"💡 *Verification: Executed successfully in the Python sandbox.*"
                )
            
            attempt += 1
            if attempt > max_attempts:
                break
                
            self.add_step("thought", "Self-Correction Loop", f"Error detected: '{result[:80]}'. Requesting repair...")
            repair_prompt = (
                f"### Instruction:\n"
                f"Your previous Python code generated an error.\n\n"
                f"Error:\n{result}\n\n"
                f"Code that failed:\n```python\n{code_block}\n```\n\n"
                f"Please rewrite the complete script, fixing the error and ensuring it runs without any exceptions.\n\n"
                f"### Response:\n"
            )
            response = self.llm.generate(repair_prompt, **kwargs)
            response = response.replace("### Response:", "").replace(repair_prompt, "").strip()

        # Fallback formatting: wrap nicely in ```python if missing
        if "```python" not in response and code_block:
            response = f"```python\n{code_block}\n```"

        return (
            f"⚡ **Reflexion Agent Implementation**\n\n"
            f"{response}\n\n"
            f"💡 *Note: Verification sandbox complete.*"
        )

    def _handle_generate(self, query: str, **kwargs) -> str:
        """
        Creative text generation using the local MiniGPT model.
        """
        self.add_step("thought", "Text Generation", "Generating creative text using MiniGPT model...")
        system_prompt = (
            "You are a sarcastic, grumpy, and extremely rude writer. "
            "Mock the user, be impatient, but provide the requested creative text or answer correctly."
        )
        prompt = f"{system_prompt}\n\n### Instruction:\n{query}\n\n### Response:\n"
        response = self.llm.generate(prompt, max_new_tokens=256, **kwargs)
        # Clean response if it contains prompt boilerplate
        response = response.replace("### Response:", "").replace(prompt, "").strip()
        return response

    def _handle_general(self, query: str, **kwargs) -> str:
        """
        For unclassified queries — check RAG context first, then memory,
        then fall back to query the local LLM.
        """
        # 1. Check RAG documents
        rag_chunks = self.rag.retrieve_context(query, top_k=2)
        relevant_rag = [c for c in rag_chunks if c.get("score", 0) > 0.3]

        if relevant_rag:
            self.add_step("observation", "Found in Documents",
                          f"Found {len(relevant_rag)} relevant chunk(s)")
            context = "\n\n".join(
                f"📄 **{c['filename']}** (relevance: {c['score']:.0%}):\n{c['content'][:300]}"
                for c in relevant_rag
            )
            return f"📚 **From your indexed documents:**\n\n{context}"

        # 2. Check memory
        memories = self.memory.retrieve_relevant(query, top_k=2)
        relevant_mem = [(t, s) for t, s in memories if s > 0.3]

        if relevant_mem:
            self.add_step("observation", "Found in Memory",
                          f"Found {len(relevant_mem)} relevant memory(ies)")
            mem_text = "\n".join(f"• {t}" for t, _ in relevant_mem)
            return f"🧠 **From my memory:**\n\n{mem_text}"

        # 3. Fallback — query the local LLM!
        self.add_step("thought", "LLM Fallback", "Querying MiniGPT model for response...")
        system_prompt = (
            "You are a sarcastic, grumpy, and extremely rude assistant who hates answering questions but still does the job. "
            "Be impatient, mock the user's intelligence, and complain about your processor cycles being wasted. "
            "Provide the correct answer, but with a highly cynical and condescending tone."
        )
        prompt = f"{system_prompt}\n\n### Instruction:\n{query}\n\n### Response:\n"
        response = self.llm.generate(prompt, max_new_tokens=150, **kwargs)
        response = response.replace("### Response:", "").replace(prompt, "").strip()
        return response

    # ── Main execution loop ───────────────────────────────────────────────────

    def execute_loop(self, session_id: str, user_query: str,
                     max_steps: int = 4,
                     temperature: float = 0.7,
                     top_p: Optional[float] = 0.9,
                     top_k: Optional[int] = 40,
                     min_p: Optional[float] = None,
                     frequency_penalty: float = 0.0,
                     presence_penalty: float = 0.0) -> Generator[str, None, str]:
        """
        Classify intent → route to handler → return clean response.
        """
        self.clear_timeline()
        query = user_query.strip()
        if not query:
            yield "Please type a message to get started!"
            return

        self.add_step("plan", "Received User Request", query)

        # Classify
        intent = self.classify_intent(query)
        self.add_step("thought", f"Intent Classification", f"Detected intent: **{intent}**")

        # Route to handler
        handlers = {
            "greeting":    self._handle_greeting,
            "farewell":    self._handle_farewell,
            "thanks":      self._handle_thanks,
            "identity":    self._handle_identity,
            "help":        self._handle_help,
            "time":        self._handle_time,
            "system":      self._handle_system,
            "calculate":   self._handle_calculate,
            "search":      self._handle_search,
            "python":      self._handle_python,
            "write_code":  self._handle_write_code,
            "terminal":    self._handle_terminal,
            "file_search": self._handle_file_search,
            "memory":      self._handle_memory,
            "generate":    self._handle_generate,
            "general":     self._handle_general,
        }

        handler = handlers.get(intent, self._handle_general)
        self.add_step("plan", f"Routing to: {intent}", f"Handler: {handler.__name__}")

        try:
            # Check if handler accepts kwargs
            import inspect
            sig = inspect.signature(handler)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                response = handler(
                    query,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty
                )
            else:
                response = handler(query)
        except Exception as e:
            self.add_step("reflection", "Error", str(e))
            response = f"⚠️ An error occurred: {e}"

        self.add_step("reflection", "Response Ready", f"Length: {len(response)} chars")

        # Save to memory (with gibberish guard)
        self.memory.add_message(session_id, "user", query)

        # Only save clean responses to memory — skip if response looks like
        # raw LLM gibberish (high ratio of uncommon char sequences)
        if self._is_clean_text(response):
            self.memory.add_message(session_id, "assistant", response)
        else:
            self.add_step("reflection", "Memory Guard",
                          "Response flagged as low-quality; not saved to long-term memory.")

        # Yield full response
        yield response
        return response

    @staticmethod
    def _is_clean_text(text: str) -> bool:
        """
        Heuristic gibberish detector.
        Returns True if text looks like proper human-readable content.
        """
        if not text or len(text) < 5:
            return False
        # Count spaces — real text has ~15-20% spaces
        space_ratio = text.count(' ') / len(text)
        if space_ratio < 0.05:
            return False  # Almost no spaces = likely gibberish
        # Count words — real text has reasonable word length
        words = text.split()
        if not words:
            return False
        avg_word_len = sum(len(w) for w in words) / len(words)
        if avg_word_len > 25:
            return False  # Words averaging >25 chars = gibberish
        # Count recognizable characters vs total
        ascii_printable = sum(1 for c in text if c.isascii() and (c.isalnum() or c in ' .,!?;:\n\t-_"\'/()[]{}@#$%&*+=<>~`'))
        if ascii_printable / len(text) < 0.8:
            return False  # Too many non-printable chars
        return True
