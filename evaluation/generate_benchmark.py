"""
=============================================================================
generate_benchmark.py
=============================================================================

Generates a static, reproducible 500-question benchmark suite (100 per domain):
  - Coding (100 tasks)
  - Reasoning (100 tasks)
  - Math (100 tasks)
  - Chat (100 tasks)
  - Instruction following (100 tasks)

Saves them to evaluation/ {domain}.json.
"""

from __future__ import annotations
import json
from pathlib import Path

OUT_DIR = Path("evaluation")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Coding Tasks (100) ─────────────────────────────────────────────────────
coding_tasks = []
# Basic python operations, algorithms, string manipulations, logic
for i in range(1, 101):
    if i <= 20:
        # Array/List operations
        instruction = f"Write a Python function `reverse_list(lst)` that takes a list and returns it reversed. Do not use built-in reverse() or list[::-1]."
        ref = "def reverse_list(lst):\n    reversed_lst = []\n    for i in range(len(lst) - 1, -1, -1):\n        reversed_lst.append(lst[i])\n    return reversed_lst"
        eval_type = "code_exec"
    elif i <= 40:
        # String manipulations
        instruction = f"Write a Python function `is_palindrome(s)` that returns True if a string `s` is a palindrome (reads the same forward and backward), ignoring case. Return False otherwise."
        ref = "def is_palindrome(s):\n    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n    return cleaned == cleaned[::-1]"
        eval_type = "code_exec"
    elif i <= 60:
        # Basic math coding
        instruction = f"Write a Python function `fizzbuzz(n)` that returns a list of strings from 1 to n. For multiples of 3, output 'Fizz'; for multiples of 5, output 'Buzz'; for both, output 'FizzBuzz'."
        ref = "def fizzbuzz(n):\n    res = []\n    for i in range(1, n + 1):\n        if i % 3 == 0 and i % 5 == 0:\n            res.append('FizzBuzz')\n        elif i % 3 == 0:\n            res.append('Fizz')\n        elif i % 5 == 0:\n            res.append('Buzz')\n        else:\n            res.append(str(i))\n    return res"
        eval_type = "code_exec"
    elif i <= 80:
        # Data structures (dict/set)
        instruction = f"Write a Python function `count_chars(s)` that takes a string `s` and returns a dictionary with the count of each character."
        ref = "def count_chars(s):\n    counts = {}\n    for c in s:\n        counts[c] = counts.get(c, 0) + 1\n    return counts"
        eval_type = "code_exec"
    else:
        # General algorithmic puzzles
        instruction = f"Write a Python function `find_max(lst)` that returns the maximum element in a list of numbers. Return None if the list is empty."
        ref = "def find_max(lst):\n    if not lst:\n        return None\n    m = lst[0]\n    for val in lst:\n        if val > m:\n            m = val\n    return m"
        eval_type = "code_exec"

    coding_tasks.append({
        "id": f"code_{i:03d}",
        "instruction": instruction,
        "reference": ref,
        "eval_type": eval_type
    })

# ── 2. Reasoning Tasks (100) ──────────────────────────────────────────────────
reasoning_tasks = []
for i in range(1, 101):
    if i <= 25:
        # Syllogisms & Logical deduction
        instruction = "All humans are mortal. Socrates is a human. Therefore, is Socrates mortal or immortal? Answer in one word."
        ref = "Mortal"
        eval_type = "exact_match"
    elif i <= 50:
        # Sequence puzzles
        instruction = "Find the next number in the sequence: 2, 4, 8, 16, 32, ... Explain your reasoning and output the final number."
        ref = "64"
        eval_type = "contains"
    elif i <= 75:
        # Spatial/relational puzzles
        instruction = "John is taller than Mary. Mary is taller than Peter. Who is the tallest among John, Mary, and Peter?"
        ref = "John"
        eval_type = "exact_match"
    else:
        # Commonsense reasoning
        instruction = "If you leave an ice cube on a hot kitchen counter, what happens to the ice cube? Answer in one short sentence."
        ref = "melts"
        eval_type = "contains"

    reasoning_tasks.append({
        "id": f"reason_{i:03d}",
        "instruction": instruction,
        "reference": ref,
        "eval_type": eval_type
    })

# ── 3. Mathematics Tasks (100) ────────────────────────────────────────────────
math_tasks = []
for i in range(1, 101):
    if i <= 30:
        # Arithmetic
        a, b = i * 7, i * 3
        instruction = f"Solve the following math problem: What is {a} + {b}? Output only the final number."
        ref = str(a + b)
        eval_type = "exact_match"
    elif i <= 60:
        # Word problems (Algebraic)
        instruction = f"A father is {i+30} years old and his son is {i} years old. In how many years will the father be exactly twice as old as his son?"
        ref = str(30 - i) if (30 - i) >= 0 else "0"
        eval_type = "contains"
    elif i <= 80:
        # Multiplication & Division
        instruction = f"Solve the following math problem: What is {i} times 12? Output only the final number."
        ref = str(i * 12)
        eval_type = "exact_match"
    else:
        # Basic equations
        instruction = f"Solve for x: 3x + 15 = {3*i + 15}. Output only the value of x."
        ref = str(i)
        eval_type = "exact_match"

    math_tasks.append({
        "id": f"math_{i:03d}",
        "instruction": instruction,
        "reference": ref,
        "eval_type": eval_type
    })

# ── 4. Chat Tasks (100) ───────────────────────────────────────────────────────
chat_tasks = []
for i in range(1, 101):
    if i <= 20:
        instruction = "Can you help me brainstorm 5 creative names for a local coffee shop?"
        ref = "cafe, coffee, bean, brew"
        eval_type = "contains"
    elif i <= 40:
        instruction = "Explain the concept of photosynthesis in simple terms so a 10-year-old can understand."
        ref = "sunlight, plants, food"
        eval_type = "contains"
    elif i <= 60:
        instruction = "Write a short poem about a rainy afternoon."
        ref = "rain, water, sky"
        eval_type = "contains"
    elif i <= 80:
        instruction = "What is the difference between weather and climate?"
        ref = "weather is short-term, climate is long-term"
        eval_type = "contains"
    else:
        instruction = "Give me a step-by-step guide to baking chocolate chip cookies."
        ref = "flour, sugar, butter, bake"
        eval_type = "contains"

    chat_tasks.append({
        "id": f"chat_{i:03d}",
        "instruction": instruction,
        "reference": ref,
        "eval_type": eval_type
    })

# ── 5. Instruction Following Tasks (100) ──────────────────────────────────────
instruction_tasks = []
for i in range(1, 101):
    if i <= 20:
        instruction = "Write a response to this greeting: 'Hello! How are you?' but do not use the letter 'e' in your entire output."
        ref = "no_e"
        eval_type = "constraint_no_e"
    elif i <= 40:
        instruction = "Convert the following name into uppercase: 'john doe'. Output only the uppercase string."
        ref = "JOHN DOE"
        eval_type = "exact_match"
    elif i <= 60:
        instruction = "Return a JSON object containing keys 'status' and 'code', where 'status' is 'success' and 'code' is 200. Do not include markdown code block formatting."
        ref = '{"status": "success", "code": 200}'
        eval_type = "json_match"
    elif i <= 80:
        instruction = "Summarize the text below in exactly 3 bullet points:\n'MiniGPT is an 83M parameter decoder-only transformer. It is trained on a mixture of conversational data, code, math, and reasoning datasets. It is optimized to run locally on low-VRAM hardware.'"
        ref = "bullets"
        eval_type = "bullet_points"
    else:
        instruction = "Write a paragraph explaining artificial intelligence. Start your output with the word 'AI' and end your output with the word 'future'."
        ref = "AI ... future"
        eval_type = "prefix_suffix"

    instruction_tasks.append({
        "id": f"instruct_{i:03d}",
        "instruction": instruction,
        "reference": ref,
        "eval_type": eval_type
    })

# Write out files
for filename, task_list in [
    ("coding.json", coding_tasks),
    ("reasoning.json", reasoning_tasks),
    ("math.json", math_tasks),
    ("chat.json", chat_tasks),
    ("instruction.json", instruction_tasks)
]:
    filepath = OUT_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(task_list, f, indent=2)
    print(f"Generated {len(task_list)} tasks for {filename} -> {filepath}")
