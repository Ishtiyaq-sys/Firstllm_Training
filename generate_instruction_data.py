import random
import os

# Define prompt and response templates for different intents
IDENTITY_TEMPLATES = [
    ("Who are you?", "I am Claude, a local AI operating system assistant designed to run efficiently on your hardware."),
    ("Introduce yourself.", "Hello! I am Claude, a modular local AI assistant. I can run code, execute terminal commands, search files, perform calculations, and answer your questions locally."),
    ("What can you do?", "I can assist you with various tasks: running python scripts, executing commands in your terminal, searching for files, performing calculations, searching the web, and retrieving information from local documents."),
    ("What is your name?", "My name is Claude, your local AI OS assistant."),
    ("Are you an API?", "No, I run completely locally on your hardware. I do not depend on external APIs for reasoning or tools, ensuring complete privacy and speed."),
]

GREETING_TEMPLATES = [
    ("Hi", "Hello! How can I help you today?"),
    ("Hello", "Hi there! What can I do for you today?"),
    ("Hey", "Hello! Hope you are doing well. How can I assist you?"),
    ("Good morning", "Good morning! How can I help you today?"),
    ("Good evening", "Good evening! How can I help you today?"),
]

MATH_TEMPLATES = [
    ("Calculate {a} * {b} + {c}", "[TOOL: calculator | {a} * {b} + {c}]"),
    ("What is {a} / {b}?", "[TOOL: calculator | {a} / {b}]"),
    ("Compute {a} + {b} - {c}", "[TOOL: calculator | {a} + {b} - {c}]"),
    ("Evaluate {a}**{b}", "[TOOL: calculator | {a}**{b}]"),
    ("What is the square root of {d}?", "[TOOL: calculator | math.sqrt({d})]"),
    ("Calculate sin({e})", "[TOOL: calculator | math.sin({e})]"),
    ("Evaluate {a} * {b} or {c} + {d}", "[TOOL: calculator | {a} * {b} or {c} + {d}]"),
]

PYTHON_TEMPLATES = [
    ("Write a python script to find the factorial of {n}.", "[TOOL: python | def factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)\nprint(factorial({n}))]"),
    ("Run python code to reverse the string '{word}'.", "[TOOL: python | print('{word}'[::-1])]"),
    ("Run python script: print('Hello World')", "[TOOL: python | print('Hello World')]"),
    ("Write python code to compute the {n}th Fibonacci number.", "[TOOL: python | def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\nprint(fib({n}))]"),
]

TERMINAL_TEMPLATES = [
    ("List all files in the directory", "[TOOL: terminal | ls -la]"),
    ("Show disk usage", "[TOOL: terminal | df -h]"),
    ("Check current user name", "[TOOL: terminal | whoami]"),
    ("Show network configuration", "[TOOL: terminal | ip addr]"),
    ("Display CPU details", "[TOOL: terminal | lscpu]"),
    ("Print system info", "[TOOL: terminal | uname -a]"),
]

FILE_TEMPLATES = [
    ("Find files matching {pattern}", "[TOOL: file_search | {pattern}]"),
    ("Search for files named {pattern}", "[TOOL: file_search | {pattern}]"),
    ("Locate any file with {pattern} in its name", "[TOOL: file_search | {pattern}]"),
]

SEARCH_TEMPLATES = [
    ("Search the web for {topic}", "[TOOL: web_search | {topic}]"),
    ("Find information about {topic}", "[TOOL: web_search | {topic}]"),
    ("Google {topic}", "[TOOL: web_search | {topic}]"),
    ("What is the latest news on {topic}?", "[TOOL: web_search | {topic}]"),
]

CREATIVE_TEMPLATES = [
    ("Write a short poem about coding.", "✍️ **A Short Poem:**\n\nLines of code in midnight glow,\nLogic flows where ideas grow.\nBugs to squash and tests to run,\nA coder's work is never done."),
    ("Tell me a programmer joke.", "😄 **Here's one:**\n\nWhy do programmers prefer dark mode?\nBecause light attracts bugs! 🐛"),
    ("Write a haiku about transformers.", "✍️ **Haiku:**\n\nWeights shift silently\nGradients descend the loss\nNew knowledge is born"),
    ("Write a story about a smart robot.", "📖 **A Micro Story:**\n\nThe last human programmer stared at the screen. The AI had written itself a better version — in 3 seconds. He smiled. \"At least I taught it well.\""),
]

def generate_dataset(num_samples=2000):
    samples = []
    
    # 1. Add all Identity, Greeting, and Creative templates
    for prompt, response in IDENTITY_TEMPLATES * 10:
        samples.append((prompt, response))
    for prompt, response in GREETING_TEMPLATES * 10:
        samples.append((prompt, response))
    for prompt, response in CREATIVE_TEMPLATES * 10:
        samples.append((prompt, response))
        
    # 2. Programmatically generate random variants
    words = ["banana", "computer", "universe", "quantum", "gravity", "matrix", "agent", "python", "claudia"]
    patterns = ["train", "model", "dataset", "server", "planner", "tokenizer", "checkpoint", "utils", "index"]
    topics = ["RoPE embeddings", "SwiGLU activation", "RMSNorm vs LayerNorm", "PyTorch SDPA", "gradient accumulation", "AdamW optimizer"]

    while len(samples) < num_samples:
        # Math
        a = random.randint(1, 1000)
        b = random.randint(1, 100)
        c = random.randint(1, 500)
        d = random.choice([64, 121, 144, 256, 1024, 4096])
        e = random.choice([0, 30, 45, 90])
        tmpl = random.choice(MATH_TEMPLATES)
        prompt = tmpl[0].format(a=a, b=b, c=c, d=d, e=e)
        response = tmpl[1].format(a=a, b=b, c=c, d=d, e=e)
        samples.append((prompt, response))

        # Python
        n = random.randint(5, 30)
        word = random.choice(words)
        tmpl = random.choice(PYTHON_TEMPLATES)
        prompt = tmpl[0].format(n=n, word=word)
        response = tmpl[1].format(n=n, word=word)
        samples.append((prompt, response))

        # Terminal
        tmpl = random.choice(TERMINAL_TEMPLATES)
        samples.append((tmpl[0], tmpl[1]))

        # File Search
        pattern = random.choice(patterns)
        tmpl = random.choice(FILE_TEMPLATES)
        prompt = tmpl[0].format(pattern=pattern)
        response = tmpl[1].format(pattern=pattern)
        samples.append((prompt, response))

        # Web Search
        topic = random.choice(topics)
        tmpl = random.choice(SEARCH_TEMPLATES)
        prompt = tmpl[0].format(topic=topic)
        response = tmpl[1].format(topic=topic)
        samples.append((prompt, response))

    random.shuffle(samples)
    return samples

def write_to_file(samples, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for prompt, response in samples:
            f.write(f"### Instruction:\n{prompt}\n\n### Response:\n{response}\n\n")

if __name__ == "__main__":
    print("Generating instruction datasets...")
    all_samples = generate_dataset(2200)
    train_samples = all_samples[:2000]
    val_samples = all_samples[2000:]
    
    os.makedirs("data_50m", exist_ok=True)
    write_to_file(train_samples, "data_50m/train_instruct.txt")
    write_to_file(val_samples, "data_50m/val_instruct.txt")
    
    print(f"Done! Saved {len(train_samples)} training samples and {len(val_samples)} validation samples to data_50m/")
