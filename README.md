# Firstllm_Training — SOTA MiniGPT v2 & Autonomous Local AI Agent Operating System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Firstllm_Training** is a high-performance, modular custom Large Language Model (LLM) & Agentic AI stack written from scratch in PyTorch. It bridges low-level transformer neural network architectures (2024–2026 SOTA innovations) with higher-level autonomous agent tooling, memory graphs, and reinforcement learning alignment.

---

## 🌟 Key Features

### 1. Modern Neural Transformer Architecture (`model.py` & `model_configs.py`)
- **Rotary Position Embeddings (RoPE)**: Dynamic NTK-aware context length extension.
- **DeltaNet Linear Attention**: Delta-Rule associative linear fast-weight recurrence ($O(1)$ memory updates).
- **Grouped-Query Attention (GQA / MQA)**: Multi-query and grouped-query key-value compression.
- **PyTorch SDPA / FlashAttention-2**: Scaled Dot-Product Attention hardware kernels.
- **SwiGLU & RMSNorm**: Swish-gated linear units and root-mean-square normalization with QK-Norm support.
- **KV Cache**: $O(1)$ latency per-step token decoding.

### 2. Reinforcement Learning Alignment (`train_rl.py` & `build_rl_dataset.py`)
- **GRPO (Group Relative Policy Optimization)**: DeepSeek-R1 style group advantage normalization.
- **DPO (Direct Preference Optimization)**: Pairwise preference fine-tuning.
- **Verifiable Reward Engine**: Automated format, code execution, and test correctness evaluation.

### 3. Autonomous ReAct Agent & Tooling (`agentic_loop.py` & `assistant/tools/registry.py`)
- **ReAct Execution Engine**: Multi-turn reasoning `<thought>`, tool action `[TOOL: ...]`, observation loop, and automated traceback self-healing.
- **Extensive Tool Suite**:
  - `replace_file_content`: Precision search-and-replace line-range file editor.
  - `ast_symbol_search`: AST-based Python class and function search across workspace files.
  - `test_runner`: Automated PyTest / Unittest execution and error parsing.
  - `linter`: Static compilation syntax check (`py_compile`).
  - `python`: Sandboxed Python REPL execution.
  - `terminal`: Terminal command runner with security checks.
  - `web_search`: Search engine scraping with SQLite caching.

---

## ⚡ Scalable Model Presets (`model_configs.py`)

| Preset | Parameters | Hidden Dim (`n_embd`) | Heads (`n_head`) | Layers (`n_layer`) | Context Length | Target Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1M** | ~1.3M | 128 | 4 | 5 | 256 | CPU / Instant Testing |
| **5M** | ~6.4M | 256 | 4 | 6 | 512 | Low-VRAM GPUs |
| **10M** | ~14.3M | 384 | 6 | 6 | 512 | ~1 GB VRAM |
| **25M** | ~33.7M | 512 | 8 | 8 | 1024 | ~2 GB VRAM |
| **50M** | ~71.0M | 768 | 12 | 9 | 1024 | ~3.5 GB VRAM (RTX 3050) |
| **100M**| ~168.0M | 1024 | 16 | 10 | 1024 | ~4.0 GB VRAM (BF16 + Accum) |

---

## 🚀 Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first.

### 2. Dataset Construction & Pre-Tokenization
```bash
# Download, clean and tokenize TinyStories + WikiText-2 into ./data/train.txt and ./data/val.txt
python dataset_builder.py build --sources tinystories wikitext2 --tokenizer char --output-dir ./data
```

### 3. Model Training
```bash
# Pre-train the 1M preset on the dataset built above (CPU friendly, good for a first run)
python train.py train --scale 1m --mode pretrain --train_file data/train.txt --val_file data/val.txt

# Optional: build the instruction / agent-code mix, then fine-tune with DeltaNet attention
python build_agent_code_dataset.py
python train.py train --scale 1m --mode instruct \
    --train_file data_combined/train_instruct.txt --val_file data_combined/val_instruct.txt --use_deltanet
```

`run_train.sh` wraps longer runs with disk and VRAM checks and auto-restart; set `CONDA_ENV` if your environment is not called `ai-ml`.

### 4. Reinforcement Learning Alignment (GRPO / DPO)
```bash
# Execute GRPO RL alignment step with verifiable rewards
python train_rl.py
```

### 5. Autonomous Agent Loop Execution
```bash
# Run multi-turn self-correction ReAct agent loop
python agentic_loop.py
```

### 6. Launch Reinforcement Learning Web Studio
```bash
# Start the web assistant server (run from the repository root)
python -m assistant.server --port 8081
```
Open your browser to `http://localhost:8081/rl` to access the interactive RL alignment and agent studio.

---

## 📁 Repository Structure

```text
Firstllm_Training/
├── model.py                      # MiniGPT v2, RoPE, RMSNorm, SwiGLU, SDPA & DeltaNet Attention
├── model_configs.py              # Scalable model configuration presets (1M to 100M)
├── train.py                      # Production trainer (AMP bfloat16, Fused AdamW, SSD memmap streaming)
├── train_rl.py                   # Reinforcement Learning alignment engine (GRPO & DPO)
├── build_rl_dataset.py           # Custom RL preference dataset builder & loader
├── agentic_loop.py               # Autonomous ReAct multi-turn self-correction agent loop
├── tokenizer.py                  # Standardized Char, BPE, and Tiktoken tokenizers
├── inference.py                  # High-performance KV-cached autoregressive generator
├── dataset_builder.py            # Modular dataset ingestion & cleaning pipeline
└── assistant/
    ├── server.py                 # REST API server & web UI handler
    ├── memory/                   # SQLite graph-based episodic memory
    └── tools/
        └── registry.py           # ToolRegistry (replace_file_content, ast_symbol_search, linter, etc.)
```

---

## 📺 RL Web Studio & Playground Demo

The repository features an interactive web interface (served via `assistant/server.py`) where you can:
- **Configure Training Parameters**: Customize the number of dynamic optimization steps, GRPO group size, and reference model margins.
- **Interactive Dataset Ingestion**: Drag & Drop large-scale JSON/JSONL datasets (including 100MB+ files) with live progress tracking and format verification.
- **Online Optimization Loops**: Trigger online policy steps and monitor real-time loss reduction and reward improvement graphs.
- **ReAct Agent Playground**: Run instruction-following prompts inside the web playground, observing multi-turn tool calling, AST workspace searching, and automated sandboxed code execution/traceback repair.

![FirstLLM RL Studio Demo](rl_studio_demo.webp)

---

## 📜 License
This project is licensed under the [MIT License](./LICENSE).
