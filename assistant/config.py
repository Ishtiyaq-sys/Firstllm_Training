import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "assistant_data"
DATA_DIR.mkdir(exist_ok=True)

# Database paths
DB_PATH = DATA_DIR / "assistant.db"

# Model configuration
DEFAULT_MODEL_TYPE = "minigpt"  # "minigpt" or "gguf"
MINIGPT_CHECKPOINT = BASE_DIR / "checkpoints_ultimate" / "ckpt.pt"
GGUF_MODEL_PATH = DATA_DIR / "model.gguf"

# ── Inference defaults (agent-grade) ──────────────────────────────────────────
DEFAULT_TEMPERATURE = 0.3          # Low temp for precise code generation
DEFAULT_TOP_P = 0.9                # Nucleus sampling
DEFAULT_REPETITION_PENALTY = 1.15  # Prevents code loops and repetition
DEFAULT_MAX_NEW_TOKENS = 1024      # Standard chat output length
DEFAULT_MAX_NEW_TOKENS_CODE = 2048 # Extended for website/code generation

# Memory settings
SHORT_TERM_LIMIT = 20  # Max messages kept in active context window
EPISODIC_DECAY_RATE = 0.95  # Decay factor for memory relevance over time
MEMORY_SUMMARY_THRESHOLD = 8  # Number of new messages before summarization triggers
MEMORY_FORGETTING_THRESHOLD = 0.15  # Forgetting score cutoff

# RAG settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_DIM = 768  # Matches MiniGPT n_embd dimension
