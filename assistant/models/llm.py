import sys
from pathlib import Path
from typing import Iterator, Optional, Dict, Any
import torch

from inference import InferenceEngine
from tokenizer import BaseTokenizer

class AssistantLLM:
    """
    Unified LLM Interface for the Assistant.
    Supports:
      - MiniGPT PyTorch models (v2)
      - GGUF models via llama-cpp-python (optional)
      - Dynamic mock model fallback if no weights are found
    """
    def __init__(self, model_type: str = "minigpt", checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        self.model_type = model_type.lower()
        self.checkpoint_path = checkpoint_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.engine = None
        self.mock_mode = False
        
        self._initialize_model()

    def _initialize_model(self):
        if self.model_type == "minigpt":
            if not self.checkpoint_path or not Path(self.checkpoint_path).exists():
                print(f"[warn] Checkpoint not found at {self.checkpoint_path}. Running in MOCK mode.")
                self.mock_mode = True
                return
            
            try:
                self.engine = InferenceEngine.from_checkpoint(self.checkpoint_path, device=self.device)
            except Exception as e:
                print(f"[error] Failed to load MiniGPT checkpoint: {e}. Falling back to MOCK mode.")
                self.mock_mode = True
        elif self.model_type == "gguf":
            # Check if llama-cpp-python is available
            try:
                from llama_cpp import Llama
                # We expect the model GGUF file to be present
                if self.checkpoint_path and Path(self.checkpoint_path).exists():
                    self.gguf_model = Llama(
                        model_path=self.checkpoint_path,
                        n_ctx=2048,
                        n_threads=4,
                        n_gpu_layers=10 if self.device == "cuda" else 0
                    )
                else:
                    print(f"[warn] GGUF model file not found at {self.checkpoint_path}. Running in MOCK mode.")
                    self.mock_mode = True
            except ImportError:
                print("[warn] 'llama-cpp-python' not installed. GGUF mode not supported. Running in MOCK mode.")
                self.mock_mode = True
        else:
            self.mock_mode = True

    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7, **kwargs) -> str:
        if self.mock_mode:
            return f"\n[Mock Model Response to: '{prompt}']\nThis is a mock response because the requested weights or libraries were not found. Please complete model training first!"
        
        if self.model_type == "minigpt":
            return self.engine.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                use_memory=False,  # Managed by assistant's outer loop
                use_tools=False,   # Managed by assistant's outer loop
                **kwargs
            )
        elif self.model_type == "gguf":
            res = self.gguf_model(prompt, max_tokens=max_new_tokens, temperature=temperature, **kwargs)
            return res["choices"][0]["text"]
        return ""

    def stream(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7, **kwargs) -> Iterator[str]:
        if self.mock_mode:
            mock_text = f"\n[Mock Response] Received prompt: '{prompt}'.\nPlease load a valid model checkpoint to get real outputs."
            for word in mock_text.split(" "):
                yield word + " "
            return

        if self.model_type == "minigpt":
            yield from self.engine.stream(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                use_memory=False,
                use_tools=False,
                **kwargs
            )
        elif self.model_type == "gguf":
            res_stream = self.gguf_model(prompt, max_tokens=max_new_tokens, temperature=temperature, stream=True, **kwargs)
            for chunk in res_stream:
                yield chunk["choices"][0]["text"]

    def get_embedding(self, text: str) -> list:
        """
        Generate embedding vector for text using the loaded model's representation.
        If in Mock mode, return a deterministic pseudo-random embedding vector.
        """
        if self.mock_mode or not self.engine:
            # Generate a deterministic vector based on hashing characters in text
            import hashlib
            h = hashlib.sha256(text.encode("utf-8")).digest()
            # Map SHA256 bytes to float32 values between -1 and 1
            vector = []
            for i in range(128):
                byte_idx = (i * 2) % len(h)
                val = (h[byte_idx] / 127.5) - 1.0
                vector.append(val)
            # Normalize vector
            norm = sum(x**2 for x in vector)**0.5
            return [x / (norm + 1e-8) for x in vector]

        # Use MiniGPT's internal embedding weights or hidden states
        # Encode characters/tokens
        ids = self.engine.tokenizer.encode(text)
        if not ids:
            return [0.0] * 128
        
        with torch.no_grad():
            # Get token embeddings from token_embedding
            idx_tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
            # Fetch embeddings
            embeddings = self.engine.model.token_embedding(idx_tensor)  # (1, seq_len, n_embd)
            # Mean pooling across token dimensions
            mean_embedding = embeddings.mean(dim=1).squeeze(0)  # (n_embd)
            # Normalize
            mean_embedding = mean_embedding / (mean_embedding.norm() + 1e-8)
            return mean_embedding.cpu().numpy().tolist()
