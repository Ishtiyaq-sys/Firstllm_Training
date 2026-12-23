import argparse
import http.server
import socketserver
import json
import urllib.parse
import sys
import psutil
import torch
from pathlib import Path
from typing import Dict, Any

from assistant.config import MINIGPT_CHECKPOINT, DB_PATH
from assistant.database import init_db, get_db_connection
from assistant.models.llm import AssistantLLM
from assistant.memory.memory_manager import MemoryManager
from assistant.rag.document_processor import DocumentProcessor
from assistant.tools.registry import ToolRegistry
from assistant.reasoning.planner import AssistantPlanner

# Initialize database
init_db()

# Core Instances
print("[server] Initializing LLM, Memory, RAG, and Tools...")
llm = AssistantLLM(model_type="minigpt", checkpoint_path=str(MINIGPT_CHECKPOINT))
memory = MemoryManager(llm)
rag = DocumentProcessor(llm)
tools = ToolRegistry()
planner = AssistantPlanner(llm, memory, rag, tools)

PORT = 8080
HOST = "127.0.0.1"  # the agent can run tools and shell commands, so stay on localhost by default
UI_DIR = Path(__file__).resolve().parent / "ui"
UI_DIR.mkdir(exist_ok=True)

class AssistantHTTPHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence default request logging for cleaner console output
        pass

    def send_json(self, data: Any, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def send_file(self, filepath: Path, content_type: str):
        if not filepath.exists():
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        with open(filepath, "rb") as f:
            self.wfile.write(f.read())

    def do_OPTIONS(self):
        # Enable CORS preflight requests
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path

        # Static assets
        if path == "/" or path == "/index.html":
            self.send_file(UI_DIR / "index.html", "text/html")
            return
        if path == "/rl" or path == "/rl_studio.html":
            self.send_file(UI_DIR / "rl_studio.html", "text/html")
            return
        
        # API: System status
        if path == "/api/system":
            cpu = psutil.cpu_percent()
            ram = psutil.virtual_memory().percent
            gpu_name = "N/A"
            gpu_mem_used = 0
            gpu_mem_total = 0
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_mem_used = round(torch.cuda.memory_allocated(0) / 1024**3, 2)
                gpu_mem_total = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
            
            self.send_json({
                "cpu": cpu,
                "ram": ram,
                "gpu": {
                    "name": gpu_name,
                    "used_gb": gpu_mem_used,
                    "total_gb": gpu_mem_total
                }
            })
            return

        # API: Memory graph
        if path == "/api/memory":
            graph_data = memory.export_memory_graph()
            self.send_json(graph_data)
            return

        # API: Documents catalog
        if path == "/api/documents":
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT filename, filepath, added_time FROM documents ORDER BY id DESC")
            docs = [{"filename": r["filename"], "filepath": r["filepath"], "added_time": r["added_time"]} for r in cursor.fetchall()]
            conn.close()
            self.send_json(docs)
            return

        # Default fallback
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path

        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)

        # API: Chat execution
        if path == "/api/chat":
            try:
                body = json.loads(post_data.decode("utf-8"))
                query = body.get("query", "")
                session_id = body.get("session_id", "default_session")
                
                temperature = body.get("temperature", 0.7)
                top_p = body.get("top_p", 0.9)
                top_k = body.get("top_k", 40)
                min_p = body.get("min_p", None)
                frequency_penalty = body.get("frequency_penalty", 0.0)
                presence_penalty = body.get("presence_penalty", 0.0)

                # Run the multi-step loop
                planner.clear_timeline()
                response_generator = planner.execute_loop(
                    session_id, query,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty
                )
                
                # Consume generator to collect the response
                final_text = "".join(list(response_generator))
                
                self.send_json({
                    "response": final_text,
                    "timeline": planner.timeline,
                    "memory_graph": memory.export_memory_graph()
                })
            except Exception as e:
                self.send_json({"error": str(e)}, status=500)
            return

        # API: Index Document
        if path == "/api/upload":
            try:
                body = json.loads(post_data.decode("utf-8"))
                filepath = body.get("filepath", "")
                success = rag.index_file(filepath)
                self.send_json({"success": success, "message": f"Indexed {filepath}" if success else "Failed to index file."})
            except Exception as e:
                self.send_json({"error": str(e)}, status=500)
            return

        # API: Forget Memory node
        if path == "/api/memory/forget":
            try:
                body = json.loads(post_data.decode("utf-8"))
                mem_id = body.get("id", "")
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
                conn.commit()
                conn.close()
                self.send_json({"success": True})
            except Exception as e:
                self.send_json({"error": str(e)}, status=500)
            return

        # API: RL Step Execution
        if path == "/api/rl/train":
            try:
                body = json.loads(post_data.decode("utf-8"))
                algorithm = body.get("algorithm", "grpo")
                group_size = body.get("group_size", 4)
                prompt_str = body.get("prompt", "### Instruction:\nWrite a python function to add two numbers.\n\n### Response:\n")
                if "### Instruction:" not in prompt_str:
                    prompt_str = f"### Instruction:\n{prompt_str}\n\n### Response:\n"
                
                # Execute GRPO step
                from train_rl import train_grpo_step, VerifiableRewardEngine
                from tokenizer import CharacterTokenizer
                from model_configs import get_1m_config
                import copy

                if llm.engine and hasattr(llm.engine, "model"):
                    policy = llm.engine.model
                    tokenizer_obj = llm.engine.tokenizer
                else:
                    sample_corpus = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 #:_()-=\n+*<|>!/.'\"`[]{};,?"
                    tokenizer_obj = CharacterTokenizer(text=sample_corpus)
                    config = get_1m_config()
                    config.vocab_size = tokenizer_obj.vocab_size
                    from model import GPT
                    policy = GPT(config).to("cuda" if torch.cuda.is_available() else "cpu")

                ref = copy.deepcopy(policy)
                ref.eval()
                opt = torch.optim.AdamW(policy.parameters(), lr=1e-5)

                metrics = train_grpo_step(policy, ref, opt, tokenizer_obj, prompt_str, group_size=group_size, max_gen_tokens=32, device="cuda" if torch.cuda.is_available() else "cpu")
                
                self.send_json({
                    "status": "success",
                    "algorithm": algorithm,
                    "metrics": metrics
                })
            except Exception as e:
                self.send_json({"status": "error", "error": str(e)}, status=500)
            return

        # API: RL Dataset Upload
        if path == "/api/rl/upload":
            try:
                body = json.loads(post_data.decode("utf-8"))
                filename = body.get("filename", "custom_rl_data.json")
                content = body.get("content", "")
                
                target_path = Path(__file__).resolve().parent.parent / "data" / filename
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write(content)
                    
                self.send_json({"success": True, "items": len(content.splitlines())})
            except Exception as e:
                self.send_json({"success": False, "error": str(e)}, status=500)
            return

        self.send_response(404)
        self.end_headers()

def run_server():
    global PORT
    port = PORT
    host = HOST
    max_tries = 20
    httpd = None
    for attempt in range(max_tries):
        try:
            server_address = (host, port)
            socketserver.TCPServer.allow_reuse_address = True
            httpd = socketserver.TCPServer(server_address, AssistantHTTPHandler)
            PORT = port
            break
        except OSError as e:
            if e.errno == 98:  # Address already in use
                print(f"[server] Port {port} in use, trying {port + 1}...")
                port += 1
            else:
                raise e
                
    if httpd is None:
        print("[error] Could not find any free ports to bind.")
        sys.exit(1)

    print(f"\n========================================================")
    print(f"🚀 LOCAL AI OPERATING SYSTEM READY ON http://{host if host not in ('', '0.0.0.0') else 'localhost'}:{PORT}")
    print(f"========================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Firstllm assistant and RL Studio web server")
    parser.add_argument("--port", type=int, default=PORT, help="port to listen on (default: %(default)s)")
    parser.add_argument("--host", default=HOST,
                        help="interface to bind (default: %(default)s; use 0.0.0.0 only on a trusted network)")
    args = parser.parse_args()
    PORT, HOST = args.port, args.host
    run_server()
