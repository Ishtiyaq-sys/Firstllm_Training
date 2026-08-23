import json
import sqlite3
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Any

from assistant.config import (
    SHORT_TERM_LIMIT, EPISODIC_DECAY_RATE, 
    MEMORY_SUMMARY_THRESHOLD, MEMORY_FORGETTING_THRESHOLD
)
from assistant.database import (
    get_db_connection, serialize_embedding, deserialize_embedding
)
from assistant.models.llm import AssistantLLM

class MemoryManager:
    """
    Advanced Modular Memory System.
    Manages:
      - Short-term conversation history (sliding window)
      - Long-term episodic/semantic database
      - Importance scoring & Automatic forgetting (exponential decay)
      - Semantic retrieval via cosine similarity matching on model embeddings
      - summarization & compression triggers
    """
    def __init__(self, llm: AssistantLLM):
        self.llm = llm
        self.short_term_buffer: List[Dict[str, Any]] = []

    def load_short_term(self, session_id: str) -> List[Dict[str, Any]]:
        """Load recent conversation history for this session."""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT role, content, timestamp FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, SHORT_TERM_LIMIT)
        )
        rows = cursor.fetchall()
        conn.close()
        
        # Sort chronologically
        history = [{"role": r["role"], "content": r["content"], "timestamp": r["timestamp"]} for r in reversed(rows)]
        self.short_term_buffer = history
        return history

    def add_message(self, session_id: str, role: str, content: str):
        """Append message to short-term buffer and commit to SQL database."""
        timestamp = datetime.now().isoformat()
        
        # 1. Save to short-term list
        self.short_term_buffer.append({"role": role, "content": content, "timestamp": timestamp})
        if len(self.short_term_buffer) > SHORT_TERM_LIMIT:
            self.short_term_buffer.pop(0)

        # 2. Persist to SQL
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, timestamp)
        )
        conn.commit()
        
        # 3. Check for summarization trigger
        cursor.execute("SELECT COUNT(*) FROM conversations WHERE session_id = ?", (session_id,))
        count = cursor.fetchone()[0]
        conn.close()

        if count > 0 and count % MEMORY_SUMMARY_THRESHOLD == 0 and role == "assistant":
            self.trigger_summarization(session_id)

    def trigger_summarization(self, session_id: str):
        """Compress old context blocks into consolidated semantic memories."""
        print(f"[memory] Consolidating old messages in session {session_id}...")
        # Get the oldest messages that aren't already summarized
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, role, content FROM conversations WHERE session_id = ? ORDER BY id ASC LIMIT 6",
            (session_id,)
        )
        rows = cursor.fetchall()
        if len(rows) < 4:
            conn.close()
            return
            
        # Formulate summary input
        text_block = "\n".join(f"{r['role']}: {r['content']}" for r in rows)
        summary_prompt = f"### Instruction:\nSummarize the key facts and decisions from this exchange concisely in 1-2 sentences.\n\n### Exchange:\n{text_block}\n\n### Response:\n"
        
        summary = self.llm.generate(summary_prompt, max_new_tokens=100)
        summary_cleaned = summary.replace("[Mock Model Response to:", "").strip()
        
        # Store as long-term semantic memory
        self.add_long_term_memory(summary_cleaned, memory_type="semantic", importance=0.8)
        
        # Clean up old records to prevent context bloating
        ids_to_delete = [r['id'] for r in rows[:-2]]  # Leave the last 2 for flow
        cursor.execute(f"DELETE FROM conversations WHERE id IN ({','.join(map(str, ids_to_delete))})")
        conn.commit()
        conn.close()
        print(f"[memory] Saved consolidation memory: '{summary_cleaned}'")

    def calculate_importance(self, content: str) -> float:
        """Heuristics to score memory importance (0.0 - 1.0)."""
        score = 0.3  # Base value
        words = content.lower().split()
        
        # Keywords boosting importance
        boost_words = ["remember", "favorite", "love", "hate", "important", "must", "always", "never", "key", "password", "file"]
        for word in boost_words:
            if word in words:
                score += 0.15
        
        # Number of unique words (length boost)
        score += min(0.3, len(set(words)) / 100.0)
        return min(1.0, score)

    def add_long_term_memory(self, content: str, memory_type: str = "semantic", importance: float = None):
        """Save a new memory inside the semantic network with embedding vector."""
        if importance is None:
            importance = self.calculate_importance(content)
            
        embedding = self.llm.get_embedding(content)
        serialized_emb = serialize_embedding(embedding)
        
        now = datetime.now().isoformat()
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO memories (content, memory_type, importance, embedding, creation_time, last_accessed)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (content, memory_type, importance, serialized_emb, now, now)
        )
        conn.commit()
        conn.close()

    def retrieve_relevant(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve most semantically relevant memories using cosine similarity."""
        query_emb = np.array(self.llm.get_embedding(query), dtype=np.float32)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Decay older memories and fetch candidates
        # Forgetting math: score = importance * (EPISODIC_DECAY_RATE ^ age_in_days)
        cursor.execute("SELECT id, content, memory_type, importance, embedding, creation_time, last_accessed FROM memories")
        rows = cursor.fetchall()
        
        scored_memories = []
        now = datetime.now()
        
        updates = []
        
        for r in rows:
            created_dt = datetime.fromisoformat(r["creation_time"])
            days_old = max(0, (now - created_dt).days)
            
            # Apply time decay
            decayed_importance = r["importance"] * (EPISODIC_DECAY_RATE ** days_old)
            
            # Auto-forget filter
            if decayed_importance < MEMORY_FORGETTING_THRESHOLD:
                # Flag for deletion (forgetting)
                cursor.execute("DELETE FROM memories WHERE id = ?", (r["id"],))
                continue
                
            db_emb = deserialize_embedding(r["embedding"])
            
            # Cosine similarity
            dot_product = np.dot(query_emb, db_emb)
            norm_q = np.linalg.norm(query_emb)
            norm_db = np.linalg.norm(db_emb)
            similarity = dot_product / (norm_q * norm_db + 1e-8)
            
            # Hybrid score (combines semantic similarity + decayed importance)
            hybrid_score = (similarity * 0.7) + (decayed_importance * 0.3)
            
            scored_memories.append((r["id"], r["content"], hybrid_score))
            
        # Sort by score descending
        scored_memories.sort(key=lambda x: x[2], reverse=True)
        top_results = scored_memories[:top_k]
        
        # Update last accessed and increase access count for retrieved items
        for mem_id, content, score in top_results:
            cursor.execute(
                "UPDATE memories SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                (now.isoformat(), mem_id)
            )
            
        conn.commit()
        conn.close()
        
        return [(text, score) for _, text, score in top_results]

    def export_memory_graph(self) -> Dict[str, Any]:
        """Export nodes and links representing semantic relations for rendering in UI."""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, content, memory_type, importance, access_count FROM memories")
        rows = cursor.fetchall()
        conn.close()
        
        nodes = []
        links = []
        
        for r in rows:
            # Nodes
            label = r["content"][:30] + "..." if len(r["content"]) > 30 else r["content"]
            nodes.append({
                "id": str(r["id"]),
                "label": label,
                "full_text": r["content"],
                "type": r["memory_type"],
                "size": int(10 + r["importance"] * 20 + r["access_count"])
            })
            
        # Create semantic connections if their content shares words (simple semantic link builder)
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                words_i = set(nodes[i]["full_text"].lower().split())
                words_j = set(nodes[j]["full_text"].lower().split())
                overlap = words_i.intersection(words_j)
                # Ignore small structural words
                overlap = {w for w in overlap if len(w) > 4}
                if overlap:
                    links.append({
                        "source": nodes[i]["id"],
                        "target": nodes[j]["id"],
                        "value": len(overlap)
                    })
                    
        return {"nodes": nodes, "links": links}
