import sqlite3
import json
import numpy as np
from datetime import datetime
from assistant.config import DB_PATH

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Conversations
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        timestamp TEXT NOT NULL
    )
    """)
    
    # 2. Memories (Episodic/Semantic)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT NOT NULL,
        memory_type TEXT NOT NULL, -- 'semantic', 'episodic'
        importance REAL NOT NULL, -- 0.0 to 1.0
        embedding BLOB NOT NULL, -- Numpy array float32 serialized
        creation_time TEXT NOT NULL,
        last_accessed TEXT NOT NULL,
        access_count INTEGER DEFAULT 1
    )
    """)
    
    # 3. Document Library (Metadata)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        filepath TEXT UNIQUE NOT NULL,
        file_hash TEXT NOT NULL,
        added_time TEXT NOT NULL
    )
    """)
    
    # 4. Document Chunks (for RAG queries)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS document_chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        page_num INTEGER DEFAULT 0,
        embedding BLOB NOT NULL, -- Numpy array float32 serialized
        FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
    )
    """)
    
    # 5. Search Cache
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS search_cache (
        query TEXT PRIMARY KEY,
        results_summary TEXT NOT NULL,
        timestamp TEXT NOT NULL
    )
    """)
    
    conn.commit()
    conn.close()

# Serialization helpers
def serialize_embedding(embedding_arr):
    # Convert numpy array or list to bytes
    arr = np.array(embedding_arr, dtype=np.float32)
    return arr.tobytes()

def deserialize_embedding(blob):
    return np.frombuffer(blob, dtype=np.float32)

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully.")
