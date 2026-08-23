import os
import zipfile
import xml.etree.ElementTree as ET
import csv
import json
import hashlib
from datetime import datetime
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

from assistant.config import CHUNK_SIZE, CHUNK_OVERLAP
from assistant.database import get_db_connection, serialize_embedding, deserialize_embedding
from assistant.models.llm import AssistantLLM

class DocumentProcessor:
    """
    RAG Document Processor.
    Handles parsing for plain text, Markdown, DOCX (natively via zip), CSV, and PDFs.
    Chunking, embedding, indexing, and SQLite vector retrieval.
    """
    def __init__(self, llm: AssistantLLM):
        self.llm = llm

    def compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA-256 hash of file content to detect modifications."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()

    def parse_txt(self, file_path: Path) -> str:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def parse_docx(self, file_path: Path) -> str:
        """Parse DOCX natively using standard library zip and XML extraction."""
        try:
            with zipfile.ZipFile(file_path) as docx:
                xml_content = docx.read('word/document.xml')
                root = ET.fromstring(xml_content)
                namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                text_elems = root.findall('.//w:t', namespaces)
                return " ".join(t.text for t in text_elems if t.text)
        except Exception as e:
            print(f"[rag] Failed to parse docx {file_path}: {e}")
            return ""

    def parse_pdf(self, file_path: Path) -> str:
        """Parse PDF using pypdf if available, otherwise fallback to basic string extraction."""
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            text = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text.append(t)
            return "\n".join(text)
        except ImportError:
            print(f"[warn] 'pypdf' package not installed. Cannot parse {file_path} correctly. Try 'pip install pypdf'.")
            # Fallback: Read file bytes and extract ascii printable sequences
            try:
                with open(file_path, "rb") as f:
                    content = f.read()
                import re
                ascii_texts = re.findall(b"[a-zA-Z0-9\s\.,;:!?\(\)\-\'\"]{8,}", content)
                return " ".join(b.decode('ascii', errors='ignore') for b in ascii_texts)
            except Exception:
                return ""

    def parse_csv_excel(self, file_path: Path) -> str:
        """Extract table rows into readable lines."""
        lines = []
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                for row in reader:
                    lines.append(" | ".join(row))
        except Exception as e:
            print(f"[rag] Excel/CSV read error {file_path}: {e}")
        return "\n".join(lines)

    def extract_text(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext in (".txt", ".md", ".py", ".js", ".html", ".css", ".json", ".go", ".rs", ".java", ".c", ".cpp", ".sh"):
            return self.parse_txt(file_path)
        elif ext == ".docx":
            return self.parse_docx(file_path)
        elif ext == ".pdf":
            return self.parse_pdf(file_path)
        elif ext in (".csv", ".tsv"):
            return self.parse_csv_excel(file_path)
        return ""

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks based on characters."""
        if not text:
            return []
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunks.append(text[start:end])
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return chunks

    def index_file(self, filepath_str: str) -> bool:
        """Parse, chunk, embed, and index a file into SQLite RAG store."""
        file_path = Path(filepath_str)
        if not file_path.exists():
            print(f"[rag] File not found: {filepath_str}")
            return False

        file_hash = self.compute_file_hash(file_path)
        filename = file_path.name
        added_time = datetime.now().isoformat()

        conn = get_db_connection()
        cursor = conn.cursor()

        # Check if already indexed and hash is same
        cursor.execute("SELECT id, file_hash FROM documents WHERE filepath = ?", (str(file_path),))
        existing = cursor.fetchone()
        
        if existing:
            if existing["file_hash"] == file_hash:
                conn.close()
                return True # No changes
            else:
                # File modified, delete old chunks
                cursor.execute("DELETE FROM document_chunks WHERE doc_id = ?", (existing["id"],))
                cursor.execute("DELETE FROM documents WHERE id = ?", (existing["id"],))
                conn.commit()

        # Extract & chunk
        text = self.extract_text(file_path)
        chunks = self.chunk_text(text)
        if not chunks:
            conn.close()
            return False

        # Add document metadata
        cursor.execute(
            "INSERT INTO documents (filename, filepath, file_hash, added_time) VALUES (?, ?, ?, ?)",
            (filename, str(file_path), file_hash, added_time)
        )
        doc_id = cursor.lastrowid

        # Embed and insert chunks
        for i, chunk in enumerate(chunks):
            embedding = self.llm.get_embedding(chunk)
            serialized_emb = serialize_embedding(embedding)
            cursor.execute(
                "INSERT INTO document_chunks (doc_id, content, page_num, embedding) VALUES (?, ?, ?, ?)",
                (doc_id, chunk, i + 1, serialized_emb)
            )
        
        conn.commit()
        conn.close()
        print(f"[rag] Successfully indexed {filename} ({len(chunks)} chunks)")
        return True

    def index_directory(self, dir_path: str):
        """Walk directory and index all text files."""
        p = Path(dir_path)
        if not p.exists():
            return
        
        for root, _, files in os.walk(p):
            for file in files:
                filepath = Path(root) / file
                self.index_file(str(filepath))

    def retrieve_context(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Query matching document chunks via cosine similarity."""
        query_emb = np.array(self.llm.get_embedding(query), dtype=np.float32)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT c.id, c.content, c.page_num, c.embedding, d.filename, d.filepath 
            FROM document_chunks c 
            JOIN documents d ON c.doc_id = d.id
        """)
        rows = cursor.fetchall()
        
        scored_chunks = []
        for r in rows:
            db_emb = deserialize_embedding(r["embedding"])
            
            # Cosine similarity
            dot_product = np.dot(query_emb, db_emb)
            norm_q = np.linalg.norm(query_emb)
            norm_db = np.linalg.norm(db_emb)
            similarity = dot_product / (norm_q * norm_db + 1e-8)
            
            scored_chunks.append({
                "content": r["content"],
                "filename": r["filename"],
                "filepath": r["filepath"],
                "page_num": r["page_num"],
                "score": float(similarity)
            })
            
        conn.close()
        
        # Sort and return top K
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        return scored_chunks[:top_k]
