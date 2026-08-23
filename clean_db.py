import sqlite3
from assistant.config import DB_PATH

def clean_database():
    print(f"Connecting to database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Check count of items before deleting
    cursor.execute("SELECT COUNT(*) FROM conversations")
    conv_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM memories")
    mem_count = cursor.fetchone()[0]
    
    print(f"Found {conv_count} conversations and {mem_count} memories.")
    
    # Purge conversations and memories
    cursor.execute("DELETE FROM conversations")
    cursor.execute("DELETE FROM memories")
    
    conn.commit()
    print("Database tables 'conversations' and 'memories' successfully purged!")
    
    # Verification
    cursor.execute("SELECT COUNT(*) FROM conversations")
    assert cursor.fetchone()[0] == 0
    cursor.execute("SELECT COUNT(*) FROM memories")
    assert cursor.fetchone()[0] == 0
    
    conn.close()
    print("Verification passed: Both tables are now empty.")

if __name__ == "__main__":
    clean_database()
