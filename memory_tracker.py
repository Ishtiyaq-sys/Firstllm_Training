import psutil
import subprocess
import time
import threading
import os
import sys

def monitor_memory(pid):
    try:
        process = psutil.Process(pid)
        max_mem = 0
        while process.is_running():
            mem = process.memory_info().rss / (1024 * 1024)
            if mem > max_mem:
                max_mem = mem
            with open("mem_log.txt", "a") as f:
                f.write(f"RAM: {mem:.1f} MB\n")
            time.sleep(1)
    except Exception:
        pass

def main():
    with open("mem_log.txt", "w") as f:
        f.write("Starting...\n")
        
    cmd = [
        "conda", "run", "-n", "ai-ml",
        "python", "train.py", "train",
        "--scale", "50m",
        "--tokenizer_type", "bpe",
        "--mode", "instruct",
        "--train_file", "data_ultimate/train_instruct.txt",
        "--val_file", "data_ultimate/val_instruct.txt",
        "--batch_size", "4",
        "--num_epochs", "1"
    ]
    
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    t = threading.Thread(target=monitor_memory, args=(p.pid,))
    t.start()
    
    with open("train_debug.log", "w") as f:
        for line in p.stdout:
            f.write(line)
            f.flush()
            
    p.wait()

if __name__ == "__main__":
    main()
