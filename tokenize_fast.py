import os
import sys
from pathlib import Path
import numpy as np
import multiprocessing as mp
import time

# We need the tokenizer from our project
from tokenizer import BPETokenizerWrapper
from model_configs import ModelConfig

def process_chunk(args):
    chunk_idx, start_byte, end_byte, text_path, tok_dir = args
    
    # Load tokenizer inside the worker so it doesn't share memory
    tokenizer = BPETokenizerWrapper.load(tok_dir)
    
    ids_out = f"{text_path}_chunk{chunk_idx}_ids.bin"
    labels_out = f"{text_path}_chunk{chunk_idx}_labels.bin"
    
    f_ids = open(ids_out, "wb")
    f_labels = open(labels_out, "wb")
    
    buffer_ids = []
    buffer_labels = []
    RESPONSE_MARKER = "### Response:"
    
    processed = 0
    with open(text_path, "r", encoding="utf-8") as f:
        f.seek(start_byte)
        
        # If we are not at the very beginning, advance to the next endoftext marker
        # so we don't start reading in the middle of a block.
        if start_byte > 0:
            while True:
                line = f.readline()
                if not line or "<|endoftext|>" in line:
                    break
                    
        current_block = []
        while True:
            line = f.readline()
            if not line:
                break
                
            current_block.append(line)
            if "<|endoftext|>" in line:
                block = "".join(current_block).strip()
                current_block = []
                
                if not block:
                    continue
                    
                if RESPONSE_MARKER not in block:
                    ids = tokenizer.encode(block + "\n")
                    buffer_ids.extend(ids)
                    buffer_labels.extend(ids)
                else:
                    parts = block.split(RESPONSE_MARKER, maxsplit=1)
                    inst_ids = tokenizer.encode(parts[0] + RESPONSE_MARKER)
                    resp_ids = tokenizer.encode((parts[1] if len(parts) > 1 else "") + "\n<|endoftext|>")
                    buffer_ids.extend(inst_ids + resp_ids)
                    buffer_labels.extend([-100] * len(inst_ids) + resp_ids)
                    
                processed += 1
                
                # Show live progress in the terminal every 5,000 examples
                if processed % 5000 == 0:
                    percent = (processed / 4200000) * 100
                    print(f"\\r  [Tokenizer Status] Processed {processed:,} / ~4,200,000 examples ({percent:.1f}%) ... SSD flush active.", end="", flush=True)
                
                if len(buffer_ids) > 50000:
                    f_ids.write(np.array(buffer_ids, dtype=np.uint16).tobytes())
                    f_labels.write(np.array(buffer_labels, dtype=np.int16).tobytes())
                    f_ids.flush()
                    f_labels.flush()
                    os.fsync(f_ids.fileno())
                    os.fsync(f_labels.fileno())
                    buffer_ids.clear()
                    buffer_labels.clear()
                    import gc
                    gc.collect()

                # Safely exit if we've passed our chunk boundary
                if f.tell() > end_byte and end_byte != -1:
                    break

    if buffer_ids:
        f_ids.write(np.array(buffer_ids, dtype=np.uint16).tobytes())
        f_labels.write(np.array(buffer_labels, dtype=np.int16).tobytes())
        
    f_ids.close()
    f_labels.close()
    
    return chunk_idx, processed, ids_out, labels_out

def fast_tokenize(text_path, tok_dir, num_workers=4):
    print(f"==================================================")
    print(f" LLM Engineer Tool: Multi-Core Fast Tokenization")
    print(f"==================================================")
    
    file_size = os.path.getsize(text_path)
    print(f"File size: {file_size / (1024*1024*1024):.2f} GB")
    
    chunk_size = file_size // num_workers
    chunks = []
    
    for i in range(num_workers):
        start = i * chunk_size
        end = start + chunk_size if i < num_workers - 1 else -1
        chunks.append((i, start, end, text_path, tok_dir))
        
    print(f"Spawning {num_workers} isolated worker processes to prevent memory leaks...")
    
    start_time = time.time()
    
    # maxtasksperchild=1 forces the process to DIE and return 100% of RAM to Linux instantly
    with mp.Pool(num_workers, maxtasksperchild=1) as pool:
        results = pool.map(process_chunk, chunks)
        
    print(f"Tokenization completed in {time.time() - start_time:.1f} seconds.")
    print("Stitching chunks together...")
    
    # Stitch chunks
    final_ids = text_path.replace(".txt", "_ids.bin")
    final_labels = text_path.replace(".txt", "_labels.bin")
    
    with open(final_ids, "wb") as f_out_ids, open(final_labels, "wb") as f_out_labels:
        for res in sorted(results, key=lambda x: x[0]):
            _, proc_count, ids_out, labels_out = res
            
            with open(ids_out, "rb") as f_in:
                while chunk := f_in.read(1024*1024*10): # 10MB chunks
                    f_out_ids.write(chunk)
            with open(labels_out, "rb") as f_in:
                while chunk := f_in.read(1024*1024*10):
                    f_out_labels.write(chunk)
                    
            # Delete temp chunks
            os.remove(ids_out)
            os.remove(labels_out)
            
    print(f"Success! Final binary maps generated at: {final_ids}")

if __name__ == "__main__":
    text_path = "data_ultimate/train_instruct.txt"
    val_text_path = "data_ultimate/val_instruct.txt"
    tok_dir = "checkpoints_ultimate/tokenizer"
    
    # 1. Clean up any old binary maps first to prevent loading stale 8K encodings
    for bin_file in Path("data_ultimate").glob("*.bin"):
        print(f"Removing stale binary file: {bin_file}")
        bin_file.unlink(missing_ok=True)
        
    # 2. Force rebuild of tokenizer if vocab size is not 16000
    rebuild = True
    if os.path.exists(tok_dir):
        try:
            bpe = BPETokenizerWrapper.load(tok_dir)
            if bpe.vocab_size == 16000:
                print("Existing 16K BPE tokenizer found. Skipping training.")
                rebuild = False
        except Exception:
            pass
            
    if rebuild:
        import shutil
        if os.path.exists(tok_dir):
            shutil.rmtree(tok_dir)
            
        print("Training base BPE tokenizer (400MB representative sample, 16K vocab)...")
        os.makedirs(tok_dir, exist_ok=True)
        
        corpus_path = Path(tok_dir) / "_corpus.txt"
        max_bytes = 400 * 1024 * 1024 # 400MB
        bytes_written = 0
        
        with open(text_path, "r", encoding="utf-8") as f_in, open(corpus_path, "w", encoding="utf-8") as f_out:
            for line in f_in:
                f_out.write(line)
                bytes_written += len(line.encode("utf-8"))
                if bytes_written >= max_bytes:
                    break
                    
        bpe = BPETokenizerWrapper()
        print(f"Starting BPE training on {bytes_written / (1024*1024):.1f} MB sample...")
        bpe.train_on_files(
            [str(corpus_path)], 
            vocab_size=16000, 
            special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<|endoftext|>"]
        )
        bpe.save(tok_dir)
        corpus_path.unlink(missing_ok=True)
        print("Tokenizer ready!")
        
        # Print stats
        def print_tokenizer_stats(tokenizer, val_path):
            print("\n" + "=" * 50)
            print("  TOKENIZER STATISTICS & COVERAGE REPORT")
            print("=" * 50)
            print(f"Vocab Size: {tokenizer.vocab_size:,}")
            
            # Read a sample from validation file
            sample_size = 2 * 1024 * 1024 # 2MB
            if os.path.exists(val_path):
                with open(val_path, "r", encoding="utf-8") as f:
                    val_text = f.read(sample_size)
            else:
                val_text = "sample text"
                
            chars = len(val_text)
            tokens = len(tokenizer.encode(val_text))
            ratio = chars / tokens if tokens > 0 else 0
            print(f"Compression Ratio (Chars/Token) on Val: {ratio:.3f}")
            
            # Check coverage of key code symbols
            code_symbols = ["{", "}", "[", "]", "(", ")", "=", "+", "-", "*", "/", "<", ">", ";", ":", ",", ".", "_"]
            print("\nCode Symbol Encoding Coverage:")
            for sym in code_symbols:
                ids = tokenizer.encode(sym)
                print(f"  Symbol '{sym}' -> Encoded ID(s): {ids}")
            print("=" * 50 + "\n")
            
        print_tokenizer_stats(bpe, val_text_path)
        
    fast_tokenize(text_path, tok_dir, num_workers=6)
