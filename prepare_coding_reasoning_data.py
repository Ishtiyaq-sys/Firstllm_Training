import os
import random

try:
    from datasets import load_dataset
except ImportError:
    import subprocess
    print("Installing 'datasets' library...")
    subprocess.check_call(["pip", "install", "datasets"])
    from datasets import load_dataset

DATA_DIR = "claude_coding_research_data"
TRAIN_FILE = os.path.join(DATA_DIR, "train_instruct.txt")
VAL_FILE = os.path.join(DATA_DIR, "val_instruct.txt")

def process_huggingface_dataset(dataset_name, split="train"):
    print(f"Loading {dataset_name} ({split})...")
    ds = load_dataset(dataset_name, split=split)
    formatted = []
    
    for item in ds:
        # CodeAlpaca and Alpaca share this format
        instruction = item.get('instruction', '').strip()
        input_text = item.get('input', '').strip()
        output_text = item.get('output', '').strip()
        
        if not instruction or not output_text:
            continue
            
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
            
        formatted_example = f"{prompt}{output_text}\n<|endoftext|>\n\n"
        formatted.append(formatted_example)
        
    print(f"Loaded {len(formatted)} examples from {dataset_name}.")
    return formatted

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    formatted_data = []
    
    # 1. Stanford Alpaca (52k General Instruction)
    formatted_data.extend(process_huggingface_dataset("tatsu-lab/alpaca"))
    
    # 2. CodeAlpaca (20k Coding & Logic)
    formatted_data.extend(process_huggingface_dataset("sahil2801/CodeAlpaca-20k"))
    
    print("\nFormatting complete. Shuffling combined data...")
    random.seed(42)
    random.shuffle(formatted_data)
    
    val_size = max(1, int(len(formatted_data) * 0.05)) # 5% for validation
    val_data = formatted_data[:val_size]
    train_data = formatted_data[val_size:]
    
    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        f.writelines(train_data)
        
    with open(VAL_FILE, 'w', encoding='utf-8') as f:
        f.writelines(val_data)
        
    print(f"\n✅ High-Quality Coding & Research Data saved to {DATA_DIR}:")
    print(f"  - Total Train examples: {len(train_data)}")
    print(f"  - Total Val examples: {len(val_data)}")
    
    print("\n🚀 Training Command Ready:")
    print(f"python train.py train --scale 50m --tokenizer_type bpe --mode instruct --train_file {TRAIN_FILE} --val_file {VAL_FILE} --batch_size 16 --gradient_accumulation_steps 8 --learning_rate 1e-4 --max_iters 70000 --gradient_checkpointing --n_kv_head 2")

if __name__ == "__main__":
    main()
