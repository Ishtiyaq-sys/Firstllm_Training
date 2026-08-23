import os
import json
import urllib.request
import random

DATA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
DATA_DIR = "claude_level_data"
TRAIN_FILE = os.path.join(DATA_DIR, "train_instruct.txt")
VAL_FILE = os.path.join(DATA_DIR, "val_instruct.txt")

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("Downloading high-quality instruction dataset (Stanford Alpaca 52k)...")
    req = urllib.request.Request(DATA_URL, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode('utf-8'))
        
    print(f"Downloaded {len(data)} instruction pairs.")
    
    formatted_data = []
    for item in data:
        instruction = item.get('instruction', '').strip()
        input_text = item.get('input', '').strip()
        output_text = item.get('output', '').strip()
        
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
            
        formatted_example = f"{prompt}{output_text}\n<|endoftext|>\n\n"
        formatted_data.append(formatted_example)
        
    print("Formatting complete. Shuffling data...")
    random.seed(42)
    random.shuffle(formatted_data)
    
    val_size = max(1, int(len(formatted_data) * 0.05)) # 5% for validation
    val_data = formatted_data[:val_size]
    train_data = formatted_data[val_size:]
    
    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        f.writelines(train_data)
        
    with open(VAL_FILE, 'w', encoding='utf-8') as f:
        f.writelines(val_data)
        
    print(f"Data saved to {DATA_DIR}:")
    print(f"  - Train examples: {len(train_data)}")
    print(f"  - Val examples: {len(val_data)}")
    
    print("\nTraining Command Ready:")
    print(f"python train.py train --scale 50m --tokenizer_type bpe --mode instruct --train_file {TRAIN_FILE} --val_file {VAL_FILE} --batch_size 16 --gradient_accumulation_steps 8 --learning_rate 1e-4 --max_iters 50000")

if __name__ == "__main__":
    main()
