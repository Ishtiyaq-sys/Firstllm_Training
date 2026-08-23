import json
import random
import os

def check_data_mix():
    print("=== 1. Checking Dataset Statistics ===")
    try:
        with open("data_ultimate/stats.json", "r") as f:
            stats = json.load(f)
            print(f"Total Examples: {stats['total_examples']:,}")
            print("Data Sources Mixed:")
            for source in stats['sources']:
                print(f" - {source}")
    except Exception as e:
        print("Could not read stats.json:", e)

    print("\n=== 2. Sampling Random Training Data Blocks ===")
    try:
        # We read the raw text file to see how it's shuffled
        with open("data_ultimate/train_instruct.txt", "r", encoding="utf-8") as f:
            content = f.read()
            
        # Split into individual instruction examples
        examples = content.split("<|endoftext|>")
        examples = [e.strip() for e in examples if e.strip()]
        
        print(f"Found {len(examples):,} total individual conversations/code snippets in the training file.")
        
        # Pick 3 random examples to prove they are mixed
        print("\n--- RANDOM SAMPLE 1 ---")
        print(examples[random.randint(0, len(examples)-1)][:300] + "...\n")
        
        print("--- RANDOM SAMPLE 2 ---")
        print(examples[random.randint(0, len(examples)-1)][:300] + "...\n")
        
        print("--- RANDOM SAMPLE 3 ---")
        print(examples[random.randint(0, len(examples)-1)][:300] + "...\n")
        
    except Exception as e:
        print("Could not read train_instruct.txt:", e)

if __name__ == "__main__":
    check_data_mix()
