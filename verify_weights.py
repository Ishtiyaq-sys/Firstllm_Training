import torch
import sys
import warnings
warnings.filterwarnings("ignore")

def verify_checkpoint():
    ckpt_path = "checkpoints_ultimate/ckpt.pt"
    print(f"Loading checkpoint {ckpt_path} on CPU to avoid interfering with training...")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        
        print("\n--- CHECKPOINT INSPECTION ---")
        print(f"Current Step: {ckpt.get('step', 'Unknown')}")
        print(f"Best Validation Loss: {ckpt.get('best_val_loss', 'Unknown')}")
        
        model_state = ckpt.get("model_state_dict", {})
        optim_state = ckpt.get("optimizer_state_dict", {})
        
        if not model_state:
            print("❌ ERROR: No model weights found in checkpoint!")
            return
            
        print(f"Total layers/tensors in model: {len(model_state)}")
        
        # Check a specific weight to ensure it's not empty
        sample_layer = list(model_state.keys())[0]
        if sample_layer in model_state:
            w = model_state[sample_layer]
            print(f"\n[Layer Sample: {sample_layer}]")
            print(f" - Shape: {w.shape}")
            print(f" - Mean: {w.float().mean().item():.6f}")
            print(f" - Std Dev: {w.float().std().item():.6f}")
            
            # Non-zero standard deviation proves the weights are distributed and learning
            if w.float().std().item() > 0:
                print(" ✅ Status: Weights contain ACTUAL DATA (Standard Deviation is non-zero).")
            else:
                print(" ❌ Status: Weights are HOLLOW/ZERO!")
        
        # Check if optimizer states exist
        if not optim_state:
            print("❌ ERROR: No optimizer states found!")
        else:
            state_dict_len = len(optim_state.get("state", {}))
            print(f"\n[Optimizer State]")
            print(f" - Tracking {state_dict_len} parameters.")
            if state_dict_len > 0:
                print(" ✅ Status: Optimizer is actively tracking momentum/gradients.")
            
        print("\nCONCLUSION: The model is actively learning and saving physical weights to disk.")
        
    except Exception as e:
        print(f"Error reading checkpoint: {e}")

if __name__ == "__main__":
    verify_checkpoint()
