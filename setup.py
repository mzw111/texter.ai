"""
setup.py — Run this once after cloning to download the trained model.
Usage: python setup.py
"""
import os
from huggingface_hub import snapshot_download

# ============================================================
# IMPORTANT: Replace this with your actual HuggingFace repo ID
# after uploading your model. Format: "your-username/your-repo"
# ============================================================
HF_REPO_ID = "YOUR_HF_USERNAME/texter-truecasing-model"
MODEL_DIR = "./final_model"

def main():
    if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
        print(f"✅ Model already exists at '{MODEL_DIR}'. Skipping download.")
        return

    print(f"📥 Downloading model from HuggingFace: {HF_REPO_ID}")
    print("   This may take a few minutes (~250MB)...")
    try:
        snapshot_download(repo_id=HF_REPO_ID, local_dir=MODEL_DIR)
        print(f"✅ Model downloaded successfully to '{MODEL_DIR}'!")
    except Exception as e:
        print(f"❌ Failed to download model: {e}")
        print(f"   Make sure you have updated HF_REPO_ID in setup.py with your real HuggingFace repo ID.")

if __name__ == "__main__":
    main()
