import sys
import os

try:
    import torch
    import torchvision
    TORCH_AVAIL = True
except ImportError:
    TORCH_AVAIL = False

def main():
    print("="*60)
    print("--- Python Environment Diagnostics ---")
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version: {sys.version}")
    print(f"Current Working Directory: {os.getcwd()}")
    
    print("\n--- Package Status ---")
    if TORCH_AVAIL:
        print(f"[OK] Torch Version: {torch.__version__}")
        print(f"   Path: {torch.__file__}")
        print(f"[OK] Torchvision Version: {torchvision.__version__}")
        print(f"   Path: {torchvision.__file__}")
    else:
        print("❌ torch or torchvision NOT found in this environment.")

    print("\n--- System Path (sys.path) ---")
    for p in sys.path:
        print(f"  {p}")
    print("="*60)

if __name__ == "__main__":
    main()
