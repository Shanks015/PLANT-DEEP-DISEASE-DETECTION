import torch
from torch.utils.data import DataLoader, Dataset
import time

class SimpleDataset(Dataset):
    def __len__(self):
        return 100
    def __getitem__(self, idx):
        # Simulate some processing
        time.sleep(0.01)
        return torch.randn(3, 224, 224), torch.tensor(0)

def test_dataloader(num_workers):
    print(f"Testing DataLoader with num_workers={num_workers}...")
    ds = SimpleDataset()
    loader = DataLoader(ds, batch_size=8, num_workers=num_workers)
    
    start = time.time()
    try:
        for i, batch in enumerate(loader):
            if i >= 5: break
        print(f"Successfully loaded 5 batches in {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"Failed with num_workers={num_workers}: {e}")
        return False

if __name__ == "__main__":
    # Initialize CUDA if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        torch.randn(1).to(device)
        print("CUDA initialized.")

    success_0 = test_dataloader(0)
    print(f"num_workers=0 success: {success_0}")
    
    success_2 = test_dataloader(2)
    print(f"num_workers=2 success: {success_2}")
