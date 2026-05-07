"""
Field dataset loader for self-collected phone camera images.

Expects folder structure:
    data/processed/field/
        test/
            Apple___Apple_scab/
                IMG_001.jpg
                ...
            Tomato___Late_blight/
                ...

Uses the same class naming convention as PlantVillage.
Typically used only for testing (no train split expected).
"""

from pathlib import Path

from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from torch.utils.data import Dataset

from .plantvillage import CLASS_NAMES
from .transforms import get_val_transforms


class FieldDataset(Dataset):
    """
    Small self-collected field dataset for on-farm evaluation.

    Uses PlantVillage class names. Domain label = 2.
    """

    DOMAIN_LABEL = 2

    def __init__(
        self,
        root: str,
        split: str = "test",
        transform=None,
        image_size: int = 224,
        **kwargs,
    ):
        self.root = Path(root) / split
        self.split = split
        self.transform = transform or get_val_transforms(image_size)

        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
        self.samples: list[tuple[str, int]] = []
        self._scan_directory()

    def _scan_directory(self) -> None:
        if not self.root.exists():
            print(f"  [WARN] Field dataset directory not found: {self.root}")
            return

        for class_dir in sorted(self.root.iterdir()):
            if not class_dir.is_dir():
                continue
            if class_dir.name not in self.class_to_idx:
                print(f"  [WARN] Unknown field class: {class_dir.name}")
                continue

            label = self.class_to_idx[class_dir.name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((str(img_path), label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            print(f"  [WARN] Skipping corrupted field image: {path} - {e}")
            return self.__getitem__(0)
            
        # Dummies
        mask = torch.zeros(image.shape[1:], dtype=torch.long)
        severity = torch.tensor(-1.0, dtype=torch.float32)
        
        return image, label, self.DOMAIN_LABEL, mask, severity

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)
