"""
PlantDoc dataset loader.

PlantDoc contains real-field images of plant diseases from web and farm
sources, providing a more realistic but noisier distribution compared
to the lab-controlled PlantVillage dataset.

Expects folder structure:
    data/processed/plantdoc/
        train/
            Apple_Scab/
                ...
        val/
            ...
        test/
            ...
"""

import os
from pathlib import Path

from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from torch.utils.data import Dataset

from .transforms import get_train_transforms, get_val_transforms


# PlantDoc -> PlantVillage class name mapping
# PlantDoc has fewer classes; we map them to PlantVillage names where possible.
PLANTDOC_TO_UNIFIED = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Grape Esca leaf": "Grape___Esca_(Black_Measles)",  # Added from PlantDoc
    "Grape leaf": "Grape___healthy",
    "Grape leaf black rot": "Grape___Black_rot",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Potato leaf": "Potato___healthy",
    "Raspberry leaf": "Raspberry___healthy",
    "Soybean leaf": "Soybean___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites_Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
}

# Build reverse mapping for easier lookup
from .plantvillage import CLASS_NAMES as PV_CLASS_NAMES


class PlantDocDataset(Dataset):
    """
    PlantDoc real-field disease dataset.

    Maps PlantDoc class names to unified PlantVillage indices for
    cross-domain benchmarking.

    Args:
        root: path to processed dataset root (e.g. data/processed/plantdoc)
        split: 'train', 'val', or 'test'
        transform: optional torchvision transform
        image_size: image size for auto-transforms
        aug_config: augmentation config dict
    """

    DOMAIN_LABEL = 1  # 1 = field/PlantDoc domain

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        image_size: int = 224,
        aug_config: dict | None = None,
    ):
        self.root = Path(root) / split
        self.split = split
        self.image_size = image_size

        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = get_train_transforms(image_size, aug_config)
        else:
            self.transform = get_val_transforms(image_size)

        # PlantVillage index mapping
        self.pv_class_to_idx = {name: idx for idx, name in enumerate(PV_CLASS_NAMES)}

        # Scan for images
        self.samples: list[tuple[str, int]] = []
        self.unmapped_classes: set[str] = set()
        self._scan_directory()

    def _scan_directory(self) -> None:
        """Walk the split directory, map class names to unified indices."""
        if not self.root.exists():
            print(f"  [WARN] Dataset directory not found: {self.root}")
            return

        for class_dir in sorted(self.root.iterdir()):
            if not class_dir.is_dir():
                continue

            raw_name = class_dir.name

            # Try direct mapping
            unified_name = PLANTDOC_TO_UNIFIED.get(raw_name)

            # Try case-insensitive match
            if unified_name is None:
                for pd_name, pv_name in PLANTDOC_TO_UNIFIED.items():
                    if pd_name.lower().replace(" ", "_") == raw_name.lower().replace(" ", "_"):
                        unified_name = pv_name
                        break

            if unified_name is None or unified_name not in self.pv_class_to_idx:
                self.unmapped_classes.add(raw_name)
                continue

            label = self.pv_class_to_idx[unified_name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((str(img_path), label))

        if self.unmapped_classes:
            print(f"  [WARN] PlantDoc unmapped classes: {self.unmapped_classes}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Returns:
            (image, class_label, domain_label, dummy_mask, dummy_severity)
        """
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            # If image is totally unreadable even with LOAD_TRUNCATED_IMAGES
            print(f"  [WARN] Skipping corrupted PlantDoc image: {path} - {e}")
            # Return the first sample instead of a zero tensor to avoid batch normalization issues
            return self.__getitem__(0)
            
        # Dummies for multi-task consistency
        mask = torch.zeros((self.image_size, self.image_size), dtype=torch.long)
        severity = torch.tensor(-1.0, dtype=torch.float32)  # -1 signals to skip in loss if needed
            
        return image, label, self.DOMAIN_LABEL, mask, severity

    @property
    def num_classes(self) -> int:
        return len(PV_CLASS_NAMES)
