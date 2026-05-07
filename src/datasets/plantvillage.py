"""
PlantVillage dataset loader.

Expects folder structure:
    data/processed/plantvillage/
        train/
            Apple___Apple_scab/
                img001.jpg
                ...
            Apple___Black_rot/
                ...
        val/
            ...
        test/
            ...

PlantVillage contains 38 classes of healthy and diseased plant leaves
captured under controlled lab conditions.
"""

import os
from pathlib import Path

from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
import numpy as np
from torch.utils.data import Dataset

from .transforms import get_train_transforms, get_val_transforms, apply_background_jitter


# Standard 38-class PlantVillage class names (alphabetically sorted)
CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy", "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy", "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy", "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy", "Tomato___Bacterial_spot",
    "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]


class PlantVillageDataset(Dataset):
    """
    PlantVillage leaf disease dataset.

    Args:
        root: path to processed dataset root (e.g. data/processed/plantvillage)
        split: 'train', 'val', or 'test'
        transform: optional torchvision transform (auto-selected if None)
        image_size: image size for auto-transforms
        aug_config: augmentation config dict for training transforms
    """

    DOMAIN_LABEL = 0  # 0 = lab/PlantVillage domain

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

        # Auto-select transforms
        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = get_train_transforms(image_size, aug_config)
        else:
            self.transform = get_val_transforms(image_size)

        # Build class-to-index mapping
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}

        # Scan for images
        self.samples: list[tuple[str, int]] = []
        self._scan_directory()

    def _scan_directory(self) -> None:
        """Walk the split directory and collect (path, label) pairs."""
        if not self.root.exists():
            print(f"  [WARN] Dataset directory not found: {self.root}")
            return

        for class_dir in sorted(self.root.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            if class_name not in self.class_to_idx:
                # Try to match by removing all non-alphanumeric characters
                def _normalize(s):
                    return "".join(c for c in s.lower() if c.isalnum())
                
                matched = False
                norm_class_name = _normalize(class_name)
                for known in CLASS_NAMES:
                    if _normalize(known) == norm_class_name:
                        class_name = known
                        matched = True
                        break
                if not matched:
                    print(f"  [WARN] Unknown class: {class_dir.name}, skipping")
                    continue

            label = self.class_to_idx[class_name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((str(img_path), label))

    def __len__(self) -> int:
        return len(self.samples)

    def _generate_synthetic_targets(self, image: Image.Image, label: int, img_path: str = None) -> tuple:
        """
        Generate or load segmentation mask and severity score.
        - Background: 0
        - Healthy Leaf: 1
        - Lesion: 2 (only if class is diseased)
        """

        # 1. Try to load REAL mask first if path is provided and file exists
        if img_path:
            p = Path(img_path)
            # Strategy: look for a parallel 'masks' folder
            # e.g. data/processed/plantvillage/val/Class/img.jpg -> data/processed/plantvillage/masks/val/Class/img.png
            mask_path = p.parents[2] / "masks" / p.parents[1].name / p.name / p.with_suffix(".png").name
            if mask_path.exists():
                try:
                    mask_img = Image.open(mask_path).convert("L").resize((self.image_size, self.image_size), Image.NEAREST)
                    mask_np = np.array(mask_img)
                    
                    # Calculate severity from real mask
                    leaf_area = np.sum(mask_np >= 1)
                    lesion_area = np.sum(mask_np == 2)
                    severity = float(lesion_area / max(leaf_area, 1))
                    
                    return torch.from_numpy(mask_np).long(), torch.tensor(severity, dtype=torch.float32)
                except Exception as e:
                    print(f"  [WARN] Failed to load real mask at {mask_path}: {e}")

        # 2. Fallback to synthetic logic
        img_np = np.array(image.resize((self.image_size, self.image_size)))
        r, g, b = img_np[:,:,0], img_np[:,:,1], img_np[:,:,2]
        intensity = img_np.mean(axis=2)
        
        # Leaf mask: Foreground is strictly within a "plant-like" intensity and greenness
        # background in lab is often > 230 or < 20
        leaf_mask = (intensity > 25) & (intensity < 225)
        
        lesion_mask = np.zeros_like(leaf_mask)
        class_name = CLASS_NAMES[label].lower()
        
        # EXPLICIT: Only generate lesions if NOT healthy
        if "healthy" not in class_name:
            # Place 2-6 random circular lesions on the leaf
            num_lesions = np.random.randint(2, 7)
            y_coords, x_coords = np.where(leaf_mask)
            if len(y_coords) > 50: # Ensure enough leaf area for sampling
                for _ in range(num_lesions):
                    idx = np.random.randint(0, len(y_coords))
                    cy, cx = y_coords[idx], x_coords[idx]
                    radius = np.random.randint(4, 12) # Smaller, more realistic lesions
                    
                    y, x = np.ogrid[:self.image_size, :self.image_size]
                    dist = (x - cx)**2 + (y - cy)**2
                    lesion_mask[dist <= radius**2] = 1
        
        # Combine into final mask: 0=bg, 1=leaf, 2=lesion
        lesion_mask = lesion_mask & leaf_mask
        final_mask = np.zeros_like(leaf_mask, dtype=np.uint8)
        final_mask[leaf_mask] = 1
        final_mask[lesion_mask] = 2
        
        # Calculated Severity: ratio of lesion to leaf area
        leaf_area = np.sum(leaf_mask)
        lesion_area = np.sum(lesion_mask)
        severity = float(lesion_area / max(leaf_area, 1))
        
        return torch.from_numpy(final_mask).long(), torch.tensor(severity, dtype=torch.float32)

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
            (image, class_label, domain_label, seg_mask, severity)
        """
        path, label = self.samples[idx]
        try:
            image_raw = Image.open(path).convert("RGB")
            
            # Generate or load targets
            mask, severity = self._generate_synthetic_targets(image_raw, label, img_path=path)
            
            # [NEW] Apply background jitter for training to bridge domain gap
            if self.split == "train":
                image_raw = apply_background_jitter(image_raw, mask)
            
            if self.transform:
                image = self.transform(image_raw)
            else:
                image = image_raw
        except Exception as e:
            print(f"  [WARN] Skipping corrupted PlantVillage image: {path} - {e}")
            # Return first sample to avoid batch normalization issues
            return self.__getitem__(0)
            
        return image, label, self.DOMAIN_LABEL, mask, severity

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)
