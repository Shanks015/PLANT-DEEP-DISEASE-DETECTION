"""
Image augmentation and transform pipelines.

Provides consistent transform sets for training, validation, and
segmentation tasks with proper normalization for pretrained backbones.
"""

import torch
from torchvision import transforms


# ImageNet normalization (used by all pretrained torchvision backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224, aug_config: dict | None = None) -> transforms.Compose:
    """
    Training transforms with data augmentation.

    Args:
        image_size: target spatial size
        aug_config: augmentation parameters from config
    """
    aug = aug_config or {}
    transform_list = [
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.TrivialAugmentWide(), # Powerful automated augmentation
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    return transforms.Compose(transform_list)


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """Validation/test transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.143)),  # 256 for 224
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_segmentation_train_transforms(image_size: int = 224) -> dict:
    """
    Returns a dict with separate image and mask transforms that apply
    consistent spatial augmentation to both.

    Note: spatial transforms (flip, rotation, crop) are applied jointly
    via random state seeding in the dataset __getitem__.
    """
    return {
        "spatial": transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
        ]),
        "image_only": transforms.Compose([
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        "mask_only": transforms.Compose([
            transforms.ToTensor(),
        ]),
    }


def apply_background_jitter(image, mask):
    """
    Replaces the background (mask == 0) with random field-like textures.
    Args:
        image: PIL Image
        mask: Tensor or ndarray (0=bg, 1=leaf, 2=lesion)
    """
    import numpy as np
    from PIL import Image, ImageFilter
    
    img_np = np.array(image).copy()
    mask_np = np.array(mask)
    
    # Generate field-like noise (browns, greens, grays)
    # Background is mask == 0
    bg_mask = (mask_np == 0)
    if not np.any(bg_mask):
        return image

    h, w, _ = img_np.shape
    
    # Create a random texture background
    # 1. Base color (randomize between dirt/grass/concrete)
    bg_types = ['dirt', 'grass', 'concrete', 'sky']
    bg_type = np.random.choice(bg_types)
    
    if bg_type == 'dirt':
        base_color = np.array([101, 67, 33]) # Brown
    elif bg_type == 'grass':
        base_color = np.array([34, 139, 34]) # Forest Green
    elif bg_type == 'concrete':
        base_color = np.array([128, 128, 128]) # Gray
    else:
        base_color = np.array([135, 206, 235]) # Sky Blue

    # Add heavy noise and gradients
    noise = np.random.randint(-40, 40, (h, w, 3), dtype=np.int16)
    bg_texture = (base_color + noise).clip(0, 255).astype(np.uint8)
    
    # Optional: blur the background to simulate depth of field
    bg_img = Image.fromarray(bg_texture).filter(ImageFilter.GaussianBlur(radius=np.random.uniform(0, 3)))
    bg_texture = np.array(bg_img)

    # Apply mask
    img_np[bg_mask] = bg_texture[bg_mask]
    
    return Image.fromarray(img_np)


def denormalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Reverse ImageNet normalization for visualization."""

    mean = torch.tensor(mean).view(3, 1, 1).to(tensor.device)
    std = torch.tensor(std).view(3, 1, 1).to(tensor.device)
    return tensor * std + mean
