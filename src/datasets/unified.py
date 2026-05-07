"""
Unified DataModule that combines multiple datasets for training.

Supports:
- Single-domain training (PlantVillage only)
- Multi-domain training with domain-balanced sampling (for DANN)
- Cross-domain evaluation (train on PV, test on PlantDoc/field)
"""

import os

import torch
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler

from .plantvillage import PlantVillageDataset
from .plantdoc import PlantDocDataset
from .field import FieldDataset


class UnifiedDataModule:
    """
    Creates DataLoaders for training, validation, and testing across
    multiple domains.

    Args:
        config: DotDict config object with data.* keys
    """

    def __init__(self, config):
        self.cfg = config.data
        self.image_size = self.cfg.get("image_size", 224)
        self.batch_size = self.cfg.get("batch_size", 16)
        self.num_workers = self.cfg.get("num_workers", 2)
        self.pin_memory = self.cfg.get("pin_memory", True)
        self.aug_config = self.cfg.get("augmentation", {})

        self.use_dann = config.model.get("use_dann", False)

        # Dataset instances (lazily populated)
        self._train_dataset = None
        self._val_dataset = None
        self._test_datasets = {}

    def setup(self) -> None:
        """Initialize all dataset instances."""
        pv_dir = self.cfg.get("plantvillage_dir", "data/processed/plantvillage")
        pd_dir = self.cfg.get("plantdoc_dir", "data/processed/plantdoc")
        field_dir = self.cfg.get("field_dir", "data/processed/field")

        # --- Training ---
        pv_train = PlantVillageDataset(
            pv_dir, "train", image_size=self.image_size, aug_config=self.aug_config
        )

        if self.use_dann:
            # For DANN: combine PlantVillage (labeled) + PlantDoc (unlabeled for domain)
            pd_train = PlantDocDataset(
                pd_dir, "train", image_size=self.image_size, aug_config=self.aug_config
            )
            self._train_dataset = ConcatDataset([pv_train, pd_train])
            # Create domain-balanced sampler
            self._train_sampler = self._build_domain_sampler(
                [0] * len(pv_train) + [1] * len(pd_train)
            )
        else:
            self._train_dataset = pv_train
            self._train_sampler = None

        # --- Validation ---
        self._val_dataset = PlantVillageDataset(
            pv_dir, "val", image_size=self.image_size
        )

        # --- Test datasets ---
        self._test_datasets["plantvillage"] = PlantVillageDataset(
            pv_dir, "test", image_size=self.image_size
        )

        pd_test = PlantDocDataset(pd_dir, "test", image_size=self.image_size)
        if len(pd_test) > 0:
            self._test_datasets["plantdoc"] = pd_test

        field_test = FieldDataset(field_dir, "test", image_size=self.image_size)
        if len(field_test) > 0:
            self._test_datasets["field"] = field_test

        # Log dataset sizes
        print(f"  [DATA] Train samples: {len(self._train_dataset)}")
        print(f"  [DATA] Val samples:   {len(self._val_dataset)}")
        for name, ds in self._test_datasets.items():
            print(f"  [DATA] Test ({name}): {len(ds)}")

    def _build_domain_sampler(self, domain_labels: list[int]) -> WeightedRandomSampler:
        """Build a sampler that balances across domains for DANN training."""
        domain_counts = {}
        for d in domain_labels:
            domain_counts[d] = domain_counts.get(d, 0) + 1

        weights = [1.0 / domain_counts[d] for d in domain_labels]
        return WeightedRandomSampler(
            weights, num_samples=len(domain_labels), replacement=True
        )

    def train_loader(self) -> DataLoader:
        return DataLoader(
            self._train_dataset,
            batch_size=self.batch_size,
            shuffle=(self._train_sampler is None),
            sampler=self._train_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,
        )

    def val_loader(self) -> DataLoader:
        return DataLoader(
            self._val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_loader(self, dataset_name: str = "plantvillage") -> DataLoader:
        ds = self._test_datasets.get(dataset_name)
        if ds is None:
            raise ValueError(
                f"Test dataset '{dataset_name}' not found. "
                f"Available: {list(self._test_datasets.keys())}"
            )
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataset_names(self) -> list[str]:
        return list(self._test_datasets.keys())

    @property
    def num_classes(self) -> int:
        from .plantvillage import CLASS_NAMES
        return len(CLASS_NAMES)

    def get_class_weights(self) -> torch.Tensor:
        """Calculate inverse frequency class weights for training."""
        if self._train_dataset is None:
            self.setup()
        
        # Get the base PlantVillage dataset (labeled)
        if isinstance(self._train_dataset, ConcatDataset):
            # For DANN, the first dataset is PlantVillage
            pv_ds = self._train_dataset.datasets[0]
        else:
            pv_ds = self._train_dataset
            
        counts = {}
        for _, label in pv_ds.samples:
            counts[label] = counts.get(label, 0) + 1
        
        num_classes = self.num_classes
        weights = torch.zeros(num_classes)
        
        # We only want to weight classes that are actually present.
        # For missing classes, we should use a default weight (e.g. 1.0)
        # but ensure present classes aren't drowned out.
        
        for i in range(num_classes):
            if i in counts:
                # Inverse sqrt frequency for present classes
                weights[i] = 1.0 / (counts[i] ** 0.5)
            else:
                # For missing classes, use the average weight of present classes 
                # or a fallback to avoid extreme bias.
                weights[i] = 0.0  # Set to 0 so the model doesn't try to learn them? 
                # Actually, setting to 0 might be too aggressive if we want the model to be 
                # able to predict them eventually. Let's use 1.0 but re-scale.
                weights[i] = 1.0
                
        # Handle the case where all weights are 1.0 (no samples at all?)
        if weights.sum() == 0:
            return torch.ones(num_classes)
            
        # Re-scale present classes so they are not drowned out by missing ones
        present_mask = torch.tensor([i in counts for i in range(num_classes)])
        if present_mask.any():
            avg_present_weight = weights[present_mask].mean()
            # Set missing classes to the average of present classes to keep scale consistent
            weights[~present_mask] = avg_present_weight
            
        # Normalize to mean 1.0
        weights = weights / weights.mean()
        return weights
