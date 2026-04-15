"""
utils/prep.py
─────────────
Data preparation for the Intel Image Classification dataset.

"""

import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# ─── Constants ───────────────────────────────────────────────────────────────

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

# ImageNet statistics — proven to work well on natural scene datasets
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_SIZE = 150   # native resolution of the Intel dataset


# ─── Transforms ──────────────────────────────────────────────────────────────

def get_train_transforms() -> transforms.Compose:
    """
    Augmented pipeline applied ONLY to the training set.

    Choices justified for natural scene images:
    • RandomHorizontalFlip   – scenes are naturally mirrored
    • RandomRotation(15°)    – slight tilt is realistic
    • ColorJitter            – simulates lighting conditions
    • NO vertical flip       – upside-down mountain ≠ mountain
    • NO strong distortions  – overly aggressive augmentation
                               hurts accuracy on this dataset
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    """
    Deterministic pipeline for validation, test and prediction sets.
    Only resize + tensor conversion + normalisation — no randomness.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ─── DataLoaders ─────────────────────────────────────────────────────────────

def prepare_data(
    train_dir:   str   = "data/training/seg_train",
    test_dir:    str   = "data/testing/seg_test",
    batch_size:  int   = 32,
    val_split:   float = 0.2,
    num_workers: int   = 4,
    seed:        int   = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build and return (train_loader, val_loader, test_loader).

    Parameters
    ──────────
    train_dir   : path to the labelled training folder
    test_dir    : path to the labelled test folder
    batch_size  : mini-batch size (default 32)
    val_split   : fraction of training data held out for validation
    num_workers : parallel data-loading workers
    seed        : reproducibility seed for the train/val split

    Returns
    ───────
    train_loader, val_loader, test_loader
    """
    # ── 1. Load full training dataset with augmentation ───────────────────
    full_train_aug  = datasets.ImageFolder(train_dir, transform=get_train_transforms())

    # ── 2. Load full training dataset WITHOUT augmentation (for val subset)
    full_train_eval = datasets.ImageFolder(train_dir, transform=get_eval_transforms())

    # ── 3. Test dataset
    test_dataset = datasets.ImageFolder(test_dir, transform=get_eval_transforms())

    # ── 4. Verify class consistency ───────────────────────────────────────
    assert full_train_aug.classes == test_dataset.classes, (
        f"Class mismatch!\n"
        f"  train : {full_train_aug.classes}\n"
        f"  test  : {test_dataset.classes}"
    )

    _print_dataset_info(full_train_aug, test_dataset)

    # ── 5. Train / validation split (fixed seed for reproducibility) ──────
    n_total = len(full_train_aug)
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(n_total), [n_train, n_val], generator=generator
    )

    # Each subset gets the right transform
    train_subset = torch.utils.data.Subset(full_train_aug,  list(train_indices))
    val_subset   = torch.utils.data.Subset(full_train_eval, list(val_indices))

    # ── 6. Build DataLoaders ──────────────────────────────────────────────
    common_kwargs = dict(
        batch_size  = batch_size,
        num_workers = num_workers,
        pin_memory  = True,   # faster GPU transfer
    )

    train_loader = DataLoader(train_subset, shuffle=True,  **common_kwargs)
    val_loader   = DataLoader(val_subset,   shuffle=False, **common_kwargs)
    test_loader  = DataLoader(test_dataset, shuffle=False, **common_kwargs)

    print(f"\n  Train batches : {len(train_loader)}")
    print(f"  Val   batches : {len(val_loader)}")
    print(f"  Test  batches : {len(test_loader)}\n")

    return train_loader, val_loader, test_loader


# ─── Prediction loader (unlabelled images) ───────────────────────────────────

def prepare_prediction(
    pred_dir:    str = "prediction",
    batch_size:  int = 32,
    num_workers: int = 4,
) -> DataLoader:
    """
    DataLoader for the unlabelled prediction folder.
    Reads all images directly from a flat folder (no sub-directories).

    Returns
    ───────
    pred_loader  — each batch is (tensor, filepath)
    """
    from torchvision.datasets.folder import default_loader
    from torch.utils.data import Dataset

    class FlatImageDataset(Dataset):
        """All images in a flat folder, no class sub-directories."""

        EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

        def __init__(self, root: str, transform=None):
            self.root      = root
            self.transform = transform
            self.paths     = sorted([
                os.path.join(root, f)
                for f in os.listdir(root)
                if os.path.splitext(f)[1].lower() in self.EXTENSIONS
            ])
            if not self.paths:
                raise FileNotFoundError(f"No images found in: {root}")

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = default_loader(self.paths[idx])
            if self.transform:
                img = self.transform(img)
            return img, self.paths[idx]   # path returned so caller knows which file

    pred_dataset = FlatImageDataset(pred_dir, transform=get_eval_transforms())
    print(f"  Prediction images : {len(pred_dataset)}")

    return DataLoader(
        pred_dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _print_dataset_info(
    train_dataset: datasets.ImageFolder,
    test_dataset:  datasets.ImageFolder,
) -> None:
    """Print a per-class sample count table."""
    print("\n" + "─" * 50)
    print(f"  Classes : {train_dataset.classes}")
    print(f"  {'Class':<12} {'Train':>8} {'Test':>8}")
    print("  " + "─" * 30)

    train_counts = _count_per_class(train_dataset)
    test_counts  = _count_per_class(test_dataset)

    for cls in train_dataset.classes:
        print(f"  {cls:<12} {train_counts.get(cls, 0):>8} {test_counts.get(cls, 0):>8}")

    print(f"  {'TOTAL':<12} {sum(train_counts.values()):>8} {sum(test_counts.values()):>8}")
    print("─" * 50)


def _count_per_class(dataset: datasets.ImageFolder) -> dict:
    """Count samples per class in an ImageFolder dataset."""
    counts: dict = {cls: 0 for cls in dataset.classes}
    for _, label in dataset.samples:
        counts[dataset.classes[label]] += 1
    return counts


# ─── Quick smoke test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_loader, val_loader, test_loader = prepare_data(
        train_dir  = "data/training/seg_train",
        test_dir   = "data/testing/seg_test",
        batch_size = 32,
    )

    images, labels = next(iter(train_loader))
    print(f"Batch shape : {images.shape}")    # expected: [32, 3, 150, 150]
    print(f"Labels      : {labels}")
    print(f"Pixel min   : {images.min():.3f}")
    print(f"Pixel max   : {images.max():.3f}")