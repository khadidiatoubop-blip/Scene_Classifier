"""
models/train.py
───────────────
Training loop for the Intel Image Classification CNN.

Handles:
  • One epoch of training / validation
  • Full training run with checkpointing (best val_loss saved)
  • Final evaluation on the test set
  • Per-class accuracy report
"""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from models.cnn import IntelCNN

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


# ── Single epoch ──────────────────────────────────────────────────────────────

def run_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device:    torch.device,
    phase:     str,                         # "train" | "val"
) -> Tuple[float, float]:
    """
    Run one epoch.
    Returns (avg_loss, accuracy_percent).
    """
    is_train = phase == "train"
    model.train(is_train)

    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

    return total_loss / total, 100.0 * correct / total


# ── Main training function ────────────────────────────────────────────────────

def train_model(
    train_loader:  DataLoader,
    val_loader:    DataLoader,
    test_loader:   DataLoader,
    num_classes:   int   = 6,
    num_epochs:    int   = 20,
    learning_rate: float = 1e-3,
    save_path:     str   = "KhadidiatouBOP_model.pth",
) -> Tuple[nn.Module, Dict[str, List]]:
    """
    Train IntelCNN and return the best model + history dict.

    Parameters
    ──────────
    train_loader  : augmented training DataLoader
    val_loader    : clean validation DataLoader
    test_loader   : test DataLoader (evaluated at the end only)
    num_classes   : number of output classes
    num_epochs    : total training epochs
    learning_rate : initial Adam learning rate
    save_path     : where to save the best model weights (.pth)

    Returns
    ───────
    model   : best model (lowest val_loss)
    history : dict with train_loss / val_loss / train_acc / val_acc per epoch
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device         : {device}")
    if device.type == "cuda":
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")

    # ── Model ─────────────────────────────────────────────────────────────
    model     = IntelCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )

    history: Dict[str, List] = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
    }

    best_val_loss = float("inf")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # ── Epoch loop ────────────────────────────────────────────────────────
    print(f"\n  {'Epoch':<8} {'Train Loss':>10} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10} {'Time':>7}")
    print("  " + "─" * 60)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, "train")
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,      device, "val")

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        flag    = " ✓" if val_loss < best_val_loss else ""

        print(
            f"  {epoch:02d}/{num_epochs:<5} "
            f"{train_loss:>10.4f} "
            f"{train_acc:>9.2f}% "
            f"{val_loss:>10.4f} "
            f"{val_acc:>9.2f}% "
            f"{elapsed:>6.1f}s"
            f"{flag}"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

    # ── Test evaluation ───────────────────────────────────────────────────
    print(f"\n  Loading best checkpoint → {save_path}")
    model.load_state_dict(torch.load(save_path, map_location=device))

    test_loss, test_acc = run_epoch(model, test_loader, criterion, None, device, "val")
    print(f"  Test loss : {test_loss:.4f}  |  Test accuracy : {test_acc:.2f}%")

    # Per-class accuracy
    _per_class_accuracy(model, test_loader, device, num_classes)

    return model, history


# ── Per-class accuracy report ─────────────────────────────────────────────────

def _per_class_accuracy(
    model:       nn.Module,
    loader:      DataLoader,
    device:      torch.device,
    num_classes: int,
) -> None:
    model.eval()
    correct = torch.zeros(num_classes)
    total   = torch.zeros(num_classes)

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            for c in range(num_classes):
                mask        = labels == c
                correct[c] += (preds[mask] == c).sum().item()
                total[c]   += mask.sum().item()

    print("\n  Per-class accuracy")
    print("  " + "─" * 30)
    for c in range(num_classes):
        acc = 100.0 * correct[c] / total[c] if total[c] > 0 else 0.0
        bar = "█" * int(acc // 5)
        print(f"  {CLASS_NAMES[c]:<12} {acc:>6.2f}%  {bar}")
    print()