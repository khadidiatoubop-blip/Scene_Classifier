"""
utils/prep.py  —  TensorFlow version
─────────────────────────────────────
Data preparation for the Intel Image Classification dataset.

"""

import os
import numpy as np
import tensorflow.keras.preprocessing.image


# ─── Constants ────────────────────────────────────────────────────────────────

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IMAGE_SIZE  = (150, 150)


# ─── Data generators ──────────────────────────────────────────────────────────

def prepare_data(
    train_dir  = "data/training/seg_train",
    test_dir   = "data/testing/seg_test",
    batch_size = 32,
    val_split  = 0.2,
    seed       = 42,
):
    """
    Build and return (train_generator, val_generator, test_generator).

    Parameters
    ──────────
    train_dir  : path to the labelled training folder
    test_dir   : path to the labelled test folder
    batch_size : mini-batch size (default 32)
    val_split  : fraction of training data held out for validation
    seed       : reproducibility seed for the train/val split

    Returns
    ───────
    train_generator, val_generator, test_generator
    """
    # ── Augmentation pour le train uniquement ─────────────────────────────
    train_datagen = tensorflow.keras.preprocessing.image.ImageDataGenerator(
        rescale          = 1.0 / 255,      # normalisation [0,1]
        validation_split = val_split,
        horizontal_flip  = True,           # scènes naturellement miroirs
        rotation_range   = 20,             # légère rotation réaliste
        brightness_range = [0.7, 1.3],     # simule conditions d'éclairage
        zoom_range       = 0.1,            # léger zoom
        shear_range      = 0.1,            # légère déformation
    )

    # ── Pas d'augmentation pour val / test ────────────────────────────────
    eval_datagen = tensorflow.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)

    # ── Generators ────────────────────────────────────────────────────────
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size = IMAGE_SIZE,
        batch_size  = batch_size,
        class_mode  = "categorical",
        subset      = "training",
        seed        = seed,
        shuffle     = True,
    )

    val_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size = IMAGE_SIZE,
        batch_size  = batch_size,
        class_mode  = "categorical",
        subset      = "validation",
        seed        = seed,
        shuffle     = False,
    )

    test_generator = eval_datagen.flow_from_directory(
        test_dir,
        target_size = IMAGE_SIZE,
        batch_size  = batch_size,
        class_mode  = "categorical",
        shuffle     = False,
    )

    _print_dataset_info(train_generator, val_generator, test_generator)

    return train_generator, val_generator, test_generator


# ─── Prediction generator (images à plat, sans labels) ───────────────────────

def prepare_prediction(
    pred_dir   = "data/prediction/seg_pred",
    batch_size = 32,
):
    """
    Generator pour les images sans labels du dossier prediction/.
    Utilise flow_from_directory avec class_mode=None.

    Returns
    ───────
    pred_generator  — yields uniquement les tenseurs (pas de labels)
    """
    pred_datagen = tensorflow.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)

    pred_generator = pred_datagen.flow_from_directory(
        os.path.dirname(pred_dir),   # dossier parent
        classes     = [os.path.basename(pred_dir)],  # sous-dossier cible
        target_size = IMAGE_SIZE,
        batch_size  = batch_size,
        class_mode  = None,          # not label
        shuffle     = False,
    )

    print(f"  Prediction images : {pred_generator.samples}")
    return pred_generator


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _print_dataset_info(train_gen, val_gen, test_gen):
    print("\n" + "─" * 50)
    print(f"  Classes : {list(train_gen.class_indices.keys())}")
    print(f"\n  {'Split':<10} {'Samples':>10} {'Batches':>10}")
    print("  " + "─" * 30)
    print(f"  {'Train':<10} {train_gen.samples:>10} {len(train_gen):>10}")
    print(f"  {'Val':<10} {val_gen.samples:>10} {len(val_gen):>10}")
    print(f"  {'Test':<10} {test_gen.samples:>10} {len(test_gen):>10}")
    print("─" * 50 + "\n")


# ─── Smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_gen, val_gen, test_gen = prepare_data()
    images, labels = next(iter(train_gen))
    print(f"Batch shape : {images.shape}")   # (32, 150, 150, 3)
    print(f"Labels shape: {labels.shape}")   # (32, 6)
    print(f"Pixel min   : {images.min():.3f}")
    print(f"Pixel max   : {images.max():.3f}")