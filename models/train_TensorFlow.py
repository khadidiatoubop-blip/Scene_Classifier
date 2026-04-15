"""
models/train.py  —  TensorFlow version
────────────────────────────────────────
Training loop pour Intel Image Classification.

Gère :
  • Compilation du modèle avec class weights
  • Callbacks : ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
  • Entraînement via model.fit()
  • Évaluation finale sur le test set
  • Rapport de précision par classe
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models.cnn_TensorFlow import build_intel_cnn

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


# ── Callbacks ─────────────────────────────────────────────────────────────────

def get_callbacks(save_path: str = "intel_cnn_tf.keras") -> list:
    """
    Retourne la liste des callbacks d'entraînement.

    ModelCheckpoint   → sauvegarde le meilleur modèle (val_accuracy)
    ReduceLROnPlateau → divise le LR par 2 si val_loss stagne 3 epochs
    EarlyStopping     → arrête si pas d'amélioration après 7 epochs
    """
    return [
        keras.callbacks.ModelCheckpoint(
            filepath       = save_path,
            monitor        = "val_accuracy",
            save_best_only = True,
            verbose        = 1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 3,
            min_lr   = 1e-6,
            verbose  = 1,
        ),
        keras.callbacks.EarlyStopping(
            monitor              = "val_accuracy",
            patience             = 7,
            restore_best_weights = True,
            verbose              = 1,
        ),
    ]


# ── Main training function ────────────────────────────────────────────────────

def train_model(
    train_generator,
    val_generator,
    test_generator,
    num_classes   : int   = 6,
    num_epochs    : int   = 15,
    learning_rate : float = 3e-4,
    save_path     : str   = "KhadidiatouBOP_model.keras",
) -> tuple:
    """
    Compile, entraîne et évalue IntelCNN (TensorFlow).

    Parameters
    ──────────
    train_generator : générateur de données augmentées (train)
    val_generator   : générateur de données propres (validation)
    test_generator  : générateur de données propres (test)
    num_classes     : nombre de classes (default 6)
    num_epochs      : nombre maximum d'epochs (default 30)
    learning_rate   : learning rate initial Adam (default 3e-4)
    save_path       : chemin de sauvegarde du meilleur modèle

    Returns
    ───────
    model   : meilleur modèle entraîné
    history : objet History keras
    """
    # ── GPU check ─────────────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    print("=" * 60)
    print("   Intel CNN — TensorFlow Training")
    print(f"   GPU : {gpus if gpus else 'Non disponible (CPU)'}")
    print("=" * 60)

    # ── Class weights (compenser sea mal appris) ──────────────────────────
    class_weights = {
        0: 1.0,   # buildings
        1: 1.0,   # forest
        2: 1.0,   # glacier
        3: 1.0,   # mountain
        4: 2.5,   # sea  ← pénalisé davantage
        5: 1.0,   # street
    }

    # ── Modèle + compilation ──────────────────────────────────────────────
    model = build_intel_cnn(num_classes=num_classes)
    model.compile(
        optimizer = keras.optimizers.Adam(
            learning_rate = learning_rate,
            weight_decay  = 1e-4,
        ),
        loss    = "categorical_crossentropy",
        metrics = ["accuracy"],
    )

    # ── Entraînement ──────────────────────────────────────────────────────
    print(f"\n  Epochs max     : {num_epochs}")
    print(f"  Learning rate  : {learning_rate}")
    print(f"  Class weights  : {class_weights}\n")

    history = model.fit(
        train_generator,
        epochs          = num_epochs,
        validation_data = val_generator,
        callbacks       = get_callbacks(save_path),
        class_weight    = class_weights,
        verbose         = 1,
    )

    # ── Évaluation finale ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    test_loss, test_acc = model.evaluate(test_generator, verbose=0)
    print(f"  Test loss     : {test_loss:.4f}")
    print(f"  Test accuracy : {test_acc * 100:.2f}%")

    # ── Per-class accuracy ────────────────────────────────────────────────
    test_generator.reset()
    y_pred = np.argmax(model.predict(test_generator, verbose=0), axis=1)
    y_true = test_generator.classes

    print("\n  Per-class accuracy")
    print("  " + "─" * 35)
    for i, cls in enumerate(CLASS_NAMES):
        mask = y_true == i
        acc  = np.mean(y_pred[mask] == i) * 100
        bar  = "█" * int(acc // 5)
        print(f"  {cls:<12} {acc:>6.2f}%  {bar}")
    print()

    return model, history