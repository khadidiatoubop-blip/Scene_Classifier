"""
main.py  —  TensorFlow version
────────────────────────────────
Entry point pour le pipeline Intel Image Classification.

Usage
─────
  python main.py                   # entraînement avec paramètres par défaut
  python main.py --epochs 15       # nombre d'epochs personnalisé
  python main.py --predict         # inférence sur le dossier prediction/
"""

import argparse
import os
import numpy as np
import tensorflow as tf

from models.train_TensorFlow import train_model
from utils.prep_TensorFlow   import prepare_data, prepare_prediction

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


# ── CLI args ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Intel Image Classification — TensorFlow")
    p.add_argument("--train_dir",  default="data/training/seg_train")
    p.add_argument("--test_dir",   default="data/testing/seg_test")
    p.add_argument("--pred_dir",   default="data/prediction/seg_pred")
    p.add_argument("--save_path",  default="KhadidiatouBOP_model.keras")
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--epochs",     type=int,   default=15)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--val_split",  type=float, default=0.2)
    p.add_argument("--predict",    action="store_true",
                   help="Ignorer l'entraînement et prédire sur pred_dir")
    return p.parse_args()


# ── Training pipeline ─────────────────────────────────────────────────────────

def run_training(args: argparse.Namespace):
    # Step 1 — Data
    print("\n[1/2] Préparation des données …")
    train_gen, val_gen, test_gen = prepare_data(
        train_dir  = args.train_dir,
        test_dir   = args.test_dir,
        batch_size = args.batch_size,
        val_split  = args.val_split,
    )

    # Step 2 — Train
    print("\n[2/2] Entraînement …")
    model, history = train_model(
        train_generator = train_gen,
        val_generator   = val_gen,
        test_generator  = test_gen,
        num_epochs      = args.epochs,
        learning_rate   = args.lr,
        save_path       = args.save_path,
    )

    # Résumé
    best_val_acc = max(history.history["val_accuracy"]) * 100
    print("=" * 60)
    print("   Entraînement terminé !")
    print(f"   Meilleure val accuracy : {best_val_acc:.2f}%")
    print(f"   Modèle sauvegardé     : {args.save_path}")
    print("=" * 60)


# ── Prediction pipeline ───────────────────────────────────────────────────────

def run_prediction(args: argparse.Namespace):
    from models.cnn import build_intel_cnn

    print("=" * 60)
    print("   Intel CNN — Prédiction")
    print("=" * 60)

    # Charger le modèle
    model = tf.keras.models.load_model(args.save_path)
    print(f"\n  Modèle chargé : {args.save_path}")

    # Prediction generator
    pred_gen = prepare_prediction(
        pred_dir   = args.pred_dir,
        batch_size = args.batch_size,
    )

    # Inférence
    pred_gen.reset()
    predictions = model.predict(pred_gen, verbose=0)
    probs       = predictions.max(axis=1) * 100
    preds       = predictions.argmax(axis=1)
    filenames   = [os.path.basename(f) for f in pred_gen.filenames]

    print(f"\n  {'Fichier':<40} {'Classe prédite':<16} {'Confiance':>10}")
    print("  " + "─" * 70)
    for fname, pred, conf in zip(filenames, preds, probs):
        label = CLASS_NAMES[pred]
        print(f"  {fname:<40} {label:<16} {conf:>9.2f}%")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    if args.predict:
        run_prediction(args)
    else:
        run_training(args)