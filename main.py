"""
main.py
───────
Entry point for the Intel Image Classification pipeline.

Usage
─────
  python main.py                  # train with default settings
  python main.py --epochs 15      # custom number of epochs
  python main.py --predict        # run inference on prediction/ folder
"""

import argparse

import torch


from models.train import train_model
from utils.prep  import prepare_data, prepare_prediction

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


# ── CLI args ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Intel Image Classification")
    p.add_argument("--train_dir",  default="data/training/seg_train")
    p.add_argument("--test_dir",   default="data/testing/seg_test")
    p.add_argument("--pred_dir",   default="data/prediction/seg_pred")
    p.add_argument("--save_path",  default="KhadidiatouBOP_model.pth")
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--epochs",     type=int,   default=15)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--val_split",  type=float, default=0.2)
    p.add_argument("--predict",    action="store_true",
                   help="Skip training and run inference on pred_dir")
    return p.parse_args()


# ── Training pipeline ─────────────────────────────────────────────────────────

def run_training(args: argparse.Namespace):
    print("=" * 60)
    print("   Intel Image Classification — Training")
    print("=" * 60)

    # Step 1 — Data
    print("\n[1/2] Preparing data loaders …")
    train_loader, val_loader, test_loader = prepare_data(
        train_dir   = args.train_dir,
        test_dir    = args.test_dir,
        batch_size  = args.batch_size,
        val_split   = args.val_split,
    )

    # Step 2 — Train
    print("\n[2/2] Training …")
    model, history = train_model(
        train_loader  = train_loader,
        val_loader    = val_loader,
        test_loader   = test_loader,
        num_epochs    = args.epochs,
        learning_rate = args.lr,
        save_path     = args.save_path,
    )

    # Summary
    print("=" * 60)
    print("   Training complete!")
    print(f"   Best val accuracy  : {max(history['val_acc']):.2f}%")
    print(f"   Model saved to     : {args.save_path}")
    print("=" * 60)


# ── Prediction pipeline ───────────────────────────────────────────────────────

def run_prediction(args: argparse.Namespace):
    from models.cnn import IntelCNN

    print("=" * 60)
    print("   Intel Image Classification — Prediction")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   
   

    # Load model
    model = IntelCNN(num_classes=6)
    model.load_state_dict(torch.load(args.save_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"\n  Model loaded from : {args.save_path}")

    # Prediction loader
    pred_loader = prepare_prediction(
        pred_dir   = args.pred_dir,
        batch_size = args.batch_size,
    )

    # Inference
    print(f"\n  {'File':<40} {'Predicted class':<16} {'Confidence':>10}")
    print("  " + "─" * 70)

    with torch.no_grad():
        for images, paths in pred_loader:
            images  = images.to(device)
            logits  = model(images)
            probs   = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            for path, pred, conf in zip(paths, preds, confs):
                fname = path.split("/")[-1]
                label = CLASS_NAMES[pred.item()]
                print(f"  {fname:<40} {label:<16} {conf.item()*100:>9.2f}%")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    if args.predict:
        run_prediction(args)
    else:
        run_training(args)