"""
DigitSense — evaluation script.

Loads the best checkpoint, runs on the locked test set, and produces:
  - Overall accuracy, precision, recall, F1
  - Per-class metrics table
  - Confusion matrix (saved as PNG)
  - Misclassification gallery (saved as PNG)
  - Learning curves (if CSV log exists)

Usage:
    python evaluation/evaluate.py --checkpoint checkpoints/best-*.ckpt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix

from data.dataset import MNISTDataModule
from training.module import DigitSenseModule


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def collect_predictions(
    model: DigitSenseModule,
    datamodule: MNISTDataModule,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on the test set and return labels, predictions, logits."""
    model.eval()
    model.to(device)

    all_labels, all_preds, all_logits = [], [], []

    with torch.no_grad():
        for x, y in datamodule.test_dataloader():
            x = x.to(device)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            all_labels.extend(y.numpy())
            all_preds.extend(preds.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_logits)


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray, output_dir: Path) -> None:
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(range(10))
    ax.set_yticklabels(range(10))
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title("Confusion matrix (normalized)", fontsize=14)

    for i in range(10):
        for j in range(10):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    out_path = output_dir / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved → {out_path}")


def plot_misclassifications(
    datamodule: MNISTDataModule,
    labels: np.ndarray,
    preds: np.ndarray,
    output_dir: Path,
    n: int = 20,
) -> None:
    wrong_idx = np.where(labels != preds)[0]
    if len(wrong_idx) == 0:
        print("  No misclassifications found!")
        return

    sample_idx = wrong_idx[:n]

    all_x = []
    all_y = []
    for x, y in datamodule.test_dataloader():
        all_x.append(x)
        all_y.append(y)
    all_x = torch.cat(all_x).numpy()
    all_y = torch.cat(all_y).numpy()

    cols = 5
    rows = (len(sample_idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = axes.flatten()

    for i, idx in enumerate(sample_idx):
        img = all_x[idx].reshape(28, 28)
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(f"True: {labels[idx]}  Pred: {preds[idx]}", fontsize=9, color="red")
        axes[i].axis("off")

    for j in range(len(sample_idx), len(axes)):
        axes[j].axis("off")

    plt.suptitle("Misclassified examples", fontsize=14, y=1.02)
    plt.tight_layout()
    out_path = output_dir / "misclassifications.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Misclassification gallery saved → {out_path}")


def plot_learning_curves(log_dir: Path, output_dir: Path) -> None:
    csv_files = list(log_dir.rglob("metrics.csv"))
    if not csv_files:
        print("  No CSV logs found — skipping learning curves.")
        return

    df = pd.read_csv(csv_files[0])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for col, ax, title in [
        ("train/loss", axes[0], "Loss"),
        ("train/accuracy", axes[1], "Accuracy"),
    ]:
        train_col = f"train/{col.split('/')[-1]}" if "/" not in col else col
        val_col = train_col.replace("train", "val")

        if train_col in df.columns:
            data = df[["epoch", train_col]].dropna()
            ax.plot(data["epoch"], data[train_col], label="train", linewidth=2)
        if val_col in df.columns:
            data = df[["epoch", val_col]].dropna()
            ax.plot(data["epoch"], data[val_col], label="val", linewidth=2, linestyle="--")

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "learning_curves.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Learning curves saved → {out_path}")


def print_per_class_report(labels: np.ndarray, preds: np.ndarray) -> None:
    report = classification_report(
        labels, preds,
        target_names=[f"Digit {i}" for i in range(10)],
        digits=4,
    )
    print("\n" + "=" * 60)
    print("  PER-CLASS CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)
    print("=" * 60)


def main(checkpoint_path: str, config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    output_dir = Path(cfg["paths"]["outputs"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Evaluating on: {device}")
    print(f"  Checkpoint: {checkpoint_path}\n")

    model = DigitSenseModule.load_from_checkpoint(checkpoint_path, cfg=cfg)

    datamodule = MNISTDataModule(cfg)
    datamodule.prepare_data()
    datamodule.setup()

    labels, preds, logits = collect_predictions(model, datamodule, device)

    accuracy = (labels == preds).mean() * 100
    print(f"  Test accuracy: {accuracy:.4f}%")

    print_per_class_report(labels, preds)
    plot_confusion_matrix(labels, preds, output_dir)
    plot_misclassifications(datamodule, labels, preds, output_dir)
    plot_learning_curves(Path(cfg["paths"]["logs"]), output_dir)

    print(f"\n  All outputs saved to: {output_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DigitSense evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .ckpt file")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.checkpoint, args.config)
