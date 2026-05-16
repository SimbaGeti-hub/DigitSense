"""
Data pipeline for DigitSense — MNIST digit classification.

Handles loading, cleaning, splitting, and serving data via
PyTorch Dataset and PyTorch Lightning DataModule.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MNISTDataset(Dataset):
    """PyTorch Dataset wrapping the Kaggle MNIST CSV format."""

    def __init__(self, features: np.ndarray, labels: np.ndarray | None = None) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        x = self.features[idx]
        if self.labels is not None:
            return x, self.labels[idx]
        return x


# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------

class DataCleaner:
    """Audits the raw dataframe and reports quality issues."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.report: dict[str, int | list] = {}

    def _pixel_hash(self, row: pd.Series) -> str:
        return hashlib.md5(row.values.tobytes()).hexdigest()

    def check_duplicates(self) -> DataCleaner:
        pixel_cols = [c for c in self.df.columns if c != "label"]
        hashes = self.df[pixel_cols].apply(self._pixel_hash, axis=1)
        n_dupes = int(hashes.duplicated().sum())
        self.report["duplicate_images"] = n_dupes
        self._dupe_mask = hashes.duplicated(keep="first")
        return self

    def check_constant_images(self) -> DataCleaner:
        pixel_cols = [c for c in self.df.columns if c != "label"]
        pixel_data = self.df[pixel_cols]
        std_per_row = pixel_data.std(axis=1)
        n_constant = int((std_per_row == 0).sum())
        self.report["constant_images"] = n_constant
        self._constant_mask = std_per_row == 0
        return self

    def check_class_balance(self) -> DataCleaner:
        if "label" in self.df.columns:
            counts = self.df["label"].value_counts().sort_index().to_dict()
            self.report["class_counts"] = counts
        return self

    def check_pixel_range(self) -> DataCleaner:
        pixel_cols = [c for c in self.df.columns if c != "label"]
        pixel_data = self.df[pixel_cols]
        out_of_range = int(((pixel_data < 0) | (pixel_data > 255)).any(axis=1).sum())
        self.report["out_of_range_pixels"] = out_of_range
        return self

    def clean(self) -> pd.DataFrame:
        mask = ~(self._dupe_mask | self._constant_mask)
        cleaned = self.df[mask].reset_index(drop=True)
        self.report["rows_before"] = len(self.df)
        self.report["rows_after"] = len(cleaned)
        self.report["rows_removed"] = len(self.df) - len(cleaned)
        return cleaned

    def print_report(self) -> None:
        print("\n" + "=" * 50)
        print("  DATA QUALITY REPORT")
        print("=" * 50)
        for key, val in self.report.items():
            if key == "class_counts":
                print(f"  Class distribution:")
                for digit, count in val.items():
                    print(f"    Digit {digit}: {count:,}")
            else:
                print(f"  {key.replace('_', ' ').title()}: {val}")
        print("=" * 50 + "\n")


# ---------------------------------------------------------------------------
# DataModule
# ---------------------------------------------------------------------------

class MNISTDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for MNIST.

    Handles the full pipeline: load → clean → split → normalize → serve.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.data_cfg = cfg["data"]
        self.train_cfg = cfg["training"]

    def prepare_data(self) -> None:
        path = Path(self.data_cfg["kaggle_path"])
        if not path.exists():
            raise FileNotFoundError(
                f"Data not found at {path}.\n"
                "Download from: https://www.kaggle.com/competitions/digit-recognizer\n"
                "Place train.csv in data/raw/"
            )

    def setup(self, stage: str | None = None) -> None:
        path = Path(self.data_cfg["kaggle_path"])
        df = pd.read_csv(path)

        cleaner = (
            DataCleaner(df)
            .check_duplicates()
            .check_constant_images()
            .check_class_balance()
            .check_pixel_range()
        )
        cleaner.print_report()
        df = cleaner.clean()

        pixel_cols = [c for c in df.columns if c != "label"]
        X = df[pixel_cols].values.astype(np.float32) / 255.0
        y = df["label"].values.astype(np.int64)

        train_ratio = self.data_cfg["train_ratio"]
        val_ratio = self.data_cfg["val_ratio"]
        test_ratio = self.data_cfg["test_ratio"]
        seed = self.cfg["project"]["seed"]

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=(val_ratio + test_ratio),
            stratify=y,
            random_state=seed,
        )
        val_fraction = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1.0 - val_fraction),
            stratify=y_temp,
            random_state=seed,
        )

        print(f"  Split sizes → train: {len(X_train):,} | val: {len(X_val):,} | test: {len(X_test):,}")

        self.train_dataset = MNISTDataset(X_train, y_train)
        self.val_dataset = MNISTDataset(X_val, y_val)
        self.test_dataset = MNISTDataset(X_test, y_test)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_cfg["batch_size"],
            shuffle=True,
            num_workers=self.data_cfg["num_workers"],
            pin_memory=self.data_cfg["pin_memory"],
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.train_cfg["batch_size"],
            shuffle=False,
            num_workers=self.data_cfg["num_workers"],
            pin_memory=self.data_cfg["pin_memory"],
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.train_cfg["batch_size"],
            shuffle=False,
            num_workers=self.data_cfg["num_workers"],
            pin_memory=self.data_cfg["pin_memory"],
        )
