"""
Custom PyTorch Lightning callbacks for DigitSense.
"""

from __future__ import annotations

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
    RichProgressBar,
)


def build_callbacks(cfg: dict) -> list[pl.Callback]:
    """Build all training callbacks from config."""
    cb_cfg = cfg["callbacks"]
    paths_cfg = cfg["paths"]

    callbacks = [
        EarlyStopping(
            monitor=cb_cfg["early_stopping"]["monitor"],
            patience=cb_cfg["early_stopping"]["patience"],
            mode=cb_cfg["early_stopping"]["mode"],
            verbose=True,
        ),
        ModelCheckpoint(
            dirpath=paths_cfg["checkpoints"],
            monitor=cb_cfg["checkpoint"]["monitor"],
            mode=cb_cfg["checkpoint"]["mode"],
            save_top_k=cb_cfg["checkpoint"]["save_top_k"],
            filename=cb_cfg["checkpoint"]["filename"],
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        RichProgressBar(),
    ]

    return callbacks
