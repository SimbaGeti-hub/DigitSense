"""
DigitSense — main training entry point.

Usage:
    python train.py                         # uses config.yaml
    python train.py --config config.yaml    # explicit config path

Google Colab usage:
    !python train.py
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import yaml

from data.dataset import MNISTDataModule
from training.module import DigitSenseModule
from training.callbacks import build_callbacks


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)


def build_logger(cfg: dict):
    if cfg["logging"]["use_wandb"]:
        from pytorch_lightning.loggers import WandbLogger
        return WandbLogger(project=cfg["logging"]["wandb_project"], name=cfg["project"]["name"])

    from pytorch_lightning.loggers import CSVLogger
    return CSVLogger(save_dir=cfg["paths"]["logs"], name=cfg["project"]["name"])


def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    for path in cfg["paths"].values():
        Path(path).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"  {cfg['project']['name']} v{cfg['project']['version']}")
    print(f"{'='*50}")
    print(f"  Optimizer : {cfg['training']['optimizer'].upper()}")
    print(f"  Activation: {cfg['model']['activation'].upper()}")
    print(f"  Scheduler : {cfg['training']['scheduler']}")
    print(f"  Batch size: {cfg['training']['batch_size']}")
    print(f"  Max epochs: {cfg['training']['max_epochs']}")
    print(f"  Hidden    : {cfg['model']['hidden_layers']}")
    print(f"  Dropout   : {cfg['model']['dropout_rate']}")
    print(f"  BatchNorm : {cfg['model']['use_batch_norm']}")
    print(f"{'='*50}\n")

    datamodule = MNISTDataModule(cfg)
    model = DigitSenseModule(cfg)
    logger = build_logger(cfg)
    callbacks = build_callbacks(cfg)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    print(f"  Running on: {accelerator.upper()}\n")

    trainer = pl.Trainer(
        max_epochs=cfg["training"]["max_epochs"],
        accelerator=accelerator,
        devices=1,
        logger=logger,
        callbacks=callbacks,
        gradient_clip_val=cfg["training"]["gradient_clip_val"],
        log_every_n_steps=cfg["logging"]["log_every_n_steps"],
        deterministic=True,
    )

    trainer.fit(model, datamodule=datamodule)

    print("\n  Training complete. Running final test evaluation...\n")
    trainer.test(model, datamodule=datamodule, ckpt_path="best")

    print(f"\n  Best checkpoint saved to: {cfg['paths']['checkpoints']}")
    print(f"  Logs saved to: {cfg['paths']['logs']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DigitSense training")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
