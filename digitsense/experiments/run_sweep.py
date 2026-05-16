"""
DigitSense — hyperparameter experiment sweep.

Runs multiple training experiments with different configurations
and saves a comparison table to outputs/experiment_results.csv.

Usage:
    python experiments/run_sweep.py
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import torch
import yaml
import pytorch_lightning as pl

from data.dataset import MNISTDataModule
from training.module import DigitSenseModule
from training.callbacks import build_callbacks


EXPERIMENTS = [
    {
        "name": "baseline_adamw_gelu",
        "training": {"optimizer": "adamw", "learning_rate": 0.001, "batch_size": 128},
        "model": {"activation": "gelu", "dropout_rate": 0.3},
    },
    {
        "name": "sgd_relu",
        "training": {"optimizer": "sgd", "learning_rate": 0.01, "batch_size": 128},
        "model": {"activation": "relu", "dropout_rate": 0.3},
    },
    {
        "name": "adam_leaky_relu",
        "training": {"optimizer": "adam", "learning_rate": 0.001, "batch_size": 128},
        "model": {"activation": "leaky_relu", "dropout_rate": 0.3},
    },
    {
        "name": "adamw_gelu_small_batch",
        "training": {"optimizer": "adamw", "learning_rate": 0.001, "batch_size": 64},
        "model": {"activation": "gelu", "dropout_rate": 0.3},
    },
    {
        "name": "adamw_gelu_high_dropout",
        "training": {"optimizer": "adamw", "learning_rate": 0.001, "batch_size": 128},
        "model": {"activation": "gelu", "dropout_rate": 0.5},
    },
    {
        "name": "adamw_mish_low_dropout",
        "training": {"optimizer": "adamw", "learning_rate": 0.0005, "batch_size": 256},
        "model": {"activation": "mish", "dropout_rate": 0.2},
    },
]


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_config(base: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(base)
    for section, values in overrides.items():
        if section in ("name",):
            continue
        if section in cfg:
            cfg[section].update(values)
    cfg["training"]["max_epochs"] = 20
    cfg["callbacks"]["early_stopping"]["patience"] = 5
    return cfg


def run_experiment(exp: dict, base_cfg: dict) -> dict:
    cfg = merge_config(base_cfg, exp)
    name = exp["name"]

    print(f"\n{'='*55}")
    print(f"  Experiment: {name}")
    print(f"  Optimizer:  {cfg['training']['optimizer']}")
    print(f"  Activation: {cfg['model']['activation']}")
    print(f"  Batch size: {cfg['training']['batch_size']}")
    print(f"  Dropout:    {cfg['model']['dropout_rate']}")
    print(f"{'='*55}")

    cfg["paths"]["checkpoints"] = f"checkpoints/sweep/{name}/"
    cfg["paths"]["logs"] = f"logs/sweep/{name}/"
    cfg["logging"]["use_wandb"] = False

    pl.seed_everything(cfg["project"]["seed"], workers=True)

    datamodule = MNISTDataModule(cfg)
    model = DigitSenseModule(cfg)
    callbacks = build_callbacks(cfg)

    from pytorch_lightning.loggers import CSVLogger
    logger = CSVLogger(save_dir=cfg["paths"]["logs"], name=name)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    trainer = pl.Trainer(
        max_epochs=cfg["training"]["max_epochs"],
        accelerator=accelerator,
        devices=1,
        logger=logger,
        callbacks=callbacks,
        gradient_clip_val=cfg["training"]["gradient_clip_val"],
        enable_progress_bar=True,
        log_every_n_steps=10,
    )

    trainer.fit(model, datamodule=datamodule)
    results = trainer.test(model, datamodule=datamodule, ckpt_path="best", verbose=False)

    test_acc = results[0].get("test/accuracy", 0.0) if results else 0.0
    test_f1 = results[0].get("test/f1", 0.0) if results else 0.0

    return {
        "experiment": name,
        "optimizer": cfg["training"]["optimizer"],
        "activation": cfg["model"]["activation"],
        "batch_size": cfg["training"]["batch_size"],
        "learning_rate": cfg["training"]["learning_rate"],
        "dropout_rate": cfg["model"]["dropout_rate"],
        "test_accuracy": round(float(test_acc), 5),
        "test_f1": round(float(test_f1), 5),
    }


def main() -> None:
    base_cfg = load_config("config.yaml")
    Path("outputs").mkdir(exist_ok=True)

    all_results = []
    for exp in EXPERIMENTS:
        result = run_experiment(exp, base_cfg)
        all_results.append(result)
        print(f"\n  Result: acc={result['test_accuracy']:.4f}  f1={result['test_f1']:.4f}")

    all_results.sort(key=lambda r: r["test_accuracy"], reverse=True)

    out_path = Path("outputs/experiment_results.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n{'='*55}")
    print("  EXPERIMENT RESULTS (sorted by accuracy)")
    print(f"{'='*55}")
    print(f"  {'Experiment':<35} {'Acc':>8}  {'F1':>8}")
    print(f"  {'-'*35} {'-'*8}  {'-'*8}")
    for r in all_results:
        print(f"  {r['experiment']:<35} {r['test_accuracy']:>8.4f}  {r['test_f1']:>8.4f}")
    print(f"{'='*55}")
    print(f"\n  Results saved → {out_path}\n")


if __name__ == "__main__":
    main()
