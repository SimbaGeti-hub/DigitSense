"""
PyTorch Lightning module for DigitSense training.

Encapsulates: forward pass, loss, optimizer, scheduler, and metric logging.
Everything controlled by config.yaml — no magic numbers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import Adam, AdamW, SGD, RMSprop
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    OneCycleLR,
    StepLR,
)
from torchmetrics import Accuracy, F1Score

from models.mlp import MLP


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance (demo — MNIST is balanced)."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


def build_loss(cfg: dict) -> nn.Module:
    loss_name = cfg["training"]["loss_function"]
    smoothing = cfg["training"].get("label_smoothing", 0.0)

    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=smoothing)
    if loss_name == "nll":
        return nn.NLLLoss()
    if loss_name == "focal":
        return FocalLoss()
    raise ValueError(f"Unknown loss function: {loss_name}")


def build_optimizer(cfg: dict, parameters) -> torch.optim.Optimizer:
    opt_name = cfg["training"]["optimizer"]
    lr = cfg["training"]["learning_rate"]
    wd = cfg["training"]["weight_decay"]
    mom = cfg["training"]["momentum"]

    if opt_name == "adam":
        return Adam(parameters, lr=lr, weight_decay=wd)
    if opt_name == "adamw":
        return AdamW(parameters, lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return SGD(parameters, lr=lr, momentum=mom, weight_decay=wd, nesterov=True)
    if opt_name == "rmsprop":
        return RMSprop(parameters, lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {opt_name}")


class DigitSenseModule(pl.LightningModule):
    """
    Lightning module wrapping the MLP for MNIST classification.

    Logs train/val loss, accuracy, and F1 every epoch.
    Supports AdamW, Adam, SGD, RMSprop optimizers.
    Supports cosine, plateau, onecycle, step schedulers.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()

        self.model = MLP.from_config(cfg)
        self.loss_fn = build_loss(cfg)

        num_classes = cfg["model"]["output_size"]
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")
        self.test_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

        print(f"\n  Model parameters: {self.model.count_parameters():,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch: tuple, stage: str) -> torch.Tensor:
        x, y = batch
        logits = self(x)

        if self.cfg["training"]["loss_function"] == "nll":
            loss = self.loss_fn(torch.log_softmax(logits, dim=1), y)
        else:
            loss = self.loss_fn(logits, y)

        preds = torch.argmax(logits, dim=1)

        self.log(f"{stage}/loss", loss, prog_bar=True, on_epoch=True, on_step=False)

        if stage == "train":
            self.train_acc(preds, y)
            self.log("train/accuracy", self.train_acc, prog_bar=True, on_epoch=True, on_step=False)
        elif stage == "val":
            self.val_acc(preds, y)
            self.val_f1(preds, y)
            self.log("val/accuracy", self.val_acc, prog_bar=True, on_epoch=True, on_step=False)
            self.log("val/f1", self.val_f1, prog_bar=False, on_epoch=True, on_step=False)
        elif stage == "test":
            self.test_acc(preds, y)
            self.test_f1(preds, y)
            self.log("test/accuracy", self.test_acc, on_epoch=True)
            self.log("test/f1", self.test_f1, on_epoch=True)

        return loss

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        self._shared_step(batch, "val")

    def test_step(self, batch: tuple, batch_idx: int) -> None:
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        optimizer = build_optimizer(self.cfg, self.model.parameters())
        scheduler_name = self.cfg["training"]["scheduler"]
        max_epochs = self.cfg["training"]["max_epochs"]

        if scheduler_name == "cosine":
            scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        if scheduler_name == "plateau":
            scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
            }

        if scheduler_name == "onecycle":
            scheduler = OneCycleLR(
                optimizer,
                max_lr=self.cfg["training"]["learning_rate"],
                epochs=max_epochs,
                steps_per_epoch=1,
            )
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        if scheduler_name == "step":
            scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        return optimizer
