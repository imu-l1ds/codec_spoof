from __future__ import annotations

import math
from typing import Any, Literal

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics import MeanMetric
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    MulticlassF1Score,
)

from .constants import DEFAULT_PROMPT
from .models import AudioCodeFrameClassifier, build_model

METRIC_NAMES = {
    "train": {
        "loss": "train/loss",
        "accuracy": "train/accuracy",
        "spoof_precision": "train/spoof_precision",
        "spoof_recall": "train/spoof_recall",
        "spoof_f1": "train/spoof_f1",
        "bonafide_f1": "train/bonafide_f1",
        "macro_f1": "train/macro_f1",
    },
    "val": {
        "loss": "val/loss",
        "accuracy": "val/accuracy",
        "spoof_precision": "val/spoof_precision",
        "spoof_recall": "val/spoof_recall",
        "spoof_f1": "val/spoof_f1",
        "bonafide_f1": "val/bonafide_f1",
        "macro_f1": "val/macro_f1",
    },
    "test": {
        "loss": "test/loss",
        "accuracy": "test/accuracy",
        "spoof_precision": "test/spoof_precision",
        "spoof_recall": "test/spoof_recall",
        "spoof_f1": "test/spoof_f1",
        "bonafide_f1": "test/bonafide_f1",
        "macro_f1": "test/macro_f1",
    },
}


def make_adamw_parameter_groups(
    model: AudioCodeFrameClassifier,
    backbone_lr: float,
    task_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Preserve separate backbone/task learning rates and decay rules."""

    backbone_parameter_ids = {
        id(parameter) for parameter in model.backbone.parameters()
    }
    buckets: dict[tuple[str, bool], list[nn.Parameter]] = {
        ("backbone", True): [],
        ("backbone", False): [],
        ("task", True): [],
        ("task", False): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        scope = "backbone" if id(parameter) in backbone_parameter_ids else "task"
        use_decay = parameter.ndim >= 2 and not name.endswith(".bias")
        buckets[(scope, use_decay)].append(parameter)

    parameter_groups = []
    for (scope, use_decay), parameters in buckets.items():
        if parameters:
            parameter_groups.append(
                {
                    "params": parameters,
                    "lr": backbone_lr if scope == "backbone" else task_lr,
                    "weight_decay": weight_decay if use_decay else 0.0,
                }
            )
    if not parameter_groups:
        raise RuntimeError("The model has no trainable parameters")
    return parameter_groups


class PartialSpoofModule(pl.LightningModule):
    """Lightning wrapper around the original LLM frame detector."""

    def __init__(
        self,
        experiment: str = "bidirlm_0_6b_embedding",
        n_codebooks: int = 8,
        codebook_size: int = 1024,
        backbone_dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto",
        tuning: Literal["lora", "full", "frozen"] = "lora",
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        gradient_checkpointing: bool = True,
        prompt_text: str = DEFAULT_PROMPT,
        dropout: float = 0.1,
        backbone_lr: float | None = None,
        head_lr: float = 5e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.03,
        class_weights: Literal["auto", "none"] = "auto",
    ) -> None:
        super().__init__()
        if min(n_codebooks, codebook_size, lora_r, lora_alpha) <= 0:
            raise ValueError("Codebook and LoRA dimensions must be positive")
        if backbone_lr is not None and backbone_lr <= 0:
            raise ValueError("backbone_lr must be positive or None")
        if head_lr <= 0 or weight_decay < 0:
            raise ValueError("head_lr must be positive and weight_decay non-negative")
        if not 0 <= warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if not 0 <= lora_dropout < 1 or not 0 <= dropout < 1:
            raise ValueError("dropout values must be in [0, 1)")
        self.save_hyperparameters()
        self.model, self.model_metadata = build_model(
            experiment=experiment,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            backbone_dtype=backbone_dtype,
            tuning=tuning,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            gradient_checkpointing=gradient_checkpointing,
            prompt_text=prompt_text,
            dropout=dropout,
        )
        # Frozen backbone parameters are reconstructed from the pinned Hub model.
        self.strict_loading = tuning == "full"
        self.register_buffer("loss_class_weights", torch.ones(2), persistent=True)
        self._class_weights_ready = class_weights == "none"
        for stage in ("train", "val", "test"):
            setattr(self, f"{stage}_loss", MeanMetric())
            setattr(self, f"{stage}_accuracy", BinaryAccuracy())
            setattr(self, f"{stage}_spoof_precision", BinaryPrecision())
            setattr(self, f"{stage}_spoof_recall", BinaryRecall())
            setattr(self, f"{stage}_spoof_f1", BinaryF1Score())
            setattr(self, f"{stage}_bonafide_f1", BinaryF1Score())
            setattr(
                self,
                f"{stage}_macro_f1",
                MulticlassF1Score(num_classes=2, average="macro"),
            )

    def forward(
        self,
        codes: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(codes, attention_mask)

    def _prepare_data_contract(self) -> None:
        data_module = self.trainer.datamodule
        metadata_reader = getattr(data_module, "train_metadata", None)
        if not callable(metadata_reader):
            raise TypeError("DataModule must expose train_metadata()")
        metadata = metadata_reader()
        expected = (self.hparams.n_codebooks, self.hparams.codebook_size)
        observed = (metadata.n_codebooks, metadata.codebook_size)
        if observed != expected:
            raise ValueError(
                f"Model expects codebook contract {expected}, but data provides {observed}"
            )

    def _prepare_class_weights(self) -> None:
        if self._class_weights_ready:
            return
        data_module = self.trainer.datamodule
        count_reader = getattr(data_module, "train_label_counts", None)
        if not callable(count_reader):
            raise TypeError("DataModule must expose train_label_counts()")
        counts = np.asarray(count_reader(), dtype=np.float64)
        if counts.shape != (2,) or np.any(counts <= 0):
            raise ValueError(f"Cannot balance label counts: {counts.tolist()}")
        weights = counts.sum() / (2.0 * counts)
        self.loss_class_weights.copy_(
            torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        )
        self._class_weights_ready = True

    def on_fit_start(self) -> None:
        self._prepare_data_contract()
        self._prepare_class_weights()

    def on_validation_start(self) -> None:
        self._prepare_data_contract()
        self._prepare_class_weights()

    def on_test_start(self) -> None:
        self._prepare_data_contract()
        self._prepare_class_weights()

    def _shared_step(
        self,
        batch: dict[str, Any],
        stage: Literal["train", "val", "test"],
    ) -> torch.Tensor:
        logits = self(batch["codes"], batch["attention_mask"])
        valid = batch["attention_mask"] & batch["labels"].ne(-100)
        valid_logits = logits[valid].float()
        valid_labels = batch["labels"][valid]
        if valid_labels.numel() == 0:
            raise RuntimeError("A batch contains no valid frames")
        loss_weights = (
            self.loss_class_weights if self.hparams.class_weights == "auto" else None
        )
        loss = F.cross_entropy(valid_logits, valid_labels, weight=loss_weights)
        probabilities = valid_logits.softmax(dim=-1)
        spoof_probability = probabilities[:, 0]
        bonafide_probability = probabilities[:, 1]
        spoof_target = valid_labels.eq(0)
        bonafide_target = valid_labels.eq(1)

        loss_metric: MeanMetric = getattr(self, f"{stage}_loss")
        accuracy: BinaryAccuracy = getattr(self, f"{stage}_accuracy")
        spoof_precision: BinaryPrecision = getattr(
            self, f"{stage}_spoof_precision"
        )
        spoof_recall: BinaryRecall = getattr(self, f"{stage}_spoof_recall")
        spoof_f1: BinaryF1Score = getattr(self, f"{stage}_spoof_f1")
        bonafide_f1: BinaryF1Score = getattr(self, f"{stage}_bonafide_f1")
        macro_f1: MulticlassF1Score = getattr(self, f"{stage}_macro_f1")
        loss_metric.update(loss.detach(), weight=valid_labels.numel())
        accuracy.update(spoof_probability, spoof_target)
        spoof_precision.update(spoof_probability, spoof_target)
        spoof_recall.update(spoof_probability, spoof_target)
        spoof_f1.update(spoof_probability, spoof_target)
        bonafide_f1.update(bonafide_probability, bonafide_target)
        macro_f1.update(valid_logits, valid_labels)

        names = METRIC_NAMES[stage]
        self.log(names["loss"], loss_metric, on_step=False, on_epoch=True)
        self.log(names["accuracy"], accuracy, on_step=False, on_epoch=True)
        self.log(
            names["spoof_precision"], spoof_precision, on_step=False, on_epoch=True
        )
        self.log(names["spoof_recall"], spoof_recall, on_step=False, on_epoch=True)
        self.log(names["spoof_f1"], spoof_f1, on_step=False, on_epoch=True)
        self.log(names["bonafide_f1"], bonafide_f1, on_step=False, on_epoch=True)
        self.log(
            names["macro_f1"],
            macro_f1,
            on_step=False,
            on_epoch=True,
            prog_bar=stage != "train",
        )
        return loss

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        self._shared_step(batch, "val")

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        self._shared_step(batch, "test")

    def predict_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> dict[str, Any]:
        logits = self(batch["codes"], batch["attention_mask"])
        return {
            "utterance_ids": batch["utterance_ids"],
            "lengths": batch["lengths"],
            "spoof_probability": logits.float().softmax(dim=-1)[..., 0],
            "predicted_label": logits.argmax(dim=-1),
            "attention_mask": batch["attention_mask"],
        }

    def configure_optimizers(self) -> dict[str, Any]:
        default_backbone_lr = 1e-4 if self.hparams.tuning == "lora" else 2e-5
        backbone_lr = self.hparams.backbone_lr or default_backbone_lr
        groups = make_adamw_parameter_groups(
            self.model,
            backbone_lr=backbone_lr,
            task_lr=self.hparams.head_lr,
            weight_decay=self.hparams.weight_decay,
        )
        optimizer = torch.optim.AdamW(groups)
        estimated_steps = self.trainer.estimated_stepping_batches
        if not math.isfinite(estimated_steps) or estimated_steps <= 0:
            raise RuntimeError(
                f"Invalid estimated stepping batches: {estimated_steps}"
            )
        total_steps = int(estimated_steps)
        warmup_steps = round(total_steps * self.hparams.warmup_ratio)
        from transformers import get_cosine_schedule_with_warmup

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["codec_spoof"] = {
            "format_version": 2,
            "filtered_state_dict": self.hparams.tuning != "full",
            "model_metadata": self.model_metadata,
        }
        if self.hparams.tuning == "full":
            return
        trainable_names = {
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        }
        persistent_names = trainable_names | {"loss_class_weights"}
        checkpoint["state_dict"] = {
            name: value
            for name, value in checkpoint["state_dict"].items()
            if name in persistent_names
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        metadata = checkpoint.get("codec_spoof", {}).get("model_metadata", {})
        saved_experiment = metadata.get("experiment")
        if saved_experiment and saved_experiment != self.hparams.experiment:
            raise ValueError(
                f"Checkpoint experiment {saved_experiment!r} does not match "
                f"configured experiment {self.hparams.experiment!r}"
            )
