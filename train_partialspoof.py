"""Fair comparison of four backbones for PartialSpoof frame localization.

Experiments (only the backbone/attention pattern changes):
    qwen3_causal        Qwen3-0.6B-Base with its original causal mask
    qwen3_bidirectional Qwen3-0.6B-Base with config.is_causal=False
    modernbert_large    Native bidirectional ModernBERT-large
    bidirlm_0_6b_embedding
                        Native bidirectional BidirLM-0.6B-Embedding

All experiments share the same prompt-conditioned frame representation,
classification head, loss, optimizer, and evaluation code. RVQ-1 is an
independent semantic token; RVQ-2:8 are combined into an acoustic token by a
learned softmax-weighted sum. Each frame is represented by three Transformer
tokens: [semantic, acoustic, query]. Only query positions are classified. The
semantic and acoustic embeddings are never added or concatenated into one token.
The default PEFT setup is a controlled standard-LoRA baseline applied to every
linear Transformer layer (r=32, alpha=64, dropout=0.05); DoRA, rsLoRA, PiSSA,
LoRA+, and quantization are intentionally disabled.
Input HDF5 files are produced by extract_speechtokenizer.py.

Label convention in PartialSpoof segment labels:
    0 = spoof, 1 = bonafide

No sequence is truncated. With the default --batch-size 1 there is no padding.
When batch size is greater than 1, code sequences are padded only inside the
batch; attention_mask excludes padded frames and labels use ignore_index=-100.

Example:
    python train_partialspoof.py \
        --experiment qwen3_bidirectional \
        --data-dir /data/PartialSpoof/database/speechtokenizer_codes \
        --tuning lora --batch-size 1 --grad-accum-steps 16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


DEFAULT_DATA_DIR = Path("data/PartialSpoof/database/speechtokenizer_codes")
MODEL_FILE_SUFFIX = "speechtokenizer_hubert_avg.h5"
EXPERIMENTS = {
    "qwen3_causal": {
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "backbone_kind": "qwen3",
        "is_causal": True,
    },
    "qwen3_bidirectional": {
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "backbone_kind": "qwen3",
        "is_causal": False,
    },
    "modernbert_large": {
        "model_id": "answerdotai/ModernBERT-large",
        "backbone_kind": "modernbert",
        "is_causal": False,
    },
    "bidirlm_0_6b_embedding": {
        "model_id": "BidirLM/BidirLM-0.6B-Embedding",
        "backbone_kind": "bidirlm",
        "is_causal": False,
        # Pin the reviewed Transformers-5-compatible custom implementation.
        "revision": "f6279763d6bd59ff963897965f29fed0b447ed3c",
        "trust_remote_code": True,
    },
}
DEFAULT_PROMPT = (
    "You are a local audio spoof detector. The following audio is represented "
    "at 20 milliseconds per frame. Each frame contains a semantic token, an "
    "acoustic token, and a classification query. At every query position, "
    "classify the corresponding frame as bonafide or spoof."
)


def path_argument(value: str) -> Path:
    """Parse CLI paths consistently on Linux, macOS, and Windows."""

    return Path(value).expanduser()


class SpeechTokenH5Dataset(Dataset):
    """Lazy, worker-safe reader for the packed SpeechTokenizer HDF5 format."""

    def __init__(self, path: str | Path, limit: int | None = None) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._h5: h5py.File | None = None
        with h5py.File(self.path, "r") as h5:
            if not bool(h5.attrs.get("complete", False)):
                raise RuntimeError(f"Incomplete extraction file: {self.path}")
            required = {
                "codes",
                "labels",
                "offsets",
                "utt_ids",
                "num_audio_samples",
                "sample_rates",
            }
            missing = required - set(h5.keys())
            if missing:
                raise KeyError(f"{self.path}: missing datasets {sorted(missing)}")
            available = len(h5["utt_ids"])
            self.n_codebooks = int(h5.attrs["n_q"])
            self.codebook_size = int(h5.attrs["codebook_size"])
        if limit is not None and limit <= 0:
            raise ValueError("Dataset limit must be positive or None")
        self.length = min(available, limit) if limit is not None else available

    def __len__(self) -> int:
        return self.length

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r", swmr=True)
        return self._h5

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        h5 = self._file()
        left, right = (int(v) for v in h5["offsets"][index : index + 2])
        # Stored shape is [K, T]; model input is [T, K].
        codes = np.asarray(h5["codes"][:, left:right], dtype=np.int64).T.copy()
        labels = np.asarray(h5["labels"][left:right], dtype=np.int64)
        if len(codes) != len(labels):
            raise ValueError(
                f"index={index}: code frames={len(codes)}, label frames={len(labels)}"
            )
        return {
            "codes": torch.from_numpy(codes),
            "labels": torch.from_numpy(labels),
            "utterance_id": h5["utt_ids"][index].decode("utf-8"),
            "length": len(labels),
        }

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            # h5py may already be partially torn down during interpreter exit.
            pass


def collate_frame_sequences(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate full sequences; padding is used only when len(batch) > 1."""

    if not batch:
        raise ValueError("Empty batch")
    batch_size = len(batch)
    max_length = max(int(item["length"]) for item in batch)
    n_codebooks = batch[0]["codes"].shape[1]
    codes = torch.zeros(batch_size, max_length, n_codebooks, dtype=torch.long)
    labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
    lengths = torch.empty(batch_size, dtype=torch.long)
    utterance_ids: list[str] = []

    for row, item in enumerate(batch):
        length = int(item["length"])
        if item["codes"].shape != (length, n_codebooks):
            raise ValueError(f"Unexpected code shape {item['codes'].shape}")
        codes[row, :length] = item["codes"]
        labels[row, :length] = item["labels"]
        attention_mask[row, :length] = True
        lengths[row] = length
        utterance_ids.append(item["utterance_id"])

    return {
        "codes": codes,
        "labels": labels,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "utterance_ids": utterance_ids,
    }


class AudioCodeFrameClassifier(nn.Module):
    """Prompt + per-frame [semantic, acoustic, query] -> [B, T, 2]."""

    def __init__(
        self,
        backbone: nn.Module,
        backbone_kind: str,
        hidden_size: int,
        prompt_token_ids: Sequence[int],
        n_codebooks: int = 8,
        codebook_size: int = 1024,
        dropout: float = 0.1,
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone_kind = backbone_kind
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        if n_codebooks < 2:
            raise ValueError("Hierarchical fusion requires at least two codebooks")
        self.audio_embeddings = nn.ModuleList(
            [nn.Embedding(codebook_size, hidden_size) for _ in range(n_codebooks)]
        )
        # RVQ-1 is independent. Softmax weights only compete among RVQ-2:K.
        self.acoustic_fusion_logits = nn.Parameter(torch.zeros(n_codebooks - 1))
        self.semantic_type_embedding = nn.Parameter(torch.zeros(hidden_size))
        self.acoustic_type_embedding = nn.Parameter(torch.zeros(hidden_size))
        self.frame_query_embedding = nn.Parameter(torch.empty(hidden_size))
        self.semantic_norm = nn.LayerNorm(hidden_size)
        self.acoustic_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 2)
        prompt_ids = torch.as_tensor(prompt_token_ids, dtype=torch.long)
        if prompt_ids.ndim != 1 or prompt_ids.numel() == 0:
            raise ValueError("prompt_token_ids must be a non-empty 1-D sequence")
        self.register_buffer("prompt_token_ids", prompt_ids, persistent=False)

        for embedding in self.audio_embeddings:
            nn.init.normal_(embedding.weight, mean=0.0, std=initializer_range)
        nn.init.normal_(self.semantic_type_embedding, mean=0.0, std=initializer_range)
        nn.init.normal_(self.acoustic_type_embedding, mean=0.0, std=initializer_range)
        nn.init.normal_(self.frame_query_embedding, mean=0.0, std=initializer_range)
        nn.init.normal_(self.classifier.weight, mean=0.0, std=initializer_range)
        nn.init.zeros_(self.classifier.bias)

    def _bidirlm_core(self) -> nn.Module:
        """Return the BidirLMModel, unwrapping PEFT when LoRA is enabled."""

        get_base_model = getattr(self.backbone, "get_base_model", None)
        core = get_base_model() if callable(get_base_model) else self.backbone
        required = ("embed_tokens", "layers", "rotary_emb", "norm")
        missing = [name for name in required if not hasattr(core, name)]
        if missing:
            raise AttributeError(f"BidirLM core is missing attributes: {missing}")
        return core

    def _prompt_embeddings(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        if self.backbone_kind == "bidirlm":
            return self._bidirlm_core().embed_tokens(prompt_ids)
        input_embeddings = self.backbone.get_input_embeddings()
        if input_embeddings is None:
            raise RuntimeError("Backbone does not expose input embeddings")
        return input_embeddings(prompt_ids)

    def _forward_bidirlm(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Run BidirLM on custom embeddings while preserving padded batches.

        The official BidirLMModel is a native bidirectional encoder, but its
        public forward currently embeds ``input_ids`` internally and does not
        consume ``inputs_embeds``. This follows the model's own packed-sequence
        path using its pretrained layers, rotary embedding, and final norm.
        LoRA remains active because PEFT injects adapters into these same layers.
        """

        core = self._bidirlm_core()
        bos_token_id = getattr(core.config, "bos_token_id", None)
        if bos_token_id is None:
            raise ValueError("BidirLM config does not define bos_token_id")
        bos_ids = torch.full(
            (inputs_embeds.shape[0], 1),
            int(bos_token_id),
            dtype=torch.long,
            device=inputs_embeds.device,
        )
        bos_embeddings = core.embed_tokens(bos_ids)
        backbone_inputs = torch.cat((bos_embeddings, inputs_embeds), dim=1)
        bos_mask = torch.ones(
            attention_mask.shape[0],
            1,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        backbone_mask = torch.cat((bos_mask, attention_mask), dim=1)
        valid = backbone_mask.bool()
        lengths = valid.sum(dim=1)
        if torch.any(lengths == 0):
            raise ValueError("BidirLM received an empty sequence")

        packed_hidden = backbone_inputs[valid]
        cu_seqlens = torch.zeros(
            lengths.numel() + 1, dtype=torch.int32, device=backbone_inputs.device
        )
        cu_seqlens[1:] = torch.cumsum(lengths, dim=0).to(torch.int32)
        max_seqlen = int(lengths.max().item())

        # Reset RoPE positions for every item. Packed attention keeps examples
        # isolated, while relative positions remain batch-size invariant.
        sequence_positions = torch.arange(
            backbone_inputs.shape[1], device=backbone_inputs.device
        ).unsqueeze(0).expand(backbone_inputs.shape[0], -1)
        position_ids = sequence_positions[valid].unsqueeze(0)
        position_embeddings = core.rotary_emb(packed_hidden, position_ids)

        for encoder_layer in core.layers[: core.config.num_hidden_layers]:
            packed_hidden = encoder_layer(
                packed_hidden,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                output_attentions=False,
            )[0]
        packed_hidden = core.norm(packed_hidden)

        hidden_states = backbone_inputs.new_zeros(backbone_inputs.shape)
        hidden_states[valid] = packed_hidden
        # Keep BidirLM's pretrained BOS context but return only positions that
        # correspond one-to-one with the caller's prompt/audio embeddings.
        return hidden_states[:, 1:, :]

    def forward(
        self, audio_codes: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        if audio_codes.ndim != 3:
            raise ValueError(f"Expected [B, T, K], got {audio_codes.shape}")
        if audio_codes.shape[-1] != self.n_codebooks:
            raise ValueError(
                f"Expected {self.n_codebooks} codebooks, got {audio_codes.shape[-1]}"
            )
        batch_size, num_frames, _ = audio_codes.shape
        semantic_embeddings = self.audio_embeddings[0](audio_codes[..., 0])
        semantic_embeddings = self.semantic_norm(
            semantic_embeddings + self.semantic_type_embedding
        )
        acoustic_weights = torch.softmax(self.acoustic_fusion_logits, dim=0)
        acoustic_embeddings = (
            self.audio_embeddings[1](audio_codes[..., 1]) * acoustic_weights[0]
        )
        for index in range(2, self.n_codebooks):
            acoustic_embeddings = acoustic_embeddings + (
                self.audio_embeddings[index](audio_codes[..., index])
                * acoustic_weights[index - 1]
            )
        acoustic_embeddings = self.acoustic_norm(
            acoustic_embeddings + self.acoustic_type_embedding
        )
        query_embeddings = self.frame_query_embedding.view(1, 1, -1).expand(
            batch_size, num_frames, -1
        )

        # No semantic/acoustic pre-fusion: each frame contributes three distinct
        # sequence positions [semantic_t, acoustic_t, query_t].
        audio_sequence = torch.stack(
            (semantic_embeddings, acoustic_embeddings, query_embeddings), dim=2
        ).reshape(batch_size, 3 * num_frames, -1)
        audio_sequence = self.dropout(audio_sequence)

        prompt_ids = self.prompt_token_ids.unsqueeze(0).expand(batch_size, -1)
        prompt_embeddings = self._prompt_embeddings(prompt_ids)
        prompt_length = prompt_embeddings.shape[1]
        inputs_embeds = torch.cat((prompt_embeddings, audio_sequence), dim=1)
        max_positions = getattr(self.backbone.config, "max_position_embeddings", None)
        backbone_length = inputs_embeds.shape[1] + int(
            self.backbone_kind == "bidirlm"
        )
        if max_positions is not None and backbone_length > max_positions:
            raise ValueError(
                "Prompt + audio sequence is too long for the backbone: "
                f"{backbone_length} tokens > {max_positions}. "
                "Reduce --max-frames or shorten --prompt-text."
            )

        prompt_mask = torch.ones(
            batch_size,
            prompt_length,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        audio_mask = attention_mask.unsqueeze(-1).expand(-1, -1, 3).reshape(
            batch_size, 3 * num_frames
        )
        full_attention_mask = torch.cat((prompt_mask, audio_mask), dim=1)

        if self.backbone_kind == "bidirlm":
            last_hidden_state = self._forward_bidirlm(
                inputs_embeds, full_attention_mask
            )
        else:
            kwargs = {
                "inputs_embeds": inputs_embeds,
                "attention_mask": full_attention_mask,
            }
            if self.backbone_kind == "qwen3":
                kwargs["use_cache"] = False
            outputs = self.backbone(**kwargs)
            last_hidden_state = outputs.last_hidden_state

        # Query is the third token of every frame. The result remains aligned
        # one-to-one with the original 20 ms labels: [B, T, 2].
        query_positions = prompt_length + 2 + torch.arange(
            num_frames, device=audio_codes.device
        ) * 3
        query_hidden = last_hidden_state[:, query_positions, :]
        return self.classifier(self.dropout(query_hidden))


def resolve_precision(name: str, device: torch.device) -> torch.dtype:
    if name == "fp32" or device.type != "cuda":
        return torch.float32
    if name == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This CUDA device does not support bfloat16")
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def build_model(
    experiment: str,
    n_codebooks: int,
    codebook_size: int,
    dtype: torch.dtype,
    tuning: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    gradient_checkpointing: bool,
    prompt_text: str,
) -> tuple[AudioCodeFrameClassifier, dict[str, Any]]:
    spec = EXPERIMENTS[experiment]
    hub_kwargs = {
        key: spec[key]
        for key in ("revision", "trust_remote_code")
        if key in spec
    }
    config = AutoConfig.from_pretrained(spec["model_id"], **hub_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], **hub_kwargs)
    prompt_token_ids = tokenizer(
        prompt_text,
        add_special_tokens=True,
        return_attention_mask=False,
    )["input_ids"]
    if spec["backbone_kind"] == "qwen3":
        # Transformers' mask builder uses this flag to select causal versus
        # fully bidirectional attention while keeping identical Qwen weights.
        config.is_causal = bool(spec["is_causal"])

    backbone = AutoModel.from_pretrained(
        spec["model_id"],
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        **hub_kwargs,
    )
    # Text embeddings are used only for the fixed prompt. Keep the large text
    # embedding table frozen while training audio embeddings and adapters.
    input_embedding = (
        backbone.embed_tokens
        if spec["backbone_kind"] == "bidirlm"
        else backbone.get_input_embeddings()
    )
    if input_embedding is not None:
        input_embedding.requires_grad_(False)

    if tuning == "frozen":
        backbone.requires_grad_(False)
    elif tuning == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        peft_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules="all-linear",
            bias="none",
            # Standard LoRA baseline: advanced variants are intentionally off.
            use_dora=False,
            use_rslora=False,
            init_lora_weights=True,
        )
        backbone = get_peft_model(backbone, peft_config)
    elif tuning != "full":
        raise ValueError(f"Unknown tuning mode: {tuning}")

    if gradient_checkpointing and tuning != "frozen":
        backbone.gradient_checkpointing_enable()

    hidden_size = int(config.hidden_size)
    initializer_range = float(getattr(config, "initializer_range", 0.02))
    model = AudioCodeFrameClassifier(
        backbone=backbone,
        backbone_kind=spec["backbone_kind"],
        hidden_size=hidden_size,
        prompt_token_ids=prompt_token_ids,
        n_codebooks=n_codebooks,
        codebook_size=codebook_size,
        initializer_range=initializer_range,
    )
    metadata = {
        **spec,
        "experiment": experiment,
        "hidden_size": hidden_size,
        "n_codebooks": n_codebooks,
        "codebook_size": codebook_size,
        "input_scheme": "prompt_plus_per_frame_semantic_acoustic_query",
        "prompt_text": prompt_text,
        "prompt_tokens": len(prompt_token_ids),
        "tokens_per_audio_frame": 3,
        "tuning": tuning,
        "peft_variant": "standard_lora" if tuning == "lora" else None,
        "lora_target_modules": "all-linear" if tuning == "lora" else None,
        "use_dora": False,
        "use_rslora": False,
        "lora_initialization": "default_no_op",
    }
    return model, metadata


def count_labels(h5_path: Path, chunk_size: int = 1_000_000) -> np.ndarray:
    """Count labels without loading the whole split into memory."""

    counts = np.zeros(2, dtype=np.int64)
    with h5py.File(h5_path, "r") as h5:
        labels = h5["labels"]
        for start in range(0, len(labels), chunk_size):
            values = np.asarray(labels[start : start + chunk_size], dtype=np.int64)
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f"Unexpected label outside 0/1 in {h5_path}")
            counts += np.bincount(values, minlength=2)[:2]
    return counts


def make_class_weights(train_path: Path, mode: str, device: torch.device) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = count_labels(train_path)
    if np.any(counts == 0):
        raise ValueError(f"Cannot balance empty class: counts={counts.tolist()}")
    weights = counts.sum() / (2.0 * counts.astype(np.float64))
    print(
        f"frame counts: spoof(0)={counts[0]:,}, bonafide(1)={counts[1]:,}; "
        f"loss weights={weights.tolist()}"
    )
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_loader(
    dataset: SpeechTokenH5Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_frame_sequences,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        **batch,
        "codes": batch["codes"].to(device, non_blocking=True),
        "labels": batch["labels"].to(device, non_blocking=True),
        "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        "lengths": batch["lengths"].to(device, non_blocking=True),
    }


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


@torch.no_grad()
def evaluate(
    model: AudioCodeFrameClassifier,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    class_weights: torch.Tensor | None,
    description: str,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_frames = 0
    correct = 0
    spoof_tp = spoof_fp = spoof_fn = 0
    bona_tp = bona_fp = bona_fn = 0

    for batch in tqdm(loader, desc=description, unit="batch", leave=False):
        batch = move_batch(batch, device)
        with autocast_context(device, dtype):
            logits = model(batch["codes"], batch["attention_mask"])
        labels = batch["labels"]
        valid = labels != -100
        valid_count = int(valid.sum())
        loss_sum = F.cross_entropy(
            logits.float().reshape(-1, 2),
            labels.reshape(-1),
            weight=class_weights,
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(loss_sum)
        total_frames += valid_count

        predictions = logits.argmax(dim=-1)
        y = labels[valid]
        p = predictions[valid]
        correct += int((p == y).sum())
        spoof_tp += int(((p == 0) & (y == 0)).sum())
        spoof_fp += int(((p == 0) & (y == 1)).sum())
        spoof_fn += int(((p == 1) & (y == 0)).sum())
        bona_tp += int(((p == 1) & (y == 1)).sum())
        bona_fp += int(((p == 1) & (y == 0)).sum())
        bona_fn += int(((p == 0) & (y == 1)).sum())

    spoof_precision = safe_div(spoof_tp, spoof_tp + spoof_fp)
    spoof_recall = safe_div(spoof_tp, spoof_tp + spoof_fn)
    spoof_f1 = safe_div(2 * spoof_precision * spoof_recall, spoof_precision + spoof_recall)
    bona_precision = safe_div(bona_tp, bona_tp + bona_fp)
    bona_recall = safe_div(bona_tp, bona_tp + bona_fn)
    bona_f1 = safe_div(2 * bona_precision * bona_recall, bona_precision + bona_recall)
    return {
        "loss": safe_div(total_loss, total_frames),
        "accuracy": safe_div(correct, total_frames),
        "spoof_precision": spoof_precision,
        "spoof_recall": spoof_recall,
        "spoof_f1": spoof_f1,
        "bonafide_f1": bona_f1,
        "macro_f1": (spoof_f1 + bona_f1) / 2,
        "frames": float(total_frames),
    }


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Save task modules plus the selected frozen/LoRA/full trainable weights."""

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in trainable
    }


def save_best(
    path: Path,
    model: nn.Module,
    metadata: dict[str, Any],
    metrics: dict[str, float],
    epoch: int,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "metadata": metadata,
            "metrics": metrics,
            "trainable_state_dict": trainable_state_dict(model),
        },
        path,
    )


def load_best(path: Path, model: nn.Module) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(
        checkpoint["trainable_state_dict"], strict=False
    )
    # Missing frozen base-model weights are expected; unexpected saved keys are not.
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys}")
    return checkpoint


def format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"loss={metrics['loss']:.5f} acc={metrics['accuracy']:.4f} "
        f"spoof_P={metrics['spoof_precision']:.4f} "
        f"spoof_R={metrics['spoof_recall']:.4f} "
        f"spoof_F1={metrics['spoof_f1']:.4f} "
        f"macro_F1={metrics['macro_f1']:.4f}"
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_adamw_parameter_groups(
    model: AudioCodeFrameClassifier,
    backbone_lr: float,
    task_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Use separate LRs and exclude bias/LayerNorm-style vectors from decay."""

    backbone_parameter_ids = {id(parameter) for parameter in model.backbone.parameters()}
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
        # Matrix weights (LoRA A/B, embeddings, classifier) receive decay;
        # bias, LayerNorm scales, and learned 1-D fusion/query vectors do not.
        use_decay = parameter.ndim >= 2 and not name.endswith(".bias")
        buckets[(scope, use_decay)].append(parameter)

    parameter_groups = []
    for (scope, use_decay), parameters in buckets.items():
        if not parameters:
            continue
        parameter_groups.append(
            {
                "params": parameters,
                "lr": backbone_lr if scope == "backbone" else task_lr,
                "weight_decay": weight_decay if use_decay else 0.0,
            }
        )
    return parameter_groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one of four controlled PartialSpoof experiments."
    )
    parser.add_argument("--experiment", required=True, choices=tuple(EXPERIMENTS))
    parser.add_argument("--data-dir", type=path_argument, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=path_argument, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--tuning", choices=("lora", "full", "frozen"), default="lora")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--class-weights", choices=("auto", "none"), default="auto")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--prompt-text", default=DEFAULT_PROMPT)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--dev-limit", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "grad_accum_steps", "lora_r", "lora_alpha"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.backbone_lr is not None and args.backbone_lr <= 0:
        parser.error("--backbone-lr must be positive")
    if args.head_lr <= 0:
        parser.error("--head-lr must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be non-negative")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dtype = resolve_precision(args.precision, device)

    split_paths = {
        split: args.data_dir / f"{split}_{MODEL_FILE_SUFFIX}"
        for split in ("train", "dev", "eval")
    }
    train_dataset = SpeechTokenH5Dataset(split_paths["train"], args.train_limit)
    dev_dataset = SpeechTokenH5Dataset(split_paths["dev"], args.dev_limit)
    eval_dataset = None
    if not args.skip_eval:
        eval_dataset = SpeechTokenH5Dataset(split_paths["eval"], args.eval_limit)
    if (
        train_dataset.n_codebooks != dev_dataset.n_codebooks
        or train_dataset.codebook_size != dev_dataset.codebook_size
    ):
        raise ValueError("Train/dev codebook metadata do not match")

    train_loader = make_loader(
        train_dataset, args.batch_size, True, args.num_workers, args.seed
    )
    dev_loader = make_loader(
        dev_dataset, args.batch_size, False, args.num_workers, args.seed
    )
    eval_loader = (
        make_loader(eval_dataset, args.batch_size, False, args.num_workers, args.seed)
        if eval_dataset is not None
        else None
    )

    model, metadata = build_model(
        experiment=args.experiment,
        n_codebooks=train_dataset.n_codebooks,
        codebook_size=train_dataset.codebook_size,
        dtype=dtype,
        tuning=args.tuning,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        prompt_text=args.prompt_text,
    )
    model = model.to(device=device, dtype=dtype)
    metadata.update(
        {
            "precision": str(dtype),
            "seed": args.seed,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
        }
    )

    default_backbone_lr = 1e-4 if args.tuning == "lora" else 2e-5
    backbone_lr = (
        args.backbone_lr if args.backbone_lr is not None else default_backbone_lr
    )
    parameter_groups = make_adamw_parameter_groups(
        model=model,
        backbone_lr=backbone_lr,
        task_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(parameter_groups)

    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_updates = updates_per_epoch * args.epochs
    warmup_steps = round(total_updates * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_updates
    )
    class_weights = make_class_weights(
        split_paths["train"], args.class_weights, device
    )
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    run_dir = args.output_dir / args.experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "config.json"
    metadata_path.write_text(
        json.dumps({**vars(args), **metadata}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    log_path = run_dir / "metrics.jsonl"
    best_path = run_dir / "best.pt"

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(
        f"experiment={args.experiment} model={metadata['model_id']} "
        f"causal={metadata['is_causal']} device={device} dtype={dtype}"
    )
    print(
        f"trainable={trainable_count:,}/{total_count:,} "
        f"({100 * trainable_count / total_count:.2f}%)"
    )
    print(
        f"train={len(train_dataset):,} dev={len(dev_dataset):,} "
        f"eval={len(eval_dataset) if eval_dataset is not None else 0:,}"
    )

    best_macro_f1 = -1.0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_frames = 0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", unit="batch")

        for step, batch in enumerate(progress, start=1):
            batch = move_batch(batch, device)
            group_start = ((step - 1) // args.grad_accum_steps) * args.grad_accum_steps
            group_size = min(
                args.grad_accum_steps, len(train_loader) - group_start
            )
            with autocast_context(device, dtype):
                logits = model(batch["codes"], batch["attention_mask"])
                loss = F.cross_entropy(
                    logits.float().reshape(-1, 2),
                    batch["labels"].reshape(-1),
                    weight=class_weights,
                    ignore_index=-100,
                )
                backward_loss = loss / group_size

            scaler.scale(backward_loss).backward()
            valid_frames = int((batch["labels"] != -100).sum())
            epoch_loss += float(loss.detach()) * valid_frames
            epoch_frames += valid_frames

            do_update = (
                step % args.grad_accum_steps == 0 or step == len(train_loader)
            )
            if do_update:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        dev_metrics = evaluate(
            model, dev_loader, device, dtype, class_weights, "validate dev"
        )
        record = {
            "epoch": epoch,
            "train_loss": safe_div(epoch_loss, epoch_frames),
            **{f"dev_{key}": value for key, value in dev_metrics.items()},
        }
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + os.linesep)
        print(
            f"epoch={epoch} train_loss={record['train_loss']:.5f} "
            f"dev {format_metrics(dev_metrics)}"
        )

        if dev_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = dev_metrics["macro_f1"]
            save_best(best_path, model, metadata, dev_metrics, epoch)
            print(f"saved best checkpoint: {best_path}")

    checkpoint = load_best(best_path, model)
    print(
        f"best epoch={checkpoint['epoch']} dev "
        f"{format_metrics(checkpoint['metrics'])}"
    )
    if eval_loader is not None:
        eval_metrics = evaluate(
            model, eval_loader, device, dtype, class_weights, "evaluate eval"
        )
        (run_dir / "eval_metrics.json").write_text(
            json.dumps(eval_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"eval {format_metrics(eval_metrics)}")


if __name__ == "__main__":
    main()
