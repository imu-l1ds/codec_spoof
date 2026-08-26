from __future__ import annotations

from typing import Any

import torch

from ..constants import EXPERIMENTS
from .frame_classifier import AudioCodeFrameClassifier


def resolve_backbone_dtype(name: str) -> torch.dtype:
    if name == "auto":
        return (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float32
        )
    values = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if name not in values:
        raise ValueError(f"Unknown backbone dtype: {name}")
    return values[name]


def build_model(
    experiment: str,
    n_codebooks: int,
    codebook_size: int,
    backbone_dtype: str,
    tuning: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    gradient_checkpointing: bool,
    prompt_text: str,
    dropout: float,
) -> tuple[AudioCodeFrameClassifier, dict[str, Any]]:
    """Build the original controlled LLM experiment without changing its inputs."""

    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    spec = EXPERIMENTS[experiment]
    hub_kwargs = {
        key: spec[key]
        for key in ("revision", "trust_remote_code")
        if key in spec
    }
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    config = AutoConfig.from_pretrained(spec["model_id"], **hub_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], **hub_kwargs)
    prompt_token_ids = tokenizer(
        prompt_text,
        add_special_tokens=True,
        return_attention_mask=False,
    )["input_ids"]
    if spec["backbone_kind"] == "qwen3":
        config.is_causal = bool(spec["is_causal"])

    dtype = resolve_backbone_dtype(backbone_dtype)
    backbone = AutoModel.from_pretrained(
        spec["model_id"],
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        **hub_kwargs,
    )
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
        dropout=dropout,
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
        "backbone_dtype": str(dtype),
    }
    return model, metadata
