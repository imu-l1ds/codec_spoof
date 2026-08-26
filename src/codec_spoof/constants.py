from __future__ import annotations

from typing import Any

MODEL_FILE_SUFFIX = "speechtokenizer_hubert_avg.h5"

EXPERIMENTS: dict[str, dict[str, Any]] = {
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
