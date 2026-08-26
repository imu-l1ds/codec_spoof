from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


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
        if n_codebooks < 2:
            raise ValueError("Hierarchical fusion requires at least two codebooks")
        self.backbone = backbone
        self.backbone_kind = backbone_kind
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.audio_embeddings = nn.ModuleList(
            [nn.Embedding(codebook_size, hidden_size) for _ in range(n_codebooks)]
        )
        # RVQ-1 remains semantic. Only RVQ-2:K compete in acoustic fusion.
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
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the pinned BidirLM implementation on custom packed embeddings."""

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
            lengths.numel() + 1,
            dtype=torch.int32,
            device=backbone_inputs.device,
        )
        cu_seqlens[1:] = torch.cumsum(lengths, dim=0).to(torch.int32)
        max_seqlen = int(lengths.max().item())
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
        return hidden_states[:, 1:, :]

    def forward(
        self,
        audio_codes: torch.Tensor,
        attention_mask: torch.Tensor,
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

        # Preserve three independent positions per 20 ms frame.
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
                "Use a backbone with a longer context or shorten the prompt."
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

        query_positions = prompt_length + 2 + torch.arange(
            num_frames, device=audio_codes.device
        ) * 3
        query_hidden = last_hidden_state[:, query_positions, :]
        return self.classifier(self.dropout(query_hidden))
