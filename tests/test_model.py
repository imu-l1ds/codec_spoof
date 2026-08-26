from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from codec_spoof.models import AudioCodeFrameClassifier


class FakeBackbone(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=512)
        self.embedding = nn.Embedding(64, hidden_size)
        self.projection = nn.Linear(hidden_size, hidden_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(self, inputs_embeds, attention_mask, **kwargs):
        mask = attention_mask.unsqueeze(-1).to(inputs_embeds.dtype)
        contextual = (inputs_embeds * mask).cumsum(dim=1)
        return SimpleNamespace(last_hidden_state=self.projection(contextual))


def make_fake_model() -> AudioCodeFrameClassifier:
    return AudioCodeFrameClassifier(
        backbone=FakeBackbone(),
        backbone_kind="qwen3",
        hidden_size=16,
        prompt_token_ids=[1, 2, 3],
        n_codebooks=8,
        codebook_size=32,
        dropout=0.0,
    )


def test_original_three_token_frame_model_uses_all_codebooks() -> None:
    model = make_fake_model()
    codes = torch.randint(0, 32, (2, 5, 8))
    mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )
    logits = model(codes, mask)
    assert logits.shape == (2, 5, 2)
    logits.sum().backward()
    for embedding in model.audio_embeddings:
        assert embedding.weight.grad is not None
        assert embedding.weight.grad.abs().sum() > 0
    assert model.acoustic_fusion_logits.grad is not None
