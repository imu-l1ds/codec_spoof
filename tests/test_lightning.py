from __future__ import annotations

import lightning.pytorch as pl

from codec_spoof.data import PartialSpoofDataModule
from codec_spoof.module import PartialSpoofModule

from .test_model import make_fake_model


def test_lightning_fit_test_predict_and_filtered_checkpoint(
    h5_root,
    monkeypatch,
) -> None:
    def fake_build_model(**kwargs):
        model = make_fake_model()
        model.backbone.requires_grad_(False)
        return model, {
            "experiment": kwargs["experiment"],
            "model_id": "local/fake",
            "n_codebooks": 8,
            "codebook_size": 32,
        }

    monkeypatch.setattr("codec_spoof.module.build_model", fake_build_model)
    model = PartialSpoofModule(
        experiment="qwen3_causal",
        n_codebooks=8,
        codebook_size=32,
        backbone_dtype="fp32",
        tuning="frozen",
        gradient_checkpointing=False,
    )
    data_module = PartialSpoofDataModule(
        h5_root,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        max_epochs=1,
        accumulate_grad_batches=2,
        limit_train_batches=2,
        limit_val_batches=2,
        limit_test_batches=2,
        limit_predict_batches=2,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, datamodule=data_module)
    trainer.test(model, datamodule=data_module)
    predictions = trainer.predict(model, datamodule=data_module)
    assert len(predictions) == 2
    assert predictions[0]["spoof_probability"].shape[:2] == (2, 4)

    checkpoint = {"state_dict": model.state_dict()}
    model.on_save_checkpoint(checkpoint)
    assert checkpoint["codec_spoof"]["filtered_state_dict"] is True
    assert "loss_class_weights" in checkpoint["state_dict"]
    assert not any(
        name.startswith("model.backbone")
        for name in checkpoint["state_dict"]
    )
