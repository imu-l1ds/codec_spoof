from __future__ import annotations

import pickle

import numpy as np
import pytest

from codec_spoof.data import (
    PartialSpoofDataModule,
    SpeechTokenH5Dataset,
    collate_frame_sequences,
    count_labels,
    inspect_h5,
)


def test_h5_contract_and_negative_index(h5_root) -> None:
    path = h5_root / "train_speechtokenizer_hubert_avg.h5"
    metadata = inspect_h5(path)
    assert (metadata.n_codebooks, metadata.codebook_size) == (8, 32)
    assert np.array_equal(count_labels(path), np.asarray([7, 7]))
    dataset = SpeechTokenH5Dataset(path)
    assert dataset[-1]["utterance_id"] == "train-3"
    with pytest.raises(IndexError):
        _ = dataset[len(dataset)]
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored[0]["codes"].shape == (4, 8)


def test_collate_and_datamodule_stages(h5_root) -> None:
    dataset = SpeechTokenH5Dataset(
        h5_root / "train_speechtokenizer_hubert_avg.h5"
    )
    batch = collate_frame_sequences([dataset[0], dataset[1]])
    assert batch["codes"].shape == (2, 4, 8)
    assert batch["labels"][1, 2:].eq(-100).all()
    assert not batch["attention_mask"][1, 2:].any()

    data_module = PartialSpoofDataModule(
        h5_root,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )
    data_module.prepare_data()
    data_module.setup(None)
    assert next(iter(data_module.train_dataloader()))["codes"].shape[-1] == 8
    assert next(iter(data_module.val_dataloader()))["codes"].shape[-1] == 8
    assert next(iter(data_module.test_dataloader()))["codes"].shape[-1] == 8
    assert next(iter(data_module.predict_dataloader()))["codes"].shape[-1] == 8
