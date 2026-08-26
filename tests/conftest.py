from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest


def write_fixture(path: Path, split: str) -> None:
    lengths = np.asarray([4, 2, 5, 3], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    frames = int(offsets[-1])
    codes = np.arange(8 * frames, dtype=np.int64).reshape(8, frames) % 32
    labels = np.arange(frames, dtype=np.uint8) % 2
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            {
                "complete": True,
                "split": split,
                "n_q": 8,
                "codebook_size": 32,
            }
        )
        handle.create_dataset("codes", data=codes)
        handle.create_dataset("labels", data=labels)
        handle.create_dataset("offsets", data=offsets)
        handle.create_dataset(
            "utt_ids",
            data=np.asarray([f"{split}-{index}" for index in range(4)], dtype="S16"),
        )
        handle.create_dataset("num_audio_samples", data=lengths * 320)
        handle.create_dataset("sample_rates", data=np.full(4, 16_000))


@pytest.fixture
def h5_root(tmp_path: Path) -> Path:
    for split in ("train", "dev", "eval"):
        write_fixture(tmp_path / f"{split}_speechtokenizer_hubert_avg.h5", split)
    return tmp_path
