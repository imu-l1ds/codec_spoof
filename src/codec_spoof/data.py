from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .constants import MODEL_FILE_SUFFIX


@dataclass(frozen=True)
class H5Metadata:
    path: Path
    split: str
    utterances: int
    frames: int
    n_codebooks: int
    codebook_size: int


def inspect_h5(path: str | Path) -> H5Metadata:
    """Validate the packed SpeechTokenizer schema without loading all codes."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    required = {
        "codes",
        "labels",
        "offsets",
        "utt_ids",
        "num_audio_samples",
        "sample_rates",
    }
    with h5py.File(path, "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            raise RuntimeError(f"Incomplete extraction file: {path}")
        missing = required.difference(handle.keys())
        if missing:
            raise KeyError(f"{path}: missing datasets {sorted(missing)}")
        codes = handle["codes"]
        labels = handle["labels"]
        offsets = np.asarray(handle["offsets"], dtype=np.int64)
        utterances = len(handle["utt_ids"])
        n_codebooks = int(handle.attrs["n_q"])
        codebook_size = int(handle.attrs["codebook_size"])
        if codes.ndim != 2 or labels.ndim != 1 or offsets.ndim != 1:
            raise ValueError(
                f"Invalid dimensions in {path}: codes={codes.shape}, "
                f"labels={labels.shape}, offsets={offsets.shape}"
            )
        if codes.shape != (n_codebooks, len(labels)):
            raise ValueError(
                f"codes shape {codes.shape} does not match n_q={n_codebooks} "
                f"and {len(labels)} labels in {path}"
            )
        if len(offsets) != utterances + 1:
            raise ValueError(f"offset count does not match utterances in {path}")
        if offsets[0] != 0 or offsets[-1] != len(labels) or np.any(np.diff(offsets) <= 0):
            raise ValueError(f"offsets do not delimit non-empty utterances in {path}")
        return H5Metadata(
            path=path,
            split=str(handle.attrs.get("split", path.name.split("_")[0])),
            utterances=utterances,
            frames=len(labels),
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
        )


def count_labels(path: str | Path, chunk_size: int = 1_000_000) -> np.ndarray:
    """Count binary frame labels without loading a whole split into memory."""

    counts = np.zeros(2, dtype=np.int64)
    with h5py.File(Path(path).expanduser().resolve(), "r") as handle:
        labels = handle["labels"]
        for start in range(0, len(labels), chunk_size):
            values = np.asarray(labels[start : start + chunk_size], dtype=np.int64)
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f"Unexpected label outside 0/1 in {path}")
            counts += np.bincount(values, minlength=2)[:2]
    return counts


class SpeechTokenH5Dataset(Dataset[dict[str, Any]]):
    """Lazy, process-safe reader for one packed HDF5 split."""

    def __init__(self, path: str | Path, limit: int | None = None) -> None:
        self.path = Path(path).expanduser().resolve()
        self.metadata = inspect_h5(self.path)
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive or None")
        self.length = min(self.metadata.utterances, limit) if limit is not None else self.metadata.utterances
        self._handle: h5py.File | None = None
        self._pid: int | None = None

    def __len__(self) -> int:
        return self.length

    def _file(self) -> h5py.File:
        pid = os.getpid()
        if self._handle is None or self._pid != pid:
            self.close()
            self._handle = h5py.File(self.path, "r", swmr=True)
            self._pid = pid
        return self._handle

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        handle = self._file()
        left, right = (int(value) for value in handle["offsets"][index : index + 2])
        codes = np.asarray(handle["codes"][:, left:right], dtype=np.int64).T.copy()
        labels = np.asarray(handle["labels"][left:right], dtype=np.int64)
        if len(codes) != len(labels):
            raise ValueError(
                f"index={index}: code frames={len(codes)}, label frames={len(labels)}"
            )
        return {
            "codes": torch.from_numpy(codes),
            "labels": torch.from_numpy(labels),
            "utterance_id": handle["utt_ids"][index].decode("utf-8"),
            "length": len(labels),
        }

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._pid = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_pid"] = None
        return state

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


def collate_frame_sequences(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad full utterances only within a batch."""

    if not batch:
        raise ValueError("Cannot collate an empty batch")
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


class PartialSpoofDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str | Path,
        batch_size: int = 1,
        num_workers: int = 0,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        train_limit: int | None = None,
        dev_limit: int | None = None,
        eval_limit: int | None = None,
        test_split: Literal["train", "dev", "eval"] = "eval",
    ) -> None:
        super().__init__()
        if batch_size <= 0 or num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers must be non-negative")
        self.save_hyperparameters()
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.train_dataset: SpeechTokenH5Dataset | None = None
        self.val_dataset: SpeechTokenH5Dataset | None = None
        self.test_dataset: SpeechTokenH5Dataset | None = None
        self.predict_dataset: SpeechTokenH5Dataset | None = None

    def split_path(self, split: Literal["train", "dev", "eval"]) -> Path:
        return self.data_dir / f"{split}_{MODEL_FILE_SUFFIX}"

    def prepare_data(self) -> None:
        metadata = [inspect_h5(self.split_path(split)) for split in ("train", "dev", "eval")]
        contracts = {(item.n_codebooks, item.codebook_size) for item in metadata}
        if len(contracts) != 1:
            raise ValueError(f"Split codebook metadata do not match: {sorted(contracts)}")

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self.train_dataset = self.train_dataset or SpeechTokenH5Dataset(
                self.split_path("train"), self.hparams.train_limit
            )
            self.val_dataset = self.val_dataset or SpeechTokenH5Dataset(
                self.split_path("dev"), self.hparams.dev_limit
            )
        if stage in (None, "validate"):
            self.val_dataset = self.val_dataset or SpeechTokenH5Dataset(
                self.split_path("dev"), self.hparams.dev_limit
            )
        if stage in (None, "test"):
            test_split = self.hparams.test_split
            test_limit = {
                "train": self.hparams.train_limit,
                "dev": self.hparams.dev_limit,
                "eval": self.hparams.eval_limit,
            }[test_split]
            self.test_dataset = self.test_dataset or SpeechTokenH5Dataset(
                self.split_path(test_split), test_limit
            )
        if stage in (None, "predict"):
            self.predict_dataset = self.predict_dataset or SpeechTokenH5Dataset(
                self.split_path("eval"), self.hparams.eval_limit
            )

    def train_label_counts(self) -> np.ndarray:
        return count_labels(self.split_path("train"))

    def train_metadata(self) -> H5Metadata:
        return inspect_h5(self.split_path("train"))

    def _loader(self, dataset: SpeechTokenH5Dataset, *, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            collate_fn=collate_frame_sequences,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=bool(
                self.hparams.persistent_workers and self.hparams.num_workers > 0
            ),
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("setup('fit') must run before train_dataloader")
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("setup('fit' or 'validate') must run before val_dataloader")
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("setup('test') must run before test_dataloader")
        return self._loader(self.test_dataset, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        if self.predict_dataset is None:
            raise RuntimeError("setup('predict') must run before predict_dataloader")
        return self._loader(self.predict_dataset, shuffle=False)
