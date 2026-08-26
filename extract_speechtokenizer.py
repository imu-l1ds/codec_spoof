"""PartialSpoof dataset and SpeechTokenizer codebook extraction.

The raw waveform is never temporally cropped or padded. Extraction is performed
one utterance at a time, and variable-length code/label sequences are packed into
HDF5 with offsets rather than padded to a common length.

Install dependencies (use the PyTorch build appropriate for your machine):
    pip install numpy soundfile h5py tqdm huggingface_hub speechtokenizer torchaudio

Example:
    python extract_speechtokenizer.py \
        --root /data/PartialSpoof/database \
        --output-dir /data/PartialSpoof/database/speechtokenizer_codes \
        --splits train dev eval --device cuda

Output HDF5 layout for each split:
    codes:             int16 [8, total_frames]  (all RVQ codebooks)
    labels:            uint8 [total_frames]
    offsets:           int64 [num_utterances + 1]
    utt_ids:           byte strings [num_utterances]
    num_audio_samples: int64 [num_utterances]
    sample_rates:      int32 [num_utterances]

For item i, its variable-length data are:
    codes[:, offsets[i]:offsets[i + 1]]
    labels[offsets[i]:offsets[i + 1]]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

DEFAULT_ROOT = Path("data/PartialSpoof/database")
MODEL_REPO = "OpenMOSS-Team/SpeechTokenizer"
MODEL_SUBDIR = "speechtokenizer_hubert_avg"
LABEL_RESOLUTION_SECONDS = 0.02


def path_argument(value: str) -> Path:
    """Parse CLI paths consistently on Linux, macOS, and Windows."""

    return Path(value).expanduser()


class PartialSpoofDataset(Dataset):
    """Read one unpadded PartialSpoof waveform and its 20 ms labels.

    Args:
        root: Directory containing train/dev/eval and segment_labels.
        split: One of train, dev, or eval.
        target_sample_rate: Resample the complete waveform to this rate. Set to
            None to preserve the source rate. Resampling never crops or pads.
        strict_files: Raise if a manifest item has no WAV or label. When False,
            missing entries are reported and skipped. PartialSpoof's eval.lst in
            the inspected copy has two dangling entries, so False is practical.
        limit: Optional number of valid items, useful for a smoke test.

    Each returned dictionary contains waveform [1, samples], labels [frames],
    utterance_id, audio_path, sample_rate, and source_sample_rate.
    """

    VALID_SPLITS = ("train", "dev", "eval")

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "dev",
        target_sample_rate: int | None = 16_000,
        strict_files: bool = False,
        limit: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.target_sample_rate = target_sample_rate

        if split not in self.VALID_SPLITS:
            raise ValueError(f"split must be one of {self.VALID_SPLITS}, got {split!r}")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive or None")

        manifest_path = self.root / split / f"{split}.lst"
        audio_dir = self.root / split / "con_wav"
        label_path = (
            self.root / "segment_labels" / f"{split}_seglab_0.02.npy"
        )
        for path in (manifest_path, audio_dir, label_path):
            if not path.exists():
                raise FileNotFoundError(path)

        manifest_ids = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if len(manifest_ids) != len(set(manifest_ids)):
            raise ValueError(f"Duplicate utterance IDs found in {manifest_path}")

        # This file is an object scalar containing a defaultdict. Only load label
        # files from a trusted source because allow_pickle=True executes pickle.
        raw_labels = np.load(label_path, allow_pickle=True).item()
        if not isinstance(raw_labels, dict):
            raise TypeError(f"Expected a label dictionary in {label_path}")

        missing_audio = [
            uid for uid in manifest_ids if not (audio_dir / f"{uid}.wav").is_file()
        ]
        missing_labels = [uid for uid in manifest_ids if uid not in raw_labels]
        missing = set(missing_audio) | set(missing_labels)
        if missing:
            message = (
                f"{split}: skipping {len(missing)} manifest entries; "
                f"missing WAV={missing_audio[:10]}, missing label={missing_labels[:10]}"
            )
            if strict_files:
                raise FileNotFoundError(message)
            warnings.warn(message, stacklevel=2)

        valid_ids = [uid for uid in manifest_ids if uid not in missing]
        if limit is not None:
            valid_ids = valid_ids[:limit]

        self.utterance_ids = valid_ids
        self.audio_paths = [audio_dir / f"{uid}.wav" for uid in valid_ids]

        # Convert the original large Unicode arrays to compact integer arrays.
        self._labels: list[np.ndarray] = []
        for uid in valid_ids:
            label = np.asarray(raw_labels[uid], dtype=np.uint8)
            if label.ndim != 1:
                raise ValueError(f"{uid}: expected 1-D labels, got {label.shape}")
            self._labels.append(label)
        del raw_labels

    def __len__(self) -> int:
        return len(self.utterance_ids)

    @property
    def label_lengths(self) -> np.ndarray:
        return np.fromiter(
            (len(label) for label in self._labels),
            dtype=np.int64,
            count=len(self._labels),
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        uid = self.utterance_ids[index]
        audio_path = self.audio_paths[index]

        # soundfile is used instead of torchaudio.load so this also works with
        # recent torchaudio versions that require the optional torchcodec package.
        audio, source_sr = sf.read(
            audio_path, dtype="float32", always_2d=True
        )  # [samples, channels]
        waveform = torch.from_numpy(np.ascontiguousarray(audio.T))  # [C, samples]
        if waveform.shape[0] != 1:
            raise ValueError(
                f"{audio_path}: SpeechTokenizer expects mono audio, "
                f"but found {waveform.shape[0]} channels"
            )

        sample_rate = int(source_sr)
        if self.target_sample_rate is not None and sample_rate != self.target_sample_rate:
            # Resample the entire signal; there is still no crop or padding.
            from torchaudio.functional import resample

            waveform = resample(waveform, sample_rate, self.target_sample_rate)
            sample_rate = self.target_sample_rate

        return {
            "waveform": waveform,
            "labels": torch.from_numpy(self._labels[index].astype(np.int64)),
            "utterance_id": uid,
            "audio_path": str(audio_path),
            "sample_rate": sample_rate,
            "source_sample_rate": int(source_sr),
        }


def no_pad_collate(batch: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep variable-length examples as a list; never stack/pad waveforms."""

    return list(batch)


class PartialSpoofTokenDataset(Dataset):
    """Read unpadded SpeechTokenizer codes and labels from an extracted HDF5."""

    def __init__(self, h5_path: str | Path) -> None:
        self.h5_path = Path(h5_path)
        self._h5: h5py.File | None = None
        with h5py.File(self.h5_path, "r") as h5:
            if not bool(h5.attrs.get("complete", False)):
                raise RuntimeError(f"Extraction is incomplete: {self.h5_path}")
            self._length = len(h5["utt_ids"])

    def __len__(self) -> int:
        return self._length

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getitem__(self, index: int) -> dict[str, Any]:
        h5 = self._file()
        start, end = (int(x) for x in h5["offsets"][index : index + 2])
        uid = h5["utt_ids"][index].decode("utf-8")
        return {
            "codes": torch.from_numpy(
                h5["codes"][:, start:end].astype(np.int64, copy=False)
            ),
            "labels": torch.from_numpy(
                h5["labels"][start:end].astype(np.int64, copy=False)
            ),
            "utterance_id": uid,
            "num_audio_samples": int(h5["num_audio_samples"][index]),
            "sample_rate": int(h5["sample_rates"][index]),
        }

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __del__(self) -> None:
        self.close()


def resolve_model_files(
    config_path: str | Path | None,
    checkpoint_path: str | Path | None,
    cache_dir: str | Path | None,
    revision: str,
) -> tuple[Path, Path]:
    """Use explicit files or download both official files from Hugging Face."""

    if (config_path is None) != (checkpoint_path is None):
        raise ValueError("Pass both --config-path and --checkpoint-path, or neither")
    if config_path is not None and checkpoint_path is not None:
        config = Path(config_path)
        checkpoint = Path(checkpoint_path)
        if not config.is_file():
            raise FileNotFoundError(config)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return config, checkpoint

    from huggingface_hub import hf_hub_download

    common = {
        "repo_id": MODEL_REPO,
        "revision": revision,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
    }
    config = Path(
        hf_hub_download(filename=f"{MODEL_SUBDIR}/config.json", **common)
    )
    checkpoint = Path(
        hf_hub_download(filename=f"{MODEL_SUBDIR}/SpeechTokenizer.pt", **common)
    )
    return config, checkpoint


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return device


def load_speech_tokenizer(
    config_path: Path, checkpoint_path: Path, device: torch.device
) -> torch.nn.Module:
    from speechtokenizer import SpeechTokenizer

    model = SpeechTokenizer.load_from_checkpoint(
        str(config_path), str(checkpoint_path)
    )
    model.eval()
    model.requires_grad_(False)
    return model.to(device)


def dataset_signature(dataset: PartialSpoofDataset) -> str:
    digest = hashlib.sha256()
    for uid, length in zip(
        dataset.utterance_ids, dataset.label_lengths, strict=True
    ):
        digest.update(f"{uid}\t{int(length)}\n".encode())
    return digest.hexdigest()


def _compression_args(name: str) -> dict[str, Any]:
    if name == "none":
        return {}
    if name == "gzip":
        return {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    return {"compression": "lzf", "shuffle": True}


def create_store(
    output_path: Path,
    dataset: PartialSpoofDataset,
    config: dict[str, Any],
    model_revision: str,
    compression: str,
) -> h5py.File:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lengths = dataset.label_lengths
    offsets = np.empty(len(dataset) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    total_frames = int(offsets[-1])
    if total_frames == 0:
        raise ValueError(f"No label frames in split {dataset.split}")

    n_q = int(config["n_q"])
    codebook_size = int(config["codebook_size"])
    code_dtype = (
        np.int16 if codebook_size <= np.iinfo(np.int16).max else np.int32
    )

    h5 = h5py.File(output_path, "w")
    h5.attrs.update(
        {
            "format_version": 1,
            "complete": False,
            "completed_items": 0,
            "split": dataset.split,
            "dataset_signature": dataset_signature(dataset),
            "model_repo": MODEL_REPO,
            "model_subdir": MODEL_SUBDIR,
            "model_revision": model_revision,
            "sample_rate": int(config["sample_rate"]),
            "label_resolution_seconds": LABEL_RESOLUTION_SECONDS,
            "n_q": n_q,
            "codebook_size": codebook_size,
        }
    )

    code_chunk_frames = min(8192, total_frames)
    vector_chunk_frames = min(65536, total_frames)
    kwargs = _compression_args(compression)
    h5.create_dataset(
        "codes",
        shape=(n_q, total_frames),
        dtype=code_dtype,
        chunks=(n_q, code_chunk_frames),
        **kwargs,
    )
    h5.create_dataset(
        "labels",
        data=np.concatenate(dataset._labels),
        dtype=np.uint8,
        chunks=(vector_chunk_frames,),
        **kwargs,
    )
    h5.create_dataset("offsets", data=offsets)
    max_id_bytes = max(len(uid.encode("utf-8")) for uid in dataset.utterance_ids)
    h5.create_dataset(
        "utt_ids",
        data=np.asarray(
            [uid.encode("utf-8") for uid in dataset.utterance_ids],
            dtype=f"S{max_id_bytes}",
        ),
    )
    h5.create_dataset("num_audio_samples", shape=(len(dataset),), dtype=np.int64)
    h5.create_dataset("sample_rates", shape=(len(dataset),), dtype=np.int32)
    h5.flush()
    return h5


def open_or_create_store(
    output_path: Path,
    dataset: PartialSpoofDataset,
    config: dict[str, Any],
    model_revision: str,
    compression: str,
    overwrite: bool,
) -> tuple[h5py.File, int]:
    if output_path.exists() and overwrite:
        output_path.unlink()

    if not output_path.exists():
        return (
            create_store(
                output_path, dataset, config, model_revision, compression
            ),
            0,
        )

    h5 = h5py.File(output_path, "r+")
    expected_signature = dataset_signature(dataset)
    if h5.attrs.get("dataset_signature") != expected_signature:
        h5.close()
        raise RuntimeError(
            f"Existing output does not match this dataset: {output_path}. "
            "Use --overwrite to replace it."
        )
    return h5, int(h5.attrs.get("completed_items", 0))


def extract_split(
    root: Path,
    split: str,
    output_dir: Path,
    model: torch.nn.Module,
    config: dict[str, Any],
    device: torch.device,
    model_revision: str,
    compression: str,
    strict_files: bool,
    overwrite: bool,
    limit: int | None,
    flush_every: int,
) -> Path:
    dataset = PartialSpoofDataset(
        root=root,
        split=split,
        target_sample_rate=int(config["sample_rate"]),
        strict_files=strict_files,
        limit=limit,
    )
    output_path = output_dir / f"{split}_{MODEL_SUBDIR}.h5"
    h5, start_index = open_or_create_store(
        output_path=output_path,
        dataset=dataset,
        config=config,
        model_revision=model_revision,
        compression=compression,
        overwrite=overwrite,
    )
    try:
        if bool(h5.attrs.get("complete", False)):
            print(f"{split}: already complete, skipping {output_path}")
            return output_path

        n_q = int(h5.attrs["n_q"])
        codebook_size = int(h5.attrs["codebook_size"])
        offsets = h5["offsets"]
        iterator = range(start_index, len(dataset))
        progress = tqdm(
            iterator,
            total=len(dataset),
            initial=start_index,
            desc=f"extract {split}",
            unit="utt",
        )

        with torch.inference_mode():
            for index in progress:
                sample = dataset[index]
                waveform = sample["waveform"].unsqueeze(0).to(
                    device, non_blocking=True
                )  # [1, 1, samples]
                codes = model.encode(waveform)  # official shape: [n_q, B, frames]
                if not isinstance(codes, torch.Tensor) or codes.ndim != 3:
                    raise TypeError(
                        f"model.encode returned {type(codes)} with shape "
                        f"{getattr(codes, 'shape', None)}, expected a 3-D Tensor"
                    )
                if codes.shape[0] != n_q or codes.shape[1] != 1:
                    raise ValueError(
                        f"{sample['utterance_id']}: unexpected code shape {codes.shape}; "
                        f"expected [{n_q}, 1, frames]"
                    )

                codes = codes[:, 0].detach().to("cpu")
                label_frames = sample["labels"].numel()
                if codes.shape[-1] != label_frames:
                    # Deliberately do not crop or pad: a mismatch indicates a
                    # model/label cadence problem that must be fixed explicitly.
                    raise ValueError(
                        f"{sample['utterance_id']}: token frames={codes.shape[-1]} "
                        f"but label frames={label_frames}; no crop/pad was applied"
                    )
                if codes.numel() and (
                    int(codes.min()) < 0 or int(codes.max()) >= codebook_size
                ):
                    raise ValueError(
                        f"{sample['utterance_id']}: token ID outside "
                        f"[0, {codebook_size - 1}]"
                    )

                left, right = int(offsets[index]), int(offsets[index + 1])
                h5["codes"][:, left:right] = codes.numpy()
                h5["num_audio_samples"][index] = sample["waveform"].shape[-1]
                h5["sample_rates"][index] = sample["sample_rate"]

                completed = index + 1
                if completed % flush_every == 0:
                    h5.attrs["completed_items"] = completed
                    h5.flush()

        h5.attrs["completed_items"] = len(dataset)
        h5.attrs["complete"] = True
        h5.flush()
        print(f"{split}: wrote {len(dataset)} utterances to {output_path}")
        return output_path
    finally:
        h5.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract all SpeechTokenizer RVQ codebooks for PartialSpoof."
    )
    parser.add_argument("--root", type=path_argument, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=path_argument, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=PartialSpoofDataset.VALID_SPLITS,
        default=list(PartialSpoofDataset.VALID_SPLITS),
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--config-path", type=path_argument, default=None)
    parser.add_argument("--checkpoint-path", type=path_argument, default=None)
    parser.add_argument("--cache-dir", type=path_argument, default=None)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument(
        "--compression", choices=("none", "lzf", "gzip"), default="lzf"
    )
    parser.add_argument("--strict-files", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=100)
    args = parser.parse_args()
    if args.flush_every <= 0:
        parser.error("--flush-every must be positive")
    return args


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or (args.root / "speechtokenizer_codes")
    device = choose_device(args.device)
    config_path, checkpoint_path = resolve_model_files(
        args.config_path,
        args.checkpoint_path,
        args.cache_dir,
        args.model_revision,
    )
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    model = load_speech_tokenizer(config_path, checkpoint_path, device)
    print(
        f"device={device}, sample_rate={config['sample_rate']}, "
        f"n_q={config['n_q']}, codebook_size={config['codebook_size']}"
    )

    for split in args.splits:
        extract_split(
            root=args.root,
            split=split,
            output_dir=output_dir,
            model=model,
            config=config,
            device=device,
            model_revision=args.model_revision,
            compression=args.compression,
            strict_files=args.strict_files,
            overwrite=args.overwrite,
            limit=args.limit,
            flush_every=args.flush_every,
        )
        gc.collect()  # release the large per-split pickled label dictionary


if __name__ == "__main__":
    main()
