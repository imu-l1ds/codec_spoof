from __future__ import annotations

import argparse
from pathlib import Path

from codec_spoof.data import inspect_h5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    contracts = set()
    for split in ("train", "dev", "eval"):
        metadata = inspect_h5(
            args.data_dir / f"{split}_speechtokenizer_hubert_avg.h5"
        )
        contracts.add((metadata.n_codebooks, metadata.codebook_size))
        print(metadata)
    if len(contracts) != 1:
        raise ValueError(f"Split codebook metadata do not match: {sorted(contracts)}")


if __name__ == "__main__":
    main()
