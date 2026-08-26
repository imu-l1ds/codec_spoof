from __future__ import annotations

from collections.abc import Sequence

from lightning.pytorch.cli import LightningCLI

from .data import PartialSpoofDataModule
from .module import PartialSpoofModule


def main(args: Sequence[str] | None = None) -> None:
    LightningCLI(
        PartialSpoofModule,
        PartialSpoofDataModule,
        args=args,
        auto_configure_optimizers=False,
        save_config_kwargs={
            "config_filename": "resolved-config.yaml",
            "overwrite": False,
        },
    )


if __name__ == "__main__":
    main()
