# Lightning 2.6.5 contract

Lightning 2.6.5 is the target. Its published patch change concerns Fabric cloud checkpoint uploads, so the stable 2.6 public API documentation remains the behavioral baseline. Pin 2.6.5 and inspect the installed build when code is version-sensitive.

Primary sources:

- https://github.com/Lightning-AI/pytorch-lightning/releases/tag/2.6.5
- https://lightning.ai/docs/pytorch/stable/common/trainer.html
- https://lightning.ai/docs/pytorch/stable/common/lightning_module.html
- https://lightning.ai/docs/pytorch/stable/data/datamodule.html
- https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.cli.LightningCLI.html
- https://lightning.ai/docs/pytorch/stable/cli/lightning_cli_advanced.html
- https://lightning.ai/docs/pytorch/stable/extensions/logging.html
- https://lightning.ai/docs/pytorch/stable/common/checkpointing_basic.html
- https://lightning.ai/docs/torchmetrics/stable/pages/lightning.html

## Public surface

Use `lightning.pytorch` imports and documented hooks. A leading underscore is private unless documented otherwise. Removed hooks `training_epoch_end`, `validation_epoch_end`, and `test_epoch_end` must not be regenerated; use `on_*_epoch_end` and metric state.

`LightningModule` owns steps, losses, metrics, prediction, and `configure_optimizers` unless LightningCLI intentionally injects the optimizer. `training_step` must return a loss for automatic optimization. A plateau scheduler must name an epoch-logged monitor.

## Data lifecycle

`prepare_data()` is for one-process download or durable preprocessing and must not assign runtime state. `setup(stage)` runs on every process and creates datasets.

| stage | datasets required |
|---|---|
| `fit` | train and validation |
| `validate` | validation |
| `test` | test |
| `predict` | prediction |
| `None` | all supported stages |

Keep setup idempotent. Leave `use_distributed_sampler=True` unless a custom sampler is distributed-aware. For HDF5/LMDB/database data, retain paths and lightweight indices; open handles lazily per worker and remove them during pickling.

## Logging and metrics

Attach TorchMetrics objects to the module. Metric objects synchronize their own state; `sync_dist`, `sync_dist_group`, and `reduce_fx` on `self.log` do not define their reduction. Weight variable-length tensor losses explicitly. Callback and scheduler monitors must exactly match an epoch metric and must not be rank-zero-only.

## CLI and Trainer

LightningCLI is optional. Prefer constructor options, `add_arguments_to_parser`, `link_arguments`, lifecycle hooks, and `SaveConfigCallback.save_config`; avoid private dispatch/config internals. Verify config instantiation, resolved-config saving, optimizer attachment, and all advertised subcommands.

- Prefer `accelerator: auto`, `devices: auto`, `strategy: auto` in checked-in defaults.
- Use `precision: 32-true` as the portable baseline; validate mixed precision on target hardware.
- Use `deterministic: warn` or `true` when reproducibility matters and seed workers.
- Bound training with epochs, steps, or time.
- Save `last` plus monitored best checkpoints and resume through `ckpt_path`.
- Test the best checkpoint with `trainer.test(ckpt_path="best")`, not private CLI dispatch.
- Treat `fast_dev_run` as wiring validation, not a convergence test.

## Distributed and prediction

All ranks must follow the same collective/logging path. Avoid manual device transfers. DDP evaluation samplers can duplicate examples; use one device for exact publication metrics when inputs are uneven.

Prediction must have a prediction dataloader and an explicit output contract. Include lengths or masks for padded sequences. Use `BasePredictionWriter` instead of accumulating very large outputs.
