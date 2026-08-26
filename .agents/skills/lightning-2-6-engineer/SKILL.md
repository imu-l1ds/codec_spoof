---
name: lightning-2-6-engineer
description: Build, refactor, or review PyTorch Lightning projects that target Lightning 2.6.5, including LightningModule, DataModule, LightningCLI, metrics, checkpoints, distributed execution, and verification. Do not use for generic PyTorch code that does not use Lightning.
---

# Lightning 2.6.5 Engineer

Target observable correctness on Lightning 2.6.5. Treat repository behavior, data schemas, and user requirements as the product contract; treat Lightning's public API as the framework contract.

## Start with the contract

1. Read repository instructions, manifests, configs, entry points, tests, and representative data metadata before editing.
2. Confirm the installed and locked Lightning versions. Keep `lightning==2.6.5` unless the user requests another version.
3. Write down tensor shapes, label meanings, padding rules, split semantics, monitored metric names, and checkpoint/prediction behavior. Do not infer these repeatedly while coding.
4. Read [references/lightning-2.6.5-contract.md](references/lightning-2.6.5-contract.md) before changing framework code. Read [references/verification.md](references/verification.md) before planning tests.

## Choose the integration deliberately

- Use direct `Trainer` construction for a small script, notebook, or an application with an existing configuration layer.
- Use `LightningCLI` for a configuration-driven experiment suite or when model, data, Trainer, optimizer, and scheduler must be reproducibly overridable. It is optional, not a requirement of Lightning.
- Do not combine Hydra and LightningCLI as competing object factories. Preserve an existing configuration system unless the user asked to migrate it.

## Implement by responsibility

- Keep task-independent tensor computation in ordinary `torch.nn.Module` classes.
- Keep losses, step hooks, metrics, optimization, and prediction semantics in `LightningModule`.
- Keep downloads/index creation in `prepare_data`; never assign process-local runtime state there.
- Create datasets in idempotent, stage-aware `setup(stage)`. Implement every dataloader promised by commands or documentation.
- Make file/database handles lazy and worker-local. Do not pickle open HDF5, LMDB, database, or network handles into DataLoader workers.
- Let Lightning move nested tensor batches to devices. Never add routine `.cuda()` or hard-coded `.to("cuda")` calls.
- Use TorchMetrics objects as module attributes. Log them directly and let their own distributed synchronization run; do not add `sync_dist=True` to Metric-object logging.
- Log callback and scheduler monitor metrics with the exact same name, `on_epoch=True`, on every applicable rank.
- Use only documented public APIs. Do not depend on CLI members such as `_run_subcommand`, `_prepare_subcommand_kwargs`, `_subcommand_method_arguments`, or `config_init`.
- Keep training free of unrelated mutations such as automatic Git commits, file deletion, or shell commands.

## Verify before declaring completion

Run the bundled audit first:

```bash
python .agents/skills/lightning-2-6-engineer/scripts/audit_lightning_project.py . --target-version 2.6.5
```

Then run the repository's formatter/linter, unit tests, CLI config parsing, CPU `fast_dev_run`, checkpoint reload, and prediction smoke test as applicable. Exercise representative real metadata without rewriting source datasets. Report skipped GPU/DDP tests explicitly; a CPU smoke test does not prove distributed correctness.

Do not promise "bug-free" code. Finish only when the relevant verification matrix has concrete passing evidence and remaining environment-specific risks are named.
