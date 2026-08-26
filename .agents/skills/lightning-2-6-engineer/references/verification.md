# Verification matrix

Select relevant rows; do not substitute source-text assertions for behavior.

| layer | minimum evidence |
|---|---|
| syntax/static | AST compile, formatter/linter, bundled audit |
| data schema | shapes, dtypes, ranges, offsets, split identity, invalid-input failure |
| Dataset | first/last item, variable lengths, worker-safe reopen, pickle round-trip |
| collate | padding, masks, lengths, label ignore index |
| model | output shape, finite forward/backward, padded labels excluded |
| Lightning | metric names, weighted loss, optimizer/scheduler contract |
| DataModule | every stage, zero workers, and a worker when supported |
| CLI/config | checked-in config instantiation and override |
| integration | CPU fast-dev fit plus relevant validate/test/predict paths |
| recovery | checkpoint save/load and resume when recovery changed |
| scale | GPU precision and DDP/FSDP only when available/relevant |

Typical commands:

```bash
python .agents/skills/lightning-2-6-engineer/scripts/audit_lightning_project.py .
ruff check .
pytest
python -m package.cli fit --config configs/train.yaml --trainer.fast_dev_run=2 --trainer.accelerator=cpu --trainer.devices=1 --data.num_workers=0
```

Use temporary fixtures for unit tests. Real-data smoke tests read source data without rewriting it. Report skipped checks and why.
