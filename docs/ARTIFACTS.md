# Artifact inventory and provenance

Paths below are relative to the repository root. This inventory describes the repository package.

| Path | Contents |
|---|---|
| `notebooks/rsna-aneurysm-detection-acr-experiment.ipynb` | Sanitized historical notebook; outputs cleared; path/publication adjustments |
| `configs/test_protocol_lock.json` | Historical frozen test evaluation protocol |
| `checkpoints/selected_checkpoints.json` | Metadata for ten selected checkpoints |
| `reproducibility/split_lock.json` | Historical split record based on originally available identifiers |
| `reproducibility/development_cohort_lock.json` | Historical development eligibility lock |
| `reproducibility/cohort_summary.json` | Aggregate initial and retained cohort counts |
| `reproducibility/source_artifact_hashes.json` | Original source artifact fingerprints, not a release-file checksum manifest |
| `results/cohort/` | `split_label_support.csv`, `split_sizes.csv` |
| `results/frozen/` | `overall_operating_points.csv`, `stratified_operating_points.csv`, `paired_comparisons.csv`, `acr_paired_comparisons.svg` |
| `results/secondary/` | `frozen_confusion_diagnostics.csv`, `score_diagnostics.csv`, `secondary_thresholds.csv`, `secondary_comparisons.csv` |
| `results/training/` | `development_epoch_metrics.csv`, `development_loss_summary.csv`, `selected_fold_metrics.csv` |
| `results/xai/xai_summary.json` | Aggregate selected-case attribution findings and provenance |
| `scripts/export_training_metrics.py` | Reconstruction of training summaries from historical archives |

## Selected checkpoints

| Model | Selected epochs (folds 1–5) |
|---|---|
| Volumetric Transformer | 1, 1, 3, 3, 3 |
| Volumetric CNN | 1, 3, 2, 1, 1 |

Ten private checkpoint files (14.41 MiB total) passed size and SHA-256 verification against their metadata during preparation. They remain outside the intended public package by design. Integrity verification does not establish that a file is safe to deserialize or legally redistributable.

## Notebook provenance

- Original SHA-256: `d94b1ae16920ed39195abd2f1efbb588f86c400a96138b0102ec41b8b9b0531b`
- Sanitized SHA-256: `dfde351dabc4462815bb7463e3d98895f5f8aa640584b4cd5e4946f485ad21a1`

The original is retained privately. The sanitized copy is not byte-identical to the original. The public copy preserves historical workflow structure but requires path and runtime configuration; it has not passed an independent end-to-end run. Two case-specific selectors are externalized into private environment variables; the historical notebook is retained privately.

## Training and XAI provenance

The 30 training-metric records combine 28 original epoch reports and two archived CSV fallback records, marked in the `source` column. Loss summaries use sample standard deviations across folds. No new training was performed for this export.

XAI summary covers 11 selected series (4 TP, 4 FP, 3 FN); seven reference-positive series have nine valid reference points. Median nearest-reference distance is 91.33 mm (range 32.56–118.40 mm). This is selected-case exploratory analysis; individual images, coordinates, logits and case records are not included.

## Integrity and release boundaries

Source hashes identify historical inputs, even where those inputs are withheld. A final release manifest must separately hash actual distributed files. The original split lock is not rewritten to conceal the later patient overlap finding; consult [Limitations](LIMITATIONS.md). The separate MIRA linkage audit artifacts are withheld. Staging, source archives, raw DICOM, processed volumes and checkpoint binaries are excluded from the intended release. The release manifest records the distributed files; it does not grant redistribution rights.
