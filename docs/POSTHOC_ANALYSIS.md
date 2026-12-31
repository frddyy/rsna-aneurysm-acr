# Post hoc statistical analyses (v1.1.0)

The post hoc workflow evaluates archived predictions from the original (v1.0.0) experiment with its original split, rules, temperatures, and operating points. It adds patient-clustered uncertainty estimates and an internal restricted-subset analysis. The primary contrast remains raw volumetric Transformer ACR minus tuned global for aneurysm presence. The anatomical endpoint counts series–label decisions across 13 locations. Positive FP differences favor the global rule at matched sensitivity.

## Execute a public synthetic example

Use Python 3.12.14 and NumPy 2.3.5 (CPU versions used for validation). Install the analysis requirements into an isolated environment. From the repository checkout:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r scripts/posthoc/requirements.txt
.venv/bin/python -EBs -m unittest discover -s scripts/posthoc -v
.venv/bin/python -EBs scripts/posthoc/run.py synthetic --output-dir /tmp/rsna-posthoc-demo
```

Choose a new or empty output directory. The example generates synthetic identifiers, labels, and scores in memory. It exercises the analysis flow without accessing historical data or running the original notebook. The numbers from this mode have no interpretation for the manuscript cohort.

## Replay with authorized historical inputs

Collect the following exact files in a private directory outside this checkout. The release contains the frozen protocol, development cohort fingerprint, and historical aggregate reference tables required for checks.

| File | Required content |
| --- | --- |
| `train.csv` | Original Kaggle training release with `SeriesInstanceUID`, `PatientAge`, `PatientSex`, `Modality`, and the 14 binary label columns in `configs/test_protocol_lock.json`. |
| `split_manifest.csv` | Historical `SeriesInstanceUID`, `partition` (`development`, `calibration`, or `test`), `patient_key`, and historical fold assignment. |
| `development_manifest_final.csv` | Post-QC development membership keyed by `SeriesInstanceUID`. |
| `calibration_cohort_lock.json`, `test_cohort_lock.json` | Original JSON locks with identity and `included` mappings keyed by series UID with modality. |
| `calibration_predictions.npz`, `heldout_predictions.npz` | `uids`, `modalities`, `model_names`, `folds`, `labels`, `logits`, `probabilities`. Float32 prediction tensors have series × architecture × fold × label axes, with calibration shape 649 × 2 × 5 × 14 and held-out shape 651 × 2 × 5 × 14. |
| `calibration_inference_report.json`, `heldout_inference_report.json` | Completed full-mode historical reports with identity, configuration, checkpoints, axes, shape, dtype, TF32 setting and SHA-256 bindings to the NPZ and cohort lock. |
| `dataset.csv` | Authorized MIRA v2 linkage with `SeriesInstanceUID`, `PatientGroupID`, and `StudyGroupID`. The MIRA labels are not used as historical ground truth. |

Use the authorized MIRA release and confirm identity against your local provenance records. The scripts validate linkage coverage and the original split, locked report metadata, tensor axes, and file fingerprints where established. They do not authenticate a replacement MIRA snapshot; matching an older release must be established separately. Raw data downloads do not provide private predictions, membership files, reports or locks. See [Data access](DATA_ACCESS.md).

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -EBs \
  scripts/posthoc/run.py historical \
  --input-dir /path/to/authorized-historical-inputs \
  --output-dir /path/to/private-posthoc-outputs
```

The historical output directory must be outside the checkout and empty at startup. Treat locally generated aggregates as research outputs subject to the applicable terms. Review the directory manually before sharing anything.

## Methods and output mapping

- **Locked decisions.** The five fold logits are averaged in float64, then transformed by sigmoid with the archived temperature for the relevant condition. ACR uses its archived per-label cutoffs from the clipped calibration-score mean plus alpha times sample standard deviation; the global comparator uses the archived endpoint threshold. Both original floors are checked for identical held-out decisions. The perturbation audit replays secondary candidates on archived calibration scores and checks equivalence of held-out calls. It does not replace a threshold.
- **Cohorts.** Join post-QC development, calibration, and test membership with MIRA by series UID. The restricted subset excludes test series with either a patient or a study group observed in post-QC development or calibration. Incomplete prior linkage limits that definition. This sensitivity analysis does not establish patient independence.
- **Pairing and intervals.** Draw 2,000 samples of patient groups with replacement, including all observations of each drawn group. Every compared rule and score uses the same weights within a cohort and modality. Use NumPy PCG64 with seed 42 restarted for each cohort/stratum and 2.5th/97.5th percentiles of the paired replicate distribution. A minimum of 1,900 finite replicates is required. Quantiles are linear, matching the frozen analysis. For the anatomical macro result, each replicate must have all required label metrics defined. No undefined draws are imputed.
- **Matching.** Check at least five positive and five negative decisions. Observed sensitivities must each be within 0.02 of 0.80 and within 0.02 of each other. Matched FP differences use all finite draws with the original series denominator recomputed per draw. Every overall ACR-versus-global pair in the restricted subset shown in Table X is unmatched. This statement concerns the Table X comparisons; modality-stratified and scaling contrasts have separate status fields.
- **Uncertainty and score diagnostics.** AUROC and AP use rank-based calculations with tied scores handled jointly. Brier and ECE are evaluated label-wise, with 15 equal-width ECE bins. Anatomy macro summaries weight the 13 labels equally. Wilson specificity intervals, exact conditional McNemar and paired DeLong are documented as nominal reconstructions. They neither adjust for repeated patients nor establish the original software used for those procedures. Eight nominal limits for historical scaling differences were not reproduced at manuscript precision in the baseline audit; Table XI reports the post hoc clustered intervals.

| Output | Purpose |
| --- | --- |
| `table_x.csv` | Eight overall operating-point rows for Table X. Full matched contrasts and restricted-subset sensitivity/FP per rule. |
| `table_xi.csv` | Ten paired score contrasts for Table XI, including finite-replicate counts. |
| `operating_points.csv`, `paired_comparisons.csv`, `cohort_support.csv`, `score_diagnostics.csv` | Aggregate estimates, support, matching status, discordance counts, and CI eligibility. |
| `threshold_candidate_audit.csv`, `cohort_metadata.json`, `brier_rounding.csv`, `nominal_delong.json` | Historical-only threshold and precision checks, cohort summaries, and nominal AUROC reconstruction. |
| `run.json` | Execution mode, CPU versions, bootstrap settings, linkage counts, and report-check flags. |

Published aggregates eligible for redistribution are identified in [the availability record](../results/posthoc/README.md). The public package alone cannot independently reconstruct either manuscript table. It supports synthetic execution and a historical replay by someone with the original authorized inputs.
