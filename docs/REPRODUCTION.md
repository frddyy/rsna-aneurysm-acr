# Reproduction guide

## Scope

There are two distinct activities: inspecting archived aggregate results and reconstructing the historical experiment. The former is possible with the repository alone; the latter is conditional on authorized source data, historical artifacts and runtime configuration. The notebook has been sanitized and has not been independently executed end to end after sanitization.

## 1. Inspect archived results (CPU only)

From the repository root, use a CSV viewer or Python standard library. For example:

```bash
python - <<'PY'
import csv, json
from pathlib import Path
print(json.loads(Path('reproducibility/cohort_summary.json').read_text())['total'])
with open('results/frozen/paired_comparisons.csv', newline='') as f:
    rows = list(csv.DictReader(f))
print('Paired comparison rows:', len(rows))
print('Columns:', list(rows[0]))
PY
```

Expected cohort totals: 4,348 initial, 4,334 included, 14 excluded. Read endpoint, model, score condition and sensitivity-matching fields before interpreting comparisons. These commands inspect existing outputs; they do not recompute metrics from predictions.

## 2. Prepare the historical environment

The historical notebook was designed around Kaggle sessions and mounted datasets. It is omitted from the v1.1.0 release tree because its archived copy contains record-linkable selectors. The instructions in this section describe the historical workflow for an authorized local copy. Obtain authorized challenge data and the required historical inputs (see [Data access](DATA_ACCESS.md)). GPU training and inference were performed with a Tesla T4; CPU-only artifact inspection is independent of this. Use the notebook environment checks (Section 02) and record package versions and accelerator details. See `../requirements.txt` and `../reproducibility/environment.json` for dependency guidance and historical versions; these are not a complete environment lock.

Before executing any code, inspect Section 01 (cell index 3, zero-based). Replace placeholder mount paths with your actual authorized inputs, including `SPLIT_MANIFEST_PATH`; it is checked during setup. `DATASET_ROOT_OVERRIDE` may be set when the data are not found automatically. `STAGE`, `RUN_KIND` and `MODEL_ROLE` are historical run controls, not a single complete experiment configuration. Several settings are defined in later cells. Do not interpret the initial pilot defaults or `None` placeholders as the final experiment settings.

Review the production cache roots (cell 50), cohort lock path (63), training resume settings (67–68), checkpoint and calibration mounts (70, 72, 76), test cache and inference settings (86, 90, 92, 94), and secondary input discovery (96). Paths containing `YOUR_KAGGLE_USERNAME` refer to historical datasets; changing the username does not make their contents available. Historical fingerprinted working directories in cells 84 and 94 must also correspond to the actual outputs. Do not bypass checksum or cohort-lock checks to make paths work.

Keep upload and publication operations disabled. Cells 59 and 111 were disabled in the sanitized version; other backup cells retain optional upload branches. Do not select those branches or supply credentials unless you separately intend and are authorized to publish. Do not use Run All: the notebook contains pilots, recovery, benchmarking, training and verification cells from different sessions.

For the two historical case-specific cells, set `RSNA_PRIVATE_CTA_RECOVERY_HASH` (cell 57) and `RSNA_PRIVATE_XAI_CTA_CASE_ID` (cell 104) only from authorized historical records. The identifiers are not distributed. These cells fail explicitly when the required selector is absent; do not substitute arbitrary cases and claim exact replication.

## 3. Historical execution sequence

| Notebook sections | Purpose |
|---|---|
| 00–05 | Protocol, run configuration, environment, persistence and grouped split |
| 06–14E | DICOM loader, preprocessing, cache, model definitions, pilots and recovery |
| 15–17 | Locked development cohort, fold training and checkpoint selection |
| Checkpoint publication / calibration cache sections | Recover selected weights and prepare calibration inputs; publication is optional |
| 18–19 | Calibration inference, ACR/global threshold fitting and temperature scaling |
| 20 | Freeze evaluation protocol, prepare held-out cache, inference and frozen evaluation |
| 20A | Secondary score diagnostics and threshold comparators |
| 21–21C | Exploratory XAI and reference-point audit |
| 22 | Paper artifact export and reproducibility audit |

Preserve the original split, QC eligibility, model configurations and calibration/test separation. The original grouping was based on available challenge identifiers, not verified patient identities. A new patient-disjoint experiment would be a different study. The frozen protocol in `../configs/test_protocol_lock.json` is a historical reference, not a guarantee that it can be applied to newly trained weights. Do not retune on the test partition. If reconstructed inputs or weights differ, record a new run and do not claim exact replication.

## 4. Reconstruct training metrics (conditional)

The supplied script uses Python standard library and requires the original private epoch and paper artifact archives. If authorized copies are available:

```bash
python scripts/export_training_metrics.py \
  /path/to/fold_full_epoch.zip \
  '/path/to/RSNA-Paper-Artifacts (1).zip' \
  --output /tmp/rsna-training-reconstructed
```

Expected outputs: 30 epoch rows, 10 selected-fold rows, six model–epoch aggregate loss rows (excluding headers). The script checks checkpoint hashes and uses archived CSV metrics for two missing original epoch reports. Compare outputs with `results/training/`; do not overwrite the archived results before verification.

## 5. Remaining prerequisites and validation

Exact inference requires the ten original selected checkpoint files and matching input/cache and cohort records. Recomputing threshold comparisons requires original calibration and held-out scores (or equivalent verified inference), reference labels and the frozen protocol. Individual prediction files, split manifests, cache packages and weights are not included. A hash is a fingerprint, not a replacement for an unavailable file. The separate MIRA audit is outside this package and requires authorized linkage metadata and original assignments. Any missing prerequisite must be reported rather than silently substituted.

## Post hoc analyses (v1.1.0)

See the [post hoc replay guide](POSTHOC_ANALYSIS.md) for the synthetic and authorized historical workflows. The original experiment and its nominal intervals remain documented above. Historical replay recomputes only analyses on saved predictions, with no model execution or refitting. For this release, verify the versioned manifest using `python scripts/posthoc/verify_manifest.py` in the release tree. The original manifest and its verifier apply to v1.0.0.
