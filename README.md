# Adaptive Versus Tuned Global Decision Thresholds for Multilabel Intracranial Aneurysm Classification in Volumetric Neuroimaging

Research code and aggregate experimental artifacts for experiment `rsna-acr-001`.

**Authors:** Mochamad Ferdy Fauzan and Yudi Widhiyasana, Department of Informatics Engineering, Politeknik Negeri Bandung.

## Overview

This study evaluates Adaptive Confidence-aware Refinement (ACR), a dispersion-based post hoc thresholding heuristic, against a tuned global threshold using a compact volumetric Transformer and a 3D CNN. For each label, ACR clips the calibration-score mean plus a shared adjustment parameter multiplied by the sample standard deviation. Both decision rules are evaluated with and without scalar temperature scaling. The task comprises aneurysm presence and 13 anatomical labels; it is not lesion detection or segmentation.

The initial cohort contained 4,348 imaging series; after quality control, 3,034 development, 649 calibration and 651 internal test series remained. Checkpoint selection used five development folds. Thresholds and temperatures were fitted on calibration data, with a sensitivity target of 80% and a two-percentage-point matching tolerance.

## Main findings

| Endpoint | Model | Score condition | ACR minus tuned global FP per series (nominal 95% CI) |
|---|---|---|---|
| Presence | Transformer | Raw | +0.006 (0.002 to 0.012) |
| Presence | Transformer | Temperature-scaled | +0.003 (0.000 to 0.008) |
| Presence | 3D CNN | Raw / temperature-scaled | Identical FP counts within each condition |
| Anatomical | Transformer | Raw | +0.194 (0.080 to 0.309) |
| Anatomical | Transformer | Temperature-scaled | +0.152 (0.038 to 0.264) |
| Anatomical | 3D CNN | Raw / temperature-scaled | Sensitivity matching failed; no matched comparison |

Positive differences indicate more false positives under ACR. Anatomical false positives count series–label decisions, not lesions. ACR did not reduce false positives in matched comparisons. This supports retaining a tuned global comparator, not a universal claim about adaptive thresholds.

**Important limitation:** the separate post hoc RSNA MIRA linkage audit identified patient overlap across experimental partitions. Patient independence was not established. The nominal bootstrap intervals are series-level and do not adjust for patient clustering. Findings are exploratory internal comparisons, not independent clinical validation. The historical linkage inputs are withheld. The post hoc workflow and output-availability decisions are described below.

## Repository layout

```text
configs/           Frozen test protocol
checkpoints/       Selected checkpoint metadata (not model weights)
reproducibility/   Cohort summaries, historical locks and source hashes
results/cohort/    Aggregate cohort information
results/frozen/    Main operating points and paired comparisons
results/secondary/ Secondary diagnostics and threshold comparisons
results/training/  Epoch metrics and selected-fold summaries
results/xai/       Aggregate exploratory attribution summary
scripts/           Training-metric reconstruction and integrity utilities
docs/              Reproduction, data access, artifacts and limitations
```

## Post hoc analysis artifacts (v1.1.0)

The original findings above are reproduced from the v1.0.0 release and use nominal uncertainty estimates. The supplementary workflow adds paired patient-clustered analysis and a restricted-subset evaluation without changing the original models or results. [Run the synthetic example or replay with authorized inputs](docs/POSTHOC_ANALYSIS.md). [See the access decision for Tables X and XI](results/posthoc/README.md).

## Getting started

The aggregate CSV and JSON files can be inspected without a GPU or access to medical images. Start with `results/frozen/overall_operating_points.csv` and `results/frozen/paired_comparisons.csv`. The historical notebook is omitted from the v1.1.0 release tree because its archived copy contains record-linkable selectors. Exact reproduction requires additional authorized inputs not distributed here.

- [Reproduction guide](docs/REPRODUCTION.md)
- [Data access](docs/DATA_ACCESS.md)
- [Artifact inventory and provenance](docs/ARTIFACTS.md)
- [Limitations](docs/LIMITATIONS.md)

## Availability and intended use

Imaging data and reference annotations: [RSNA 2025 challenge on Kaggle](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection). Linkage metadata: [RSNA MIRA](https://mira.rsna.org/dataset/7). Access is subject to the respective terms. This repository is intended for non-commercial academic research; it is not a clinical decision system. No raw imaging, individual predictions, individual partition manifests or model weights are supplied in this package. No independent end-to-end reproduction is claimed. Source availability alone does not grant a license to third-party materials.

## Citation

Please cite the repository using `CITATION.cff`. The associated manuscript is not represented as a published article. Publication identifiers should be added only once assigned.

## License

The original research source code is licensed under the MIT License.
See [LICENSE](LICENSE) for details.

This license does not apply to the RSNA datasets, third-party materials,
trained model weights, or research data artifacts. Access to and use of
the underlying datasets remain subject to their respective terms.
