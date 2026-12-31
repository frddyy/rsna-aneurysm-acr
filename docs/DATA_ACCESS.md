# Data access and cohort construction

## Sources

| Source | Role |
|---|---|
| [RSNA Intracranial Aneurysm Detection Challenge (2025)](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection) | Original DICOM imaging and reference annotations |
| [RSNA MIRA dataset release](https://mira.rsna.org/dataset/7) | Anonymized linkage metadata for the later patient/study overlap audit |

Obtain access directly through the providers and comply with their applicable agreements, including any restrictions on redistribution and use. The repository is not a substitute for registration or authorization. No assertion is made here that a particular data or weight redistribution is permitted.

The analysis unit is the imaging series. The 14 reference labels consist of aneurysm presence and 13 anatomical locations. The historical partition policy used available observed identifiers with seed 42, a nominal 70/15/15 outer split and five development folds. The later MIRA linkage audit established that this policy did not ensure patient independence.

The original training, calibration, testing and XAI inputs are from Kaggle. MIRA is a separate post hoc audit source. The [v1.1.0 availability record](../results/posthoc/README.md) specifies the access decision for its linkage inputs and independently computed aggregates.

## Cohort sizes

| Partition | Initial | Included after QC | Excluded |
|---|---:|---:|---:|
| Development | 3044 | 3034 | 10 |
| Calibration | 652 | 649 | 3 |
| Internal test | 652 | 651 | 1 |
| Total | 4348 | 4334 | 14 |

Use `../reproducibility/cohort_summary.json` and `../results/cohort/` for aggregate counts. The original split and eligibility manifests are not distributed here. Exact reconstruction requires access to the original records or an independently verified regeneration with matching fingerprints. A new partition or different QC decisions cannot be described as the original experiment.

## Privacy and ethics

The manuscript describes retrospective secondary analysis of de-identified data, with no new recruitment or intervention. Linkage was used to assess overlap, not to establish patient identities. Research was non-commercial. This documentation does not assert a separate institutional ethics approval or exemption for the secondary study. Raw imaging, individual identifiers, reference coordinates and individual model outputs are excluded from the repository package. Review the governing access terms and institutional requirements before further use or release.
