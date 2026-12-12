# Limitations and interpretation

## Internal comparisons and patient overlap

The original grouping used available challenge identifiers. The subsequent MIRA linkage audit identified patient and study overlap across experimental partitions. The audit artifacts are withheld from this repository. The historical lock's observed overlap assessment reflects the original identifiers, not the later MIRA findings.

The paired bootstrap intervals are nominal series-level intervals conditional on the fitted models and decision rules. They do not account for patient clustering or uncertainty from model training and threshold fitting. The experiment does not establish patient-independent generalization. The overlap audit characterizes the limitation; it does not correct it.

## Experimental scope

The comparison uses two compact volumetric backbones and a limited training budget. It is not an architecture optimization or state-of-the-art benchmark. The primary comparison is ACR versus a tuned global threshold at comparable sensitivity. Secondary threshold and calibration analyses are supplementary. Conclusions are limited to these fixed model outputs, the evaluated heuristic and the tested operating conditions. In particular, anatomical CNN comparisons did not satisfy matching criteria, so their relative false-positive burden at matched sensitivity remains unresolved.

## Clinical and localization interpretation

An anatomical false positive is a positive series–label decision against a negative reference label, not necessarily a distinct lesion or clinical alert. False-positive counts are a potential indicator of review burden, not a measured clinical workload. The gradient-times-input audit uses selected cases and does not validate lesion localization. The study has no external or prospective clinical validation and does not establish readiness for clinical use.

## Reproducibility boundaries and future work

The archived results and historical protocol support inspection and traceability. The sanitized notebook requires authorized inputs and manual session-specific configuration. The release does not contain the full historical data/cache/weight chain, and independent end-to-end reproducibility has not been established. Future research could examine verified patient-disjoint partitions, larger training budgets, additional decision rules and independent clinical cohorts. Those are extensions, not experiments performed in this study.
