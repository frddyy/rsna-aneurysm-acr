# v1.1.0 — Post Hoc Statistical Analyses and Reproducibility Artifacts

- Add a CPU-only synthetic demonstration and a replay workflow for the paired patient-clustered operating-point and score analyses supporting Tables X and XI.
- Provide a restricted-subset definition, frozen sensitivity-matching rules, confidence-interval eligibility and count reporting, and local checks for reference metadata, candidate threshold replay, and unrounded Brier differences.
- Document the original v1.0.0 experiment separately from the post hoc statistical analysis. The release retains the original frozen results and provides a separate SHA-256 manifest.
- Exclude the legacy notebook from the v1.1.0 tree after finding record-linkable selectors. The historical v1.0.0 tag remains intact.
- Explain access decisions for post hoc aggregates and restricted historical inputs. The public demonstration is executable without clinical data. Independent reconstruction of the manuscript results requires authorized files beyond this release.

[Methods and input schemas](POSTHOC_ANALYSIS.md) · [Availability decision](../results/posthoc/README.md)
