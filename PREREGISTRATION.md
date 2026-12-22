# Pre-registration (local, hash-stamped; external submission pending)

Date: 2026-11-27
Commit: not a git checkout; code bundle SHA256 (src/*.py + CLI scripts) = `9d8faf03f416075a9e1e77cd329644fc475b36ddc9ca32b8b0fbd0351f094a59` (computed 2026-11-28 01:12). External public timestamp: **withdrawn by author request on 2026-11-29**. The former GitHub repository `hanxiaole666/ccfa-aml-tdsc` was reset to a single empty commit; no release commit is valid on the remote. External pre-registration and the first real commit must be made manually by the authors.
Data snapshot: Elliptic public dataset; SHA256 in `data/manifest.json`

## Primary endpoint

Test-set PR-AUC (average precision) under protocol P4: chronological train/validation/test split, past-only edges, local 93 features only, unknown labels excluded from loss and metrics.

## Seeds

10 seeds (0–9) for the primary comparison; 5 seeds for ablations. Rationale: with 5 seeds the two-sided exact Wilcoxon signed-rank test has minimum achievable p = 0.0625, so a significance claim is impossible.

## Statistics

- 10,000 paired bootstrap resamples of whole time steps for 95% confidence intervals.
- Exact two-sided Wilcoxon signed-rank on paired per-seed PR-AUC differences.
- Exact McNemar on paired classification errors at threshold 0.5.
- Holm correction across the pre-specified model-comparison family.

## Comparisons

Primary: XGBoost (strong tabular reference) versus RAC-SAGE; GraphSAGE and GCN as architectural references. Secondary: four-protocol leakage decomposition (P1–P4), feature-by-topology factorial, neighbour/depth/width/aggregator ablations, label-noise and edge-deletion robustness, validation-only calibration.

## Decision rule

If the 95% confidence interval for the best tree ensemble minus the best graph model is entirely positive under P4, the paper is written as evidence for the conditional non-necessity of graph structure; model tuning will not be used to overturn this result. Conversely, if graph models lead with a CI excluding zero, RAC-SAGE is presented as the method contribution.

## Prohibited after test-set inspection

Changing the primary metric, changing the split, selecting the best seed, adding feature groups, or redefining the comparison family.
