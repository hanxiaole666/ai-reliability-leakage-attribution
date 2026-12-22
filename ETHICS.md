# Ethics and Data Governance

## Intended use

This system produces **investigative risk scores** for transactions on a public blockchain. It is an aid for human analysts, not an automated decision system. A high score is not evidence that a person or entity committed a crime.

## Prohibited uses

- Address de-anonymisation or identity attribution.
- Automatic freezing, seizure, or denial of service based solely on model output.
- Linking transaction clusters to social accounts, IP addresses, or real-world identities.
- Training or evaluating on data obtained in violation of the source licence.

## Label semantics

Elliptic labels come from compliance clustering, not judicial findings. The `unknown` class means **unlabelled**, not licit. Unknown nodes are excluded from training loss and all evaluation metrics. Any deployment must preserve an "uncertain / under review" outcome.

## Harm and mitigation

False positives can impose financial exclusion on uninvolved parties. Mitigations: human review, documented appeal path, adjustable decision thresholds, calibration on held-out validation data, and monitoring of Precision@K under a fixed investigation budget.

## Data handling

The original CSV files are not redistributed. The repository stores only code, configuration, hashes, licences, and derived aggregate statistics. Kaggle Terms of Use, dataset licence, and dataset citation must be archived under `data/DATA_LICENSES/` before any public release.

## Reporting

The manuscript reports negative and null results alongside positive findings. Performance claims are bound to a specific temporal protocol and dataset snapshot; no cross-chain or real-world deployment claim is made without additional evidence.
