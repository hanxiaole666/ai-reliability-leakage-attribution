# Model Card — RAC-SAGE

## Model

Two-layer (configurable) inductive GraphSAGE with a redundancy-aware gate over pre-computed aggregate features and a covariance penalty. Reference configuration: hidden 32, mean aggregation, dropout 0.5, Adam lr 0.01, weight decay 5e-4, batch 256, 10 neighbours per layer, early stopping patience 5.

## Intended use

Ranking transactions by suspected illicit activity for analyst triage. Output is a probability-like risk score after validation-only Platt scaling. Not for identity attribution or automated adverse action.

## Training data

Public Elliptic Bitcoin transaction graph: 203,769 transactions, 234,355 directed edges, 49 time steps, 165 node features (93 local + 72 one-hop aggregate), labels illicit / licit / unknown. Raw files are not distributed; SHA256 hashes are recorded in `data/manifest.json`.

## Evaluation protocol

Primary endpoint P4: chronological 27/10/12 time-step train/validation/test split, past-only edges, local features only, unknown labels excluded. Diagnostic protocols P1–P3 isolate random-split, edge-direction, and feature-group leakage. Statistics: paired block bootstrap over time steps, exact Wilcoxon and McNemar tests with Holm correction.

## Performance

Pending real-data runs. All numbers currently in `runs/` are from a synthetic toy graph and are **not performance claims**. After real runs, fill the manuscript placeholders from `runs/*.csv`.

## Limitations

Single chain, single snapshot, transaction-level granularity, shallow aggregation, no causal identification of illicit behaviour, consumer-GPU scale only.

## Ethics

See `ETHICS.md`. High scores require human review; false positives have asymmetric harm; unknowns must remain uncertain.
