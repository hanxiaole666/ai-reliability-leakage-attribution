# Forensic Reliability of On-Chain AML Detection

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/torch-2.x-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Reproducible code, configuration, result tables, test suite and data manifests for the
paper **"Auditing Prospective Validity in Temporal Graph Evaluation: A Replication Study
of Information Availability and Prior Shift"** (Neurocomputing submission). The framework
is introduced as Prospective-Validity Certification (PVC).

> Every number in the manuscript is generated from the result files in this repository.
> The claim-to-program-to-file map is in [TRACEABILITY.md](TRACEABILITY.md) (14/14 verified).

## What this repository answers

1. Does a reported illicit-transaction detection score depend only on information available
   at decision time? The A1 availability calculus issues a **three-valued certificate**
   (`Valid` / `Qualified` / `Invalid`).
2. When a performance difference between evaluation protocols is split into leakage
   channels, which parts are order-invariant and which are only observed design contrasts?
   The A2 partial-identification analysis gives intervals and dominance statements.
3. How much calibration error does class-prior shift introduce, and can a test-label-free
   method close it? The prior-adaptive calibration module estimates the test prior by EM
   from unlabelled scores.

Headline results (all machine-generated from `results/`):

- On the released Elliptic snapshot the auditor issues **24 certificates, 12 Invalid and
  12 Qualified and 0 Valid**. No target has observed intra-step timestamps, so a same-step
  incoming edge ordered only by heuristic value flow is `Unresolved`, not `Available`.
- The controlled co-location contrast is **0.133 +/- 0.037** (GraphSAGE, P4/LOCAL comparator)
  and **0.206 +/- 0.009** (XGBoost); a P2/FULL comparator gives 0.264 for GraphSAGE.
- Test-label-free EM prior correction lowers GraphSAGE ECE from **0.0325 to 0.0241**
  against a 0.0212 oracle (paired `p = 0.0029` vs validation Platt; indistinguishable from
  oracle at `p = 0.109`).
- On a **second real graph**, a component-level GraphSAGE on Elliptic2 (E40) reproduces the
  direction of the co-location effect: P1-P2 = **0.0653**, positive in **10/10 seeds**
  (one-sided exact Wilcoxon `p = 0.0010`). Case-control full-sample prior is 0.500; realized
  test-split prior is 0.508 (P1) and 0.447 (P2-P4).
- A provenance probe (E40b) shows the pooled-feature steps are a shortcut: removing or
  permuting the 130-d pooled block drops P2 from 0.5135 to ~0.453 (chance at prior 0.447).
  The P1-P2 split contrast is unaffected because the pooled block is present in both arms.
- On AMLSim, a strictly past protocol is issued the **VALID** certificate by the released
  auditor (52,799 edges retained, zero future-source), and a node-level GraphSAGE at NATURAL
  prior 0.090 shows the co-location gap P1-P2 = **0.0264** (10/10 seeds) while adopting the
  VALID protocol costs nothing (P2-P4v = 0.0002, 5/10). This makes the certificate attainable
  and actionable, not an unreachable branch.
- Certificate-masked training (E60): using the auditor's edge verdict to mask the training graph
  is a real design change, but its deployment benefit is only directional (drop 0.0004 vs 0.0036,
  2/10 seeds, p=0.976). Reported as a boundary/negative result, not an advantage claim.
- A within-graph mechanism control (E50b) explains the at-chance strict arm, but a count-matched
  comparison shows most of the co-location advantage is a neighbour-count artifact: matched
  contrast 0.0200 vs 0.1042 unmatched; a paired bootstrap of the AP reduction from matching is
  0.0785 (95% CI [0.0501, 0.1121]). Reported as a qualified
  mechanism result, not a clean channel isolation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `run_experiments.py` | CLI for the experiment suites with an append-only, resumable ledger |
| `src/` | Data loaders, models (SAGE/GCN/GAT/MLP/RAC-SAGE), training engine, metrics/statistics |
| `pvc/calculus.py` | A1 information-availability calculus and the three-valued judge |
| `pvc/auditor.py` | A3 automatic auditor, emits the 24 certificates and identifiability rows |
| `pvc/identifiability.md` | A2 full proofs, counterexamples and all-four-channel treatment |
| `pvc/adaptive_calib.py` | Test-label-free prior-adaptive calibration (SLD EM + Bayes correction) |
| `pvc/calib_diagnosis.py` | Unified-baseline calibration diagnosis, per-seed pairing, bin sensitivity |
| `pvc/colocation_controlled.py` | Controlled co-location contrast on a fixed time window |
| `pvc/worked_example.py` | The txId 114648386 walkthrough through the A1 judge |
| `pvc/algorithm_evolution.py` | DSPy-backed offline algorithm-evolution demo with real ECE metric |
| `pvc/forensic_audit.py`, `pvc/traceability.py` | Editorial numeric audit and claim-to-code map |
| `generate_tables.py`, `generate_figures.py` | Regenerate every manuscript table and figure from result CSVs |
| `verify_consistency.py`, `verify_independent.py`, `table_qa.py`, `check_front_page.py` | Traceability and reproducibility gates |
| `tests/`, `pvc/tests/` | Leakage assertions, calculus/calibration tests, table/text gates |
| `results/` | Aggregated analysis CSVs and `results/pva/` audit/calibration/contrast outputs |
| `logs/` | 57 append-only run and test logs |
| `configs/experiment_matrix.yaml` | Pre-registered experiment matrix and seed budget |
| `data/DATA_*.md`, `data/manifest.json` | Provenance of public data; raw transaction CSVs are NOT redistributed |
| `TRACEABILITY.md` | **Start here** for paper-number to program provenance |
| `CITATION.cff`, `ETHICS.md`, `MODEL_CARD.md`, `PREREGISTRATION.md` | Citation and responsible-use metadata |

## Quickstart

```bash
# 1. Install pinned dependencies
pip install -r requirements.lock.txt

# 2. Unit tests: leakage assertions + PVC calculus/calibration + table gates
python -m pytest tests pvc/tests -q

# 3. Data: see data/DATA_*.md. Raw CSVs are not committed; download scripts are provided.
python download_data.py

# 4. Run experiments (append-only ledger, skip already-completed cells)
python run_experiments.py --suite full

# 5. Regenerate manuscript artifacts
python generate_tables.py
python generate_figures.py

# 6. PVC audit / calibration / controlled contrasts
python -m pvc.auditor
python -m pvc.colocation_controlled
python -m pvc.calib_diagnosis
python -m pvc.traceability

# 7. Reproducibility gates
python verify_consistency.py
python verify_independent.py
```

## Data availability

Raw transaction records are public and obtained from their original publishers. We do not
redistribute them. All derived result tables, certificates, calibration outputs and the
data manifest are included under `results/` and `data/manifest.json`. See
[`data/DATA_AMLSIM.md`](data/DATA_AMLSIM.md) and [`data/DATA_ELLIPTIC2.md`](data/DATA_ELLIPTIC2.md).

## Scope and ethics

The certificates concern **information availability and probability calibration only**.
They do not assert identity attribution, legal admissibility or adversarial robustness, and
a high risk score is not evidence of criminal conduct. See `ETHICS.md` and `MODEL_CARD.md`.

## Citation

See `CITATION.cff`. If you use the auditor or the calibration module, please cite the
companion paper and state the protocol and feature view under which the number was measured.

## Reproducibility notes

- Primary endpoint is ten seeds with at most ten epochs; 30-epoch runs are a robustness check only.
- The independent-process reproduction gate agrees to within `1e-6` (Appendix A).
- The manuscript, tables and figures are kept in sync by `verify_consistency.py`; the
  editorial numeric audit is `pvc/forensic_audit.py` and it currently reports zero
  confirmed internal errors.
