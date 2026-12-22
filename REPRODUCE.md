# Strict reproduction order

Run these commands from the repository root. Each stage writes into `results/` with an
append-only ledger, so an interrupted run resumes by skipping completed cells. Numbers in
the manuscript must match the files produced here; `TRACEABILITY.md` maps every claim to
its program and result file.

## 0. Environment

```bash
python -V                          # 3.11.x
pip install -r requirements.lock.txt
python -m pytest tests pvc/tests -q
```

Expected: all tests pass. `pvc/tests` contains the calculus three-valued judge tests,
including the case that P4 is `Qualified` (same-step order unproven) and becomes `Valid`
only when intra-step timestamps are supplied.

## 1. Data

```bash
python download_data.py            # public Elliptic snapshot; see data/DATA_*.md
```

Raw transaction CSVs are never committed. `data/manifest.json` records their SHA256.

## 2. Experiments (twelve suites, ten seeds, <=10 epochs primary endpoint)

```bash
python run_experiments.py --suite full
```

Produces `results/summary.csv`, per-seed detail and the `analysis_*.csv` family.
The 30-epoch configuration is a robustness check, not the primary endpoint.

## 3. Manuscript artifacts

```bash
python generate_tables.py          # all tables I..XXXIV -> tables.tex
python generate_figures.py         # figures 1..5 -> figures/*.pdf
python timestep_curve_v2.py        # per-step PR-AUC curve
```

## 4. PVC audit and calibration

```bash
python -m pvc.auditor               # 24 certificates + identifiability rows
python -m pvc.auditor --help        # check flags before running
python -m pvc.colocation_controlled # controlled co-location on fixed window
python -m pvc.calib_diagnosis       # unified baseline + paired tests + bin sweep
python -m pvc.worked_example        # txId 114648386 walkthrough
python -m pvc.traceability          # rebuilds TRACEABILITY.md / map, verifies 14/14
```

## 5. Integrity gates

```bash
python verify_consistency.py        # manuscript numbers vs result CSVs
python verify_independent.py        # two-process agreement (tolerance 1e-6)
python table_qa.py                  # table rendering assertions
python check_front_page.py          # front-page sentence check
python -m pvc.forensic_audit        # editorial numeric audit (0 confirmed errors expected)
```

## 5b. Elliptic2 neural replication (E40, GPU)

```bash
# Packs all 5,526 labelled components into one PyG Batch; one forward per epoch.
python -m pvc.elliptic2_gnn_gpu --seeds 10 --epochs 10   # ~11s on an RTX 2060
python -m pvc.make_elliptic2_gnn_table                   # regenerates tab:elliptic2gnn
```

Uses the released lightweight `data/elliptic2/*.csv` (no 88+GB background graph). Node features
are intra-component structural statistics, FULL view adds the 130-d pooled embedding. A CPU
implementation (`pvc/elliptic2_gnn.py`) is kept for environments without CUDA but the GPU path
is the reported one. Output: `results/elliptic2_gnn/analysis_elliptic2_gnn_full*.csv`.

The pooled-feature provenance probe (E40b) separates a real split effect from a feature shortcut:

```bash
python -m pvc.elliptic2_gnn_probe          # P2, P2L (pooled removed), P2S (pooled permuted)
python -m pvc.make_elliptic2_probe_table   # regenerates tab:elliptic2probe
```

The AMLSim VALID-protocol node-level replication (E50) issues the affirmative certificate
and runs the natural-prevalence GNN (GPU, seconds):

```bash
python -m pvc.amlsim_valid_gnn --seeds 10 --epochs 10
python -m pvc.make_amlsim_table             # regenerates tab:amlsimvalid
```

`runs_amlsim_valid/certificate_strict_past.json` records the VALID verdict and retained edges.

Certificate-masked training (E60) tests whether the certificate can change model design:

```bash
python -m pvc.certificate_masked_training --seeds 10 --epochs 10
python -m pvc.make_cert_masked_table        # regenerates tab:certmask
```

The 2x2 train/deploy result is a deliberately reported null (benefit directional, p=0.976).

The single-population mechanism contrast (E50b) needs no GPU:

```bash
python -m pvc.amlsim_tcl_mechanism            # same-step vs causal-history AP, 10 seeds
python -m pvc.make_amlsim_tcl_table           # regenerates tab:amlsimtcl
```

## 6. Optional algorithm-evolution demo

```bash
# Requires an LLM API key for LM-driven DSPy optimisation. The shipped demo is
# deterministic and uses DSPy data abstractions with the real ECE metric:
python -m pvc.algorithm_evolution   # writes results/pva/algorithm_evolution.json
```

## Known environment notes

- The DSPy/TextGrad installation is isolated in a separate virtual environment to keep the
  main scientific stack clean. `verify_dspy_env.py` checks availability.
- No raw data, no Kaggle/HF credentials and no per-seed JSON blobs are committed; their
  aggregates are in the committed CSVs.
