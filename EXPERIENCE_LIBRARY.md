# Experience Library — Algorithm Self-Improvement Log

## 1. Diagnosis: why the first dynamic baseline failed

Observed results (real Elliptic, P4, 10 epochs):

| Model | PR-AUC | Seconds/run | Root cause |
|---|---:|---:|---|
| static GraphSAGE (LOCAL) | 0.6210 | ~35 | stable but no temporal adaptation |
| TemporalSAGE (LOCAL) | 0.4992 | ~515 | dense `[T,H,H]` deviations overfit 49 short steps; 49-way Python loop per layer |
| TemporalSAGE (FULL) | 0.3643 | ~515 | same overfitting plus redundant pre-computed aggregates |

Three concrete root causes:

1. **Parameter explosion**: `4 × 2 × 49 × 32 × 32 ≈ 401k` temporal parameters versus ~2k static weights, with only a few hundred labelled nodes per time step.
2. **Algorithmic inefficiency**: the forward pass loops over all 49 steps for every layer and batch, converting an O(EH + BH²) operation into an O(EH + TBH²) operation.
3. **Validation noise**: patience-5 early stopping on noisy per-epoch validation PR-AUC can stop before stable convergence.

## 2. Three candidate repairs and simulated evaluation

| Scheme | Design | Parameters | Time | Overfit risk | Expected gain | Risk |
|---|---|---:|---:|---|---|---|
| A. Low-rank factorised temporal weights | `W_t = W_0 + A_t B_tᵀ`, rank r=4, vectorised `bmm` | O(LH² + 4LTHr) ≈ 40k | O(EH + BH² + BHr) | low | +0.08–0.15 over dense temporal | low |
| B. GRU-evolved dense weights | GRU updates full H×H weights over time | O(LH² + LTH²) ≈ 400k | sequential O(T·EH) | high | uncertain, slower | high |
| C. Static SAGE + time embedding | append scalar time to input | O(LH²) | O(EH + BH²) | lowest | small, no real dynamics | low |

**Chosen: Scheme A.** It retains genuine time-varying weights, removes the 49-step Python loop,
and reduces temporal parameters by ~10×. Scheme B is more expressive but is sequential and
repeats the overfitting problem. Scheme C is fast but cannot model drift.

## 3. Implemented change

`src/models.py::EvolveSAGE` implements Scheme A with:

- low-rank temporal factors `a_self, b_self, a_neigh, b_neigh` of shape `[T,H,r]`;
- vectorised application via two batched matrix multiplies;
- LayerNorm + residual connection for stable 30-epoch training;
- `temporal_smoothness()` penalising adjacent-step factor drift.

Time complexity per layer: `O(EH + BH² + BHr)`.
Parameter complexity: `O(H² + THr)` per factor pair, i.e. `O(LH² + 4LTHr)`.

Toy smoke test: EvolveSAGE LOCAL 0.8242 / FULL 0.8359 versus TemporalSAGE 0.7829 / 0.8037,
with 0.5–1.6 s per run versus 2.2–2.3 s.

**Real-data correction (important).** At 30 epochs on the real Elliptic graph, EvolveSAGE
LOCAL is 0.411/0.451 and FULL 0.372/0.423, while static SAGE LOCAL is 0.605/0.650. The
low-rank model is ~9–10× faster than dense TemporalSAGE (80–118 s versus 711–865 s) but does
**not** improve ranking. The honest conclusion is therefore: temporal weight drift is not
useful on this snapshot graph; low-rank evolution is an engineering fix for cost, not an
accuracy fix. This negative result is retained and reported rather than hidden.

## 4. General lessons

1. A dynamic model is not automatically better: unrestricted temporal parameters overfit short time slices.
2. Low-rank temporal drift is a stronger default than dense per-step weights when labels are sparse.
3. Vectorising time-specific weights matters more than adding another recurrent cell.
4. Always compare against a static model on the same feature view; otherwise "temporal gain" is confounded.
5. For automated algorithm evolution, define measurable objectives (runtime, PR-AUC, parameter count) and use DSPy/TextGrad-style search instead of manual prompt tuning.

## 6. Second cycle: external-review-driven repair

**Diagnosis:** the first RACSAGE computed convolution before the gate, so the gate could not
actually disable neighbourhood information; the paper also claimed a four-channel attribution
while quantifying only the split channel.

**Three options:** (A) rewrite the model with explicit self/neighbour separation and report gate
statistics; (B) keep the old model and add post-hoc diagnostics; (C) remove the method claim and
keep only the audit. **Chosen:** A plus honest negative reporting.

**Outcome:** RACSAGEv2 exposes a real gate (mean 0.46--0.51), lambda sensitivity, and paired
bootstrap CIs. It is worse in LOCAL view and only conditionally better in FULL view; the paper
reports this instead of claiming success. A prior-matched time-block control shows that most of
the random-split inflation is temporal extrapolation, not illicit-prior shift. The full-batch
VRAM claim was disproved by direct measurement (1.9--2.0 GB, not >6 GB).

**General lesson:** a "mechanism" must be structurally inspectable. If a gate never sees the
un aggregated message, it is not a mechanism. Negative controls are not optional: they are what
separate an audit from a model advertisement.

## 5. Traceability

All numbers above come from `runs_e15_toy/summary.csv`, `runs_elliptic/summary.csv`, and
`tests/test_evolve.py`. The real-data E15 run with 30 epochs is recorded in
`runs_elliptic_e15.log`.

## 7. Final QA cycle: wording, instrumentation, and regression paths

**Diagnosis.** The last review failures were not new science; they were (a) a class-generated photo
placeholder, (b) a traceability gate that checked numeric placeholders only, (c) stale Lfeat
wording in §III, (d) a fixed-regularisation linear probe, and (e) exploratory two-seed values
being mistaken for reused main results.

**Three repair options.** (A) manually patch the PDF text; (B) remove the biography environment
and add source-level assertions; (C) rewrite the table generator and gate end-to-end. **Chosen:**
B plus C, because manual patches regress every round.

**Implemented.** `IEEEbiographynophoto`, text-placeholder and Markdown-bold assertions in
`verify_consistency.py`, a matching unit test with PDF check, human-readable table labels, a
per-view regularisation-path script (`feature_sanity_v2.py`), ten-seed E23/E24 reruns, and a
30-epoch TCL decomposition (`analysis_decomposition_30.csv`). The feature sanity text now says
every view is standardised inside the probe, not that released features are unit-variance.

**Lesson.** QA assertions must match the failure mode. A gate that only checks `[FILL...]` cannot
catch a class-inserted author photo placeholder. If a number appears in two settings, either give
per-seed SDs or explicitly declare the earlier value exploratory. Never leave three sections using
three different conclusions for the same probe.

## 8. Final review: table rendering as a first-class failure mode

**Diagnosis.** Repeated table regressions were caused by formatting rules (`l05` matching `l0`),
not wrong CSV values. Text-level gates could not see this. A second issue was semantic: a table
still printed values the paper declared superseded.

**Three options.** (A) manual proofreading every round; (B) add regex QA to generation and gate;
(C) delete superseded tables from the generator. **Chosen:** B+C.

**Implemented.** `verify_consistency.scan_tables` asserts leading zeros, non-empty `±`, no double
`±`, intact CIs, no HTML markers, unique headers, and exact header/config mapping for the E16
per-seed table. The two-seed Elliptic++ table was removed. Label flips were made prior-neutral
(E25) and table V now reports only those. The published GCN baseline was re-run under P1/P4
(E26), and an independent AMLSim 5k induced graph was audited (E27), with all results generated
from result files.

**Lesson.** A single-source CSV claim is only credible when the renderer and gate share the same
semantic contract. If a value is declared obsolete, delete it from the generator; if a label maps
to a config key, assert uniqueness; if a perturbation changes the label prior, do not call the
result robustness.

## 9. Closing the last three scientific gaps

**Diagnosis.** "Independent graph", "SOTA re-run" and "182-D collapse" had been treated as
limitations. A real Elliptic2 address-cluster cache and a Hugging Face mirror made the first
solvable; a published GCN baseline and a controlled feature-transform matrix made the other two
solvable.

**Three approaches.** (A) keep qualitative caveats; (B) add one more synthetic graph and one
sanity table; (C) obtain the real labeled subgraph files, rerun published-style baselines, and
factorially diagnose scale/outliers/aggregation. **Chosen:** C.

**Implemented.** `download_elliptic2.py`, `elliptic2_audit_v2.py`, `diagnose_full_collapse.py`.
Elliptic2 ten-seed P1→P4 inflation is 0.484 for XGBoost; P4 collapses to 0.020, near prevalence.
The 182-D FULL collapse is a heavy-tailed scale effect (aggregate mean std 48.7 vs local 1.0);
winsorised standardisation restores GraphSAGE to 0.539±0.032 and MLP to 0.474±0.011. The gate
now checks auxiliary run directories too.

**Lesson.** Do not call "we cannot explain X" a final answer when X can be isolated by a 2×3
transform matrix. Do not call a dataset unavailable before checking mirrors and local caches.
Cross-chain generality can remain a scope boundary while address-level portability is proven.

## 10. Final review: figure/text contradiction and numeric provenance

**Diagnosis.** The last round failed not because of science but because one figure had been
interpreted with stale prose, one GCN value differed by 0.001, P5 had three meanings, label-noise
rows were still under a robustness heading, and a duplicate bib key survived. A 3-seed mechanism
table was being asked to carry a causal claim.

**Three approaches.** (A) patch prose only; (B) add cosmetic caveats; (C) make the figure data a
generated table, add a numeric cross-reference gate, rename protocols, split label-noise into its
own PR-AUC/ROC-AUC table, and extend the mechanism matrix to ten seeds. **Chosen:** C.

**Implemented.** `timestep_curve.py` writes `analysis_timestep_pr.csv`; `tab:timestep` and a
step-43 interpretation replace the flat-curve claim. `build_crossref_numbers.py` plus
`scan_crossrefs` assert every three-decimal number in `main.tex` is traceable. P5-txId and
P5-rollFULL are distinct; `tab:labelnoise` reports ROC-AUC degradation; `bellei2024` was merged;
`tab:fullcollapse` now uses ten seeds and a hedged two-part mechanism. The gate also rejects
internal codes and `l0/l05/l2`-style labels.

**Lesson.** The figure is part of the evidence chain, not decoration. If a derived number appears
in prose, give it a machine-readable provenance token; if a protocol name crosses datasets, either
define it once or suffix it. A 0.001 discrepancy is cheap to fix and expensive to explain to a
copy editor.

## 11. Algorithmic evolution: prevalence-aware stratified aggregation

**Diagnosis.** Reviewer 10 observed that `tab:timestep` macro means (0.406/0.420) did not equal
pooled P4 PR-AUC (0.582/0.692). Root cause was not a seed mismatch: all ten seeds share the same
chronological split and the same per-step positive counts. PR-AUC is nonlinear in prevalence, so
an unweighted mean over steps cannot decompose a pooled PR-AUC when step prevalence ranges from
n+=2 to n+=239.

**Three candidate fixes (simulated).** (A) Add a caption disclaimer only: zero compute, but the
reviewer's concern remains unresolved. (B) Re-run all seeds and recompute pooled PR-AUC from
concatenated predictions: same-seed, but 20 extra training runs and still no explanation of the
nonlinear mismatch. (C) Reuse the released per-seed probabilities, group by time step, emit pooled,
macro and illicit-weighted means plus n+ per step, and add a machine-checkable interval gate: no
retraining, fully explains the discrepancy, and makes small-positive steps explicit. **Chosen: C.**

**Evolution.** Core pattern: stratified metric aggregation. Novel variant: a prevalence-aware
aggregator that computes pooled, macro and illicit-weighted PR-AUC in one grouped pass, with a
validity flag that all seeds share the same positive counts. Simplification: remove duplicated
nested loops by exposing `one_seed()` and keeping `timestep_curve.py` as a compatibility wrapper
around `timestep_curve_v2.py`.

**Complexity.** For K seeds, M models, N test rows and S time steps, grouping costs O(KMN);
within-step AP sorting costs O(KM sum_s N_s log N_s); memory is O(N+S) per seed/model. Here S=49,
so stratification overhead is negligible relative to training.

**Lesson.** Always report the estimand: macro-over-strata, prevalence-weighted, and pooled are
three different quantities. A "regime change" claim based on tiny positive counts must be phrased
as a step-structured failure of the averaged metric unless backed by count-aware inference. The
same discipline applies to cross-graph claims: hold the feature view fixed before attributing a
gap to the split channel.

## 12. Table-rendering regression and the structural gate

**Diagnosis.** The same table bug kept returning because validation was cell-level and ran after
generation. It could spot `.582` in an existing cell, but it did not check column count, duplicate
rows, broken headers, lambda labels, R² symbols or cells split across columns. The manuscript also
claimed the gate checked all of these, which made the failure a credibility problem, not a typo.

**Three candidate fixes (simulated).** (A) Add more regexes to `verify_consistency.py`: quick, but
still catches damage only after `tables.tex` has been written. (B) Treat a successful LaTeX compile
as the gate: catches extra alignment tabs, but not leading-zero loss, duplicate rows, empty `±`,
or malformed semantic headers. (C) Put a structural validator inside the generator's `end()` and
reuse the same validator in the traceability gate: fails before the file is written, covers both
semantics and layout, and keeps one source of truth. **Chosen: C.**

**New implementation.** `table_qa.py` parses each table block, infers column count from the
`tabular` spec, checks row width, duplicate rows, leading zeros, empty `±`, CI brackets, HTML
markers, stray fragments, internal codes, lambda labels and R²/absolute-correlation headers.
`generate_tables.py` calls it before emitting a table; `verify_consistency.py` calls the same code
and reports `table_structure_qa`. Time complexity is O(RC + |text|) for R rows and C columns;
memory is O(RC) per table block.

**Lesson.** A gate must run at the point of generation, not just at review time. For deterministic
formatting tasks like this, a validator with an explicit metric is more reliable than prompt-only
optimization; DSPy or TextGrad would be useful for fuzzy prose objectives, but not for checking
whether `0.582` lost its leading zero.

## 13. Time-channel audit and scoped claims

**Diagnosis.** A reviewer correctly caught that "topology carries the damage" held on AMLSim but
not on Elliptic, where XGBoost also showed a 0.257 fixed-view TCL effect. The tempting fix was to
blame an explicit time-step feature in P4-LOCAL. That hypothesis was wrong: the loader stores the
raw time step in `bundle.time`, while `x_local` contains only f1..f93. The real issue was that
local features can still encode period identity.

**Three candidate fixes (simulated).** (A) Restrict the claim to AMLSim and move on: cheap, but
leaves the Elliptic mechanism unexplained. (B) Delete and retrain without local column f3: direct,
but f3 is only the strongest correlate, not the whole feature channel, and the retrain would not
answer whether the explicit time-step column was present. (C) Audit the representation first,
then phrase the claim conditionally and add a table of time-feature statistics: cheap, avoids a
wrong retrain, and turns the objection into a mechanism statement. **Chosen: C.**

**New implementation.** `time_channel_audit.py` checks that the raw time-step column is absent
from P4-LOCAL, compares it with f1, computes the maximum absolute correlation between time and
f1..f93, and fits one Ridge probe from local features to time. It writes
`analysis_time_feature_check.csv`. Time complexity is O(ND) for correlations plus O(ND^2) for the
Ridge fit with D=93 fixed, effectively O(N); memory is O(ND).

**Lesson.** Before retraining to chase a suspected leak, inspect the feature contract. A model can
be feature-mediated without an explicit time column, and a reviewer's proposed mechanism can be
wrong even when their objection is right. Scope the claim to the data where it was observed, then
show why the other graph differs.


## 14. PVC calculus: three-valued verdict and data-semantics-aware edge modelling

**Diagnosis (first run).** `pvc.tests.test_calculus` failed 3/10: (a) P4 incoming edges were
marked UNRESOLVED because same-step order is unreleased; (b) FULL-view aggregate direction is
UNRESOLVED, so it belongs in caveats not violations; (c) the tabular P2/P3 test wrongly used
graph edge policies instead of `edge_policy="none"`.

**Root cause.** Two conceptual errors: (1) treating any same-step edge as future exposure, ignoring
that incoming value-flow edges are ordered by `t_src<=t_dst` plus edge direction (a legitimate
temporal proxy -- exactly the P4 / P5-txId argument in the manuscript); (2) a binary valid/invalid
judge collapses "cannot certify" into "violation" or "pass", destroying discriminative power.

**Three candidate repairs (simulated).** A) count UNRESOLVED as valid -- passes tests but is
dishonest (a reviewer would call it certifying the uncertifiable). B) three-valued verdict
(VALID / QUALIFIED / INVALID) with `valid` (no definite leak) separated from `strictly_valid`
(all AVAILABLE), plus data-semantics-aware incoming-edge modelling -- honest and discriminative.
C) mark every same-step edge INVALID -- conservative but contradicts the paper's P4 endpoint and
makes all protocols indistinguishable. **Chosen: B.**

**New implementation (`pvc/calculus.py`).** Declarative `Protocol(name, split, edge_policy, view,
label_use, graph_facts...)`; `InfoItem(name, channel, availability)`; lattice AVAILABLE/FUTURE/
UNRESOLVED; `judge()` emits `Certificate(verdict, valid, strictly_valid, violations, unresolved)`;
`channel_bounds()` gives partial-identification intervals for A2. Incoming edges with
`t_src<=t_dst` are AVAILABLE via value-flow order; symmetrised outgoing same-step edges are
UNRESOLVED unless within-step timestamps exist.

**Exploration vs. refactoring strategy.** Exploration: replaced hard-coded P1..P6 with a 4-tuple
information policy `(D_train, D_test, V, F)` and reduced the four-channel taxonomy to predicates
over an availability lattice -- a structurally new "certification calculus" rather than another
taxonomy. Refactoring: removed duplicated protocol branches; one `judge()` over a materialised
item list; complexity O(K) per certificate where K = number of visible item classes (K<=7 here),
memory O(K); join with cross-graph data is O(G*K) for G graphs.

**Lesson (general).** When formalising a domain taxonomy into an algorithm, distinguish three
states -- proven-valid / proven-invalid / not-certifiable -- or the judge either lies or loses
resolution. And model the semantics of the data (value-flow direction as an ordering proxy),
not just the surface symptom (same time step), before flagging a leak. Next round: feed A2
identifiability intervals from `channel_bounds()` and verify the bound behaviour empirically.

## 15. PVA auditor: data semantics over hard-coded facts, and a 4th "schema" not a 4th chain

**Diagnosis.** Running `pvc.auditor` over released audits marked ALL AMLSim protocols INVALID
with `edge.future_source`. Root cause was NOT a bug: AMLSim (synthetic banking simulator)
genuinely has 9,340 cross-step future-source edges, while Elliptic has 0. The earlier
`facts_from_audit` hard-coded `within_step_order_known=False` and read the future-edge count
correctly, so the certificate was faithful -- but the manuscript abstract/§III say
"cross-step future edges are empty" without noting this holds only for Elliptic. That is a
data-vs-claim inconsistency to fix in the manuscript (M5), not in the auditor.

**Three options (simulated).** A) hard-code 0 future edges for all graphs -- hides a real data
difference, dishonest. B) read the real audit field per graph and let the certificate differ --
faithful, discriminative, chosen. C) drop AMLSim from the audit -- loses the cross-domain check.

**New implementation.** `pvc/auditor.py`: canonical P1..P6 as declarative data; `judge()` from A1;
A2 partial-identification intervals from `identifiability.csv`; 4 targets (Elliptic, AMLSim,
Elliptic2, Elliptic++). Output: 24 certificates (12 INVALID / 6 QUALIFIED / 6 VALID) and 6
identifiability rows with widths 0.003--0.021. Honesty note: Elliptic++ is a 182-D schema over
the SAME Elliptic transactions, NOT an independent chain -- labelled as a cross-schema check,
not counted as a 4th blockchain. Complexity O(G*P) certificates + O(G*M) identification rows.

**Lesson.** An auditor that flags every protocol identically has zero discriminative value; the
differences ARE the finding. When a "new dataset" is only a new feature schema on the same
underlying graph, say so explicitly -- otherwise the generality claim becomes indefensible.

## 16. Prior-adaptive calibration: EM prior estimation works test-label-free

**Diagnosis.** Existing `analysis_prior_shift_calibration.csv` used the TRUE test prior (from
labels) -- an oracle, not a deployable method. Need a test-label-free prior estimate.

**Three options (simulated).** A) isotonic alone -- ECE 0.027, ignores prior shift. B) EM/SLD
prior estimation from unlabeled test scores (source prior from validation) + Bayes correction
-- deployable, chosen. C) importance weighting with true prior -- oracle, not deployable.

**Result (real Elliptic, 10 seeds).** GraphSAGE raw 0.1768 -> val_platt 0.0325 -> em_prior
0.0241 (em_prior_iso 0.0237) vs oracle 0.0212; prior-estimation error 0.0177. XGBoost raw
0.0345 -> em_prior 0.0202 (better than oracle 0.0211). Paired per-seed sign test: 9/10 and
10/10 seeds improved (p=0.021 and p=0.002). The EM estimate never touches test_y (unit test
`test_em_label_independence`). This is a genuine positive method result for Route B.

**Test-construction failure and repair.** First synthetic EM test constructed target scores with
a mismatched generative model and wrongly expected recovery -- FAILED. Root cause: SLD/EM needs
stable class-conditional densities p(s|y) fitted on the SOURCE domain; the test had fed target
mixtures without fitting p(s|y). Repaired by drawing both domains from fixed Gaussians and
fitting the source logistic calibrator first; EM then recovered the target prior. Lesson: a
prior-shift method's unit test must instantiate the source/target density contract, not just
mix labels. Complexity O(N_test * I) with I<=100 EM iterations.

## 17. Manuscript v2 build: two failed rewrites, root causes, and the robust fix

**Diagnosis.** `build_v2.py` produced a v2 that compiled but had two content defects found by rendering:
(a) a stale duplicate "Our contributions are" list in the body conflicting with the new front-matter
contributions, plus a leaked GitHub handle in the body's data-availability paragraph; (b) a regex
deletion intended to remove them silently did nothing.

**Root causes.** (1) The removal regex used `\\paragraph` inside a raw string, so regex saw `\p`
(literal p) instead of a backslash + word -- the pattern never matched. (2) A good textual replacement
(the third claim update) had succeeded, masking that the deletion had not.

**Three options (simulated).** A) hand-edit the generated main.tex -- fast but regresses on every rebuild.
B) fix the regex escaping -- works but fragile to whitespace. C) replace regex with deterministic string
slicing from `find("Our contributions are:")` to `find("SHA256 manifests are included.")` -- robust,
no escaping, self-verifying via a print. **Chosen: C.**

**Result.** Rebuild: 755 lines, 15 pages, 0 errors, 0 undefined refs, 0 duplicate contribution lists,
0 GitHub handles in body; `verify_v2.py` 14/14 PASS.

**Lesson.** When a generated manuscript embeds source text, verify the ABSENCE of removed blocks, not just
the presence of new ones -- a successful insertion can hide a failed deletion. Prefer deterministic string
slicing over regex for well-delimited prose blocks; escaping `\`-commands in regex is a recurring failure mode.

## 18. Auditor fact handling: absent edge-time data must not default to zero

**Diagnosis.** `facts_from_audit` used `audit.get("edges_with_future_source", 0)`. Elliptic2's
audit has no such field because its graph is an address-cluster snapshot without per-transaction
time steps. Defaulting to 0 silently certified Elliptic2 as if its edges were proven causal,
which is exactly mock-review R1-M1 (location not provided treated as evidence).

**Three options (simulated).** A) keep default 0 (fast, dishonest). B) three-state fact
`measured_zero / measured_positive / not_recorded` with `not_recorded` producing an UNRESOLVED
caveat and forcing QUALIFIED, never VALID. C) drop Elliptic2 from certification (loses coverage).
**Chosen B.**

**Implementation.** auditor now reads the raw field with a sentinel; `canonical_protocols` maps
`not_recorded` to `within_step_order_known=False` plus an explicit `edge_time_unrecorded` InfoItem
of availability UNRESOLVED. Complexity unchanged O(G*P).

**Lesson.** A default value is a scientific claim when the value feeds a certificate. Missing
provenance must degrade the verdict, not upgrade it to clean. Add a unit test that a graph with
no recorded edge time never receives VALID.

## 19. Calibration hard issues: baseline mismatch, oracle reversal, ECE definition

**Diagnosis (calib_diagnosis.py).** Three mock-review findings resolved with arithmetic.
AUD-02. Table VII sage raw ECE 0.22029 is the TEST-set raw ECE; the adaptive CSV 0.17683 is the
VAL-set raw ECE (val 0.17510). Both correct, definition unlabelled. AUD-03. XGBoost EM 0.02025 vs
oracle 0.02113 is 8/2 seeds but sign test p=0.109 and bin sensitivity flips at 5 bins, converges
at 30. It is binning noise, not a real win. R1-M2. The motivating 0.124 came from an earlier
raw+true-prior setting; unified at 15 bins raw_oracle is 0.09238 (sage), so EM gain over
val-Platt is 0.03249 -> 0.02412, not 0.124 -> 0.024.

**Three options (simulated).** A) drop the oracle comparison entirely. B) report it with per-seed
paired sign test and bin sensitivity, admitting statistical indistinguishability. C) claim EM
beats oracle. Chosen B (A loses information, C is unsupported).

**Two code failures fixed.** (1) imported apply_platt from wrong module, fixed to src.evaluate.
(2) isotonic fitted on test probs (13123) against val labels (8518), ValueError; fixed by fitting
on val_platt. Lesson. A calibrator must be fitted on the split whose labels it uses; a length
mismatch is a loud signal of train/test contamination in the fitting path.

**Lesson.** An oracle that uses privileged information can be numerically beaten by a
distribution-tracking method under a different binning, but that is not evidence of superiority.
Report per-seed pairing and sensitivity before making such a claim. Label every ECE with its
evaluation split.

## 20. H1 review fixes: co-location confound, worked example, manuscript v3

**Diagnosis.** Mock review found the central co-location claim confounded by test prior and scored
population (R1-M4), and formalisation not shown to change any conclusion (R3-M1).

**Three options (simulated).** A) keep P2b vs P4 as is. B) re-evaluate P2b probabilities restricted
to the P4 window (steps 38-49), aligning prior to 0.0622 vs 0.0631, isolating co-location. C) drop
the claim. Chosen B. Result. Controlled co-location is 0.133 (sage) and 0.206 (xgb), smaller than the
mixed 0.295 but still positive. Honest report. Complexity O(N_test) re-analysis, no retraining.

**Worked example.** A real illicit transaction (txId 114648386, step 38, degree 2) is INVALID under
P1 and VALID under P4 in the A1 calculus. Proposition 3 turns the split magnitude into an identified
dominance statement, which is the concrete sense in which formalisation changes the claim.

**Implementation.** `pvc/colocation_controlled.py`, `pvc/worked_example.py`,
`pvc/calib_diagnosis.py`, `pvc/make_cert_table.py`, plus `submission/tifs_v3/` built from v2 with
exact-string substitutions. v3 = 16 pages, 0 compile errors, verify_v3.py 27/27 PASS.

**DSPy/TextGrad.** User suggested automated prompt-to-algorithm evolution. Installation failed
because pip exhausted C: drive (128 MB free), rolled back botocore/anyio; pip cache purge recovered
to 272 MB and core deps verified intact. Recorded as environment limit. The structured
diagnosis -> 3 options -> choose -> experience pattern in this library is the manual precursor of
such a framework.

**Lesson.** A confounded headline claim can often be repaired by a re-analysis of released
per-seed probabilities at a matched evaluation window, without new training. Always label the
evaluation split on every metric, and never let a missing fact default to a clean verdict.

## 21. Verification must be semantic, not string-presence (false-green lesson)

**Diagnosis (I2补漏).** Round-1 `verify_v3.py` reported 27/27 PASS while Proposition 1 in
`main.tex` was still a one-line `proofsketch` and Proposition 2 had no proof at all. The full
proofs existed only in `pvc/identifiability.md`, never injected into the manuscript. Worse, the
check "5.02% corrected" passed because the keyword was in `main.tex` -- but that sentence lived
in the very proof-sketch block that was later replaced by `\input{a2_proofs}`, so the correction
was silently deleted. The string check could not see either failure.

**Three options (simulated).** A) Trust 27/27 and ship. B) Manually re-read every concern against
the compiled TeX. C) Write a semantic verifier checking proof direction steps, width arguments,
caption expansions, algorithm phases, and CSV traceability. Chosen C, with B as cross-check.
Result. Semantic verifier `verify_v3_semantic.py` caught 3 real gaps (one true content loss:
5.02%; two were Python-escape false alarms in the verifier itself, fixed). Final 41/41 PASS.

**Implementation.** Injected `a2_proofs.tex` with full bidirectional Prop-1 proof, Prop-2
min-max interval + triangle-inequality width, Prop-3 dominance, counterexample, four-channel
identification, and explicit Shapley/Grabisch relationship. IEEEtran lacks theorem envs, so
defined minimal `assumption`/`\proofhead`/`\proofend`. Also fixed R1-m4 (RAC-SAGE dims d=72/89/130,
no projection), R1-m5 (four calibration variants, selection never by test ECE), R3-m1 (5 captions
expand PR-AUC/ECE and axes). Compiled 17 pages, 0 errors.

**Lesson.** A checker that tests keyword presence measures the verifier, not the artifact. For
claims of the form "proof X is complete", assert on the *structure* of the argument (both
directions, the key inequality, the connectivity step), not on words that could survive in a
deleted or unrelated block. When replacing a text block wholesale, re-run semantic checks on
content that used to live in it -- deletion is the failure mode string checks miss.

**DSPy/TextGrad.** C drive recovered to ~1.3 GB. Reinstalled into a D-drive isolated venv with
`--no-cache-dir` so C is never touched and the anaconda main env (botocore/anyio from the failed
attempt) is untouched. Verified by `verify_dspy_env.py`.

## 22. Build-script py_compile gate and the cost of a false "0 MISS"

**Diagnosis (J1 round 3).** After appending a large round-3 amendment block to
`build_v3.py`, I ran it and filtered output with `grep -c MISS`, which printed 0. I
concluded all replacements applied. They had not. The script had a SyntaxError (a
multi-line string written with a single-quote prefix instead of triple quotes), so
it never executed; `grep` simply found zero "MISS" lines in the traceback. Every
downstream semantic check failed, and only then did I find the real cause.

**Three options (simulated).** A) Trust grep output. B) Run the build and assert a
non-empty "output written" plus a known success tag before reading results. C) Add
`python -m py_compile build.py && python build.py` as a mandatory gate. Chosen C.

**Lesson.** A build script that fails to parse produces no replacement log at all,
so "zero failures" is indistinguishable from "never ran". Always compile-check the
generator and assert a positive success marker. Never use absence of error keywords
as evidence of success.

**Related semantic fix (R1-M1).** Treating a heuristic value-flow direction as proof
of same-step edge order contradicts the stated caveat that within-step look-ahead
cannot be excluded. Under a three-valued calculus, unproven availability must be
UNRESOLVED. Fixing this changed the certificate distribution from 12/8/4 to 12/12/0
and removed all strict-Valid certificates, which is the honest result. Lesson. A
three-valued judge must not collapse "unresolved" into "available" just to obtain a
cleaner-looking headline; the headline should change instead.

**Two self-inflicted errors admitted.** (1) I had previously written that d=72 was
the local feature width and no projection was needed. Reviewer 1 caught that local
is 93 and aggregate 72, so a projection W_agg in R^{72x93} is required. (2) I wrote a
fabricated GitHub URL in the data-availability section and removed it after checking
there was no git remote. Both are recorded so they are not repeated.

## 23. Auditor scripts need their own verification (four false positives in one audit)

**Diagnosis (J5 forensic audit).** The final forensic audit reported two "confirmed
internal errors" that were actually bugs in the auditor itself. Over the last two rounds
the same class of failure appeared four times. (1) A glob pattern `analysis_*.csv` was
checked with `os.path.exists` as a literal name, producing two fake missing files.
(2) `df[df.model=="sage"].iloc[0]` was used as if it were the ten-seed mean, but it is seed 0
(0.0316/0.0191 vs the true means 0.0325/0.0241). (3) PDF text extraction ligates `fi`
into `ﬁ`, so "Qualified" became "Qualiﬁed" and a substring check failed. (4) small-caps
verdicts render as uppercase `INVALID`, so a title-case check failed. Every one of these
would have caused a wrong "fix" to a correct manuscript.

**Options.** A) Trust the auditor and edit the paper to match. B) Manually inspect each
flagged location before acting. C) Make the auditor self-checking: expand globs, use
groupby means, normalise ligatures and case before comparison. Chosen C, with B as the
confirmation step. Result. The audit went from 2 fake errors to 9/9 passed with the
manuscript unchanged.

**Lesson.** An auditor that parses text or aggregates a dataframe is itself a piece of
software with its own failure modes. Before treating a finding as a manuscript error,
ask whether the check's own representation (glob expansion, aggregation level, PDF
ligatures, font small caps) could produce it. A verified finding needs the underlying
CSV value or the rendered page, not just a substring hit. This mirrors §21 (string
presence is not content) and §22 (absence of error keywords is not success).

**Generalisation.** Keep a habit of printing the extracted value next to the expected
one (`csv_mean=0.0325/0.0241`, `prose_12_12=True`) in every audit record. It turns a
silent false positive into a visible one.

## 24. Five reviewers across two rounds converge on two durable lessons

**Round 2 (J2) review outcome.** Three fresh isolated reviewers again found no blocking
concern, but independently converged on two structural issues that a first pass had missed.
(1) The released auditor emits symbolic bounds [0,1] while the prose quotes measured design
contrasts; these are different objects and the paper had blended them under "A1/A2 coupling".
Fix was epistemic, not code: name the two kinds of bound explicitly and state that the coupling
decides which measured contrasts may be promoted, not that the auditor emits the numbers.
(2) The RAC-SAGE equations were dimensionally undefined as typeset, with the fix living only in
prose. Fix was to put W_agg, W_s, w_g, W_1 shapes and a mini-batch cross-covariance definition
into the displayed equations, and to withdraw the false "reduces to standard GraphSAGE" claim
in favour of the honest 0.074 configuration gap.

**Lesson.** When a reviewer says "the implementation cannot reproduce the prose", first check
whether two different quantities share a name. When a reviewer says "the equations are not
dimensionally consistent", do not add a prose patch; rewrite the equations so they are correct
on their own. Both are applications of §21 (semantic, not string-level, verification).

**Persistent venue-fit limit.** Two independent rounds both ended with the same non-technical
judgement from the novelty-focused reviewer: competent and honest, but the contribution is an
instantiation and reporting interface over known tools, better suited to a methodology or
forensics venue. This cannot be fixed by editing; it needs either a new learning-systems payoff
or a different target journal. Recording it so it is not mistaken for an unresolved bug.

## 25. Check the lightweight data before declaring an experiment impossible

**Diagnosis.** In round 2 I told the user an Elliptic2 GNN was impossible because only pooled
embeddings were available and the 88+GB background graph was not released. When the user
authorized the experiment, inspection showed `data/elliptic2/nodes.csv` (444,521 addresses),
`edges.csv` (367,137 tx edges with txId) and `connected_components.csv` (121,810 labelled
components) were all present. All edges are intra-component, so component-level message passing
is available without the background graph. The impossibility claim was wrong.

**Options.** A) Keep the scope-decision framing. B) Build a component-level GNN on the released
topology. C) Reconstruct the 88+GB graph. Chosen B; C is out of scope.

**Result.** A two-layer SAGE on component graphs with a fixed case-control sample (n=5,526,
10 seeds) reproduced the protocol ladder direction: P1-P2 = +0.0653, 10/10 seeds, p=0.0010.

**Lesson.** Before concluding "data cannot support method X", enumerate the actual released
files and check the finest granularity at which method X is definable. "No whole-graph
topology" did not mean "no topology".

## 26. Batch small graphs for GPU instead of looping in Python

A CPU implementation that built and trained 5,526 component graphs one by one ran 24 minutes
without finishing. Packing all components into ONE PyG Batch (offset edge indices + a `batch`
vector; `scatter(..., reduce="mean")` readout) made the identical experiment run in 10.7s on an
RTX 2060. Protocol arms changed only edge_index and x, never the graph structure. When many
small graphs share an architecture, batching is the difference between infeasible and routine.

## 27. When a reviewer suspects a feature shortcut, run a permutation control

Reviewer 1 suspected the 130-d pooled embedding in E40 was a label shortcut. Rather than argue
in prose, I ran E40b: identical split/sample/seeds, three arms (FULL vs pooled-removed vs
pooled-permuted). FULL=0.5135, both controls ~=0.453 (chance=0.447). This confirmed the shortcut
for the P2-P4 steps while showing the P1-P2 split gap survives because the pooled block is
present in both arms. The fix was to narrow the claim, not to hide the result. Lesson: for a
"cannot rule out leakage" concern, a cheap permutation control is stronger evidence than any
amount of hedging language, and may reframe which part of the claim stands.

## 28. Report realized test-split prior separately from case-control design prior

Equal case-control sampling of 2763+2763 gives design prior exactly 0.500, but the chronological
holdout realized prior was 0.447 (P2-P4) and 0.508 (P1). Reporting their mean 0.462 as "the
case-control prior" was wrong and a reviewer caught it. Always report design prior and realized
per-split prior separately when splits are non-random; PR-AUC chance follows the latter.

## 29. Turn an unreachable verdict into a reachable one by constructing the protocol

Three review rounds treated the VALID certificate as an empty branch (no real data triggered it).
Rather than argue, I constructed a strictly prospective protocol on AMLSim: node availability
time = first appearance in the log, keep only edges with strictly earlier source, LOCAL view.
The auditor then issued VALID with zero future-source edges, and a node-level GNN at natural
prevalence showed the strict protocol costs no accuracy (P2-P4v=0.0002, 5/10). Lesson: when a
method's positive outcome seems unreachable, check whether the DATA are simply being fed through
an unrepaired protocol. Construct the repaired protocol and let the method certify it.

## 30. A single-population contrast beats an interval of incomparable contrasts

An earlier headline was an interval [0.397,0.418] spanning two contrasts with different scored
populations, criticized as a non-estimand. E50 supplied the resolution test directly: one
population, one natural prior, one P1-P2 contrast with a seed-level 95% CI. When a reviewer says
"your interval has no single target", the fix is to find or construct an experiment with a single
target, not to defend the interval harder.

## 31. Publish the null when the paired test says null

E60 tested whether certificate-masked training beats ignoring the certificate. The means favored
it (deployment drop 0.0004 vs 0.0036) but the paired Wilcoxon was 2/10, p=0.976. The temptation
was to headline the mean gap. Instead the manuscript says "directional but NOT significant" and
labels it a boundary result. A review-driven program loses more credibility from one padded null
than it gains from any single positive-looking number. Report p=0.976 as p=0.976.

## 32. Distinguish a deterministic certificate constraint from a learned gate

RAC-SAGE learned a gate from data and was a negative result. E60's mask is a deterministic
consequence of the auditor's FUTURE verdict with no trainable parameter. These are different
objects even if both are called "gating". When a reviewer asks for a primitive whose design
changes because of a certificate, a learned gate does not qualify; the certificate must dictate
the information set, not be one more input to a learned function.

## 33. Machine-check reference coverage, not just reference correctness

A verification report claimed "all 32 entries checked" but the live bib had 39. Three method-era
entries (Shapley, Grabisch, Saerens) had been added without ever entering the report. A literal
key-by-key diff between the bib and the verification doc found all three. Rule: a reference report
must be checked for COVERAGE (every bib key appears in it), not just for the correctness of the
entries it happens to list. Added a permanent forensic assertion (F3-12) so future additions
cannot silently escape verification. This is the standing user rule made executable.

## 34. A gap between PR-AUC arms is not a performance gain when priors differ

PR-AUC chance equals prevalence. E50's raw P1-P2 gap was 0.0264, but the test priors differed by
0.0242; the lift gap was 0.0276 with p=0.278, and all arms sat at chance. I had called the raw gap
an "identified single contrast" in an earlier round. Two independent reviewers caught it. Lesson:
when arms have different priors, report lift and check that there is signal above chance BEFORE
claiming any effect. A raw PR-AUC gap across arms with different prevalence is mostly a prevalence
gap, not a detection gain.

## 35. Take the reviewer's correction over your own prior framing

I had written three reports (J5/J6) claiming E50 "delivered" two reviewer concerns. The review
showed that claim was wrong. The right move was to retract the overclaim in the manuscript, not to
search for a feature that would make the number look better. Downgrading an honest near-chance
result to an existence result preserved credibility; padding it would have cost far more.

## 36. When a null is predicted by your own mechanism, test the mechanism instead

E50's strict-past arm was at chance. The tempting options were to hide it or to hunt for a feature
that made it look positive. Diagnosis showed the honest third option: on AMLSim, node-level signal
lives in same-step co-location (fraud nodes' same-step neighbours are 2.89x more often fraud) and
vanishes under strict causal history (lift exactly 1.00). The at-chance result was a PREDICTION of
the paper's own TCL claim. E50b turned the null into a positive single-population mechanism
contrast: AP 0.2046 co-location vs 0.0793 causal, paired 0.1253 (10/10, p=0.0010). This finally
delivered the identified contrast a reviewer had asked for, by testing the mechanism rather than
cosmetically fixing the null.

## 37. Verify a "10-seed" result actually varies across seeds

E50b's first run gave a contrast with zero-width CI because the chronological split was fully
determined by node first-appearance time, so all ten seeds produced identical values. A paired
test with p=0.0010 on ten identical numbers is meaningless. Adding a per-seed random tie-break
within equal-time nodes produced genuine variation and an honest CI [0.1236, 0.1269]. Always check
that seed-level variance is nonzero before reporting seed-level confidence intervals.

## 38. Match the nuisance count before claiming an information-channel effect

E50b compared same-step co-location (8.0 train-labelled neighbours on average) with strict-past
history (2.3). The apparent AP gap 0.1042 collapsed to 0.0200 when same-step neighbours were
subsampled to the strict-past count. Lesson: whenever two "information channels" differ in how
many items they aggregate, the raw gap confounds information with quantity. Report neighbour
counts and a count-matched control, or do not claim a channel effect.

## 39. Check a reviewer's numbers against the data before copying them

The reviewer asked for E40 Δlift=0.0043 "10/10, p=0.0010". Recomputing gave 0.0042 but 4/10 and
p=0.278: the 10/10 belonged to the raw gap, not the prior-adjusted contrast. Copying the review's
significance would have repeated the exact overclaim that got caught earlier. Verify, then write
the data-supported number even when it differs from the instruction.

## 40. A deterministic feature rule does not have seed-level uncertainty

E50b's feature computation is fixed; ten seeds only tie-break the chronological split, so the
seed CI was 0.0033 wide and 10/10 identical-signed. Reporting "p=0.0010" there was significance
decoration. The honest uncertainty is a node-level bootstrap on the test fold, which we added.
Only report seed-level variance when the pipeline actually varies with the seed.

## 41. Same graph, two populations: raw gap and lift are not portable together

Elliptic2 appeared to give contradictory conclusions: the case-control arm (prior 0.508/0.447)
said the split gap was all prior composition, while the natural-prior arm (prior ~0.02) reported
lift 0.099. Both are correct. PR-AUC chance equals prevalence, so an order-of-magnitude lower
prior moves the chance line and magnifies lift for a comparable raw gap. State explicitly that
what transfers is only the sign, and that a surviving lift is supported by one population's arm
only. Never headline one half.

## 42. A one-sided lower bound must be labelled as such

Count-matching could only reduce the 8.0-neighbour arm to 2.3; it could not enrich the causal
arm. So the matched contrast 0.0200 is a lower bound on the channel effect, not an unbiased
estimate. Say so. And actually USE the bootstrap CI: the matched value falling outside the
unmatched CI [0.0721, 0.1404] is what supports the neighbour-count explanation. Asserting a
mechanism without checking the interval is decoration.

## 43. Verify tool-artifact claims with counts before editing the manuscript

The reviewer insisted for four rounds that table references had no "Table" prefix. Auditing the
source showed 64 \tabref and 0 bare \ref, with \tabref defined as "Table~\ref", and 42 "Table N"
occurrences in the PDF. The reviewer's extraction view dropped the prefix. Editing the manuscript
to satisfy a reader-tool artifact would have broken correct markup. Give the verifiable evidence
(64 vs 0, macro definition, PDF count) and leave the source alone.

## 44. \providecommand does NOT override a document class's own macro

Five rounds I dismissed a reviewer's "missing Table prefix" as a PDF-extraction artifact. The real
cause: the cas-dc class defines its own \tabref that prints a bare number, and build_casdc used
\providecommand{\tabref}, which is a no-op when the command already exists. So the class's bare
version won, producing "15 and Fig. 4" while my hand-written Table~\ref showed "Table 15". Fix:
\def\tabref#1{Table~\ref{#1}} (unconditional override). Table N count went 42 -> 111. Lesson: when
a reviewer reports a formatting defect that "the source looks correct" for, check whether a
DIFFERENT build/target uses a document class that predefines the same macro, and whether the
override command (\providecommand) silently declined to replace it. The reviewer was right.

## 45. Compare estimates from the same resample, not two separate intervals

Saying "matched contrast 0.0200 falls outside the unmatched CI [0.0721,0.1404]" compares two
different estimators and is not a test of their difference. Do a paired bootstrap on the same
resampled nodes: AP(C)-AP(Cm) = 0.0785 with CI [0.0501,0.1121]. This turns an inference-by-
eyeballing into an actual paired test at trivial cost. Always prefer a paired test when the two
quantities share the same experimental units.
