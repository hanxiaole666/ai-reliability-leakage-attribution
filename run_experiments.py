#!/usr/bin/env python3
"""Run the CCF-A AML experiment suites with automatic data setup and resume.

Typical commands (Windows / Anaconda):
  C:/Users/apple/anaconda3/python.exe run_experiments.py --suite smoke --data-mode auto --device cuda
  C:/Users/apple/anaconda3/python.exe run_experiments.py --suite E1 --data-mode elliptic --device cuda
  C:/Users/apple/anaconda3/python.exe run_experiments.py --suite full --data-mode auto --resume

Interrupt with Ctrl+C at any time. Completed (exp_id, seed) cells are skipped
on the next run; the interrupted cell is rerun from scratch.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

from src import data as D
from src import ellipticpp as EP
from src import amlsim as AM
from src import evaluate as E
from src import engine as G

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def ensure_data(data_dir: Path, mode: str):
    if mode == "toy":
        return "toy", None
    if mode == "amlsim":
        cand = data_dir / "AMLSim" / "sample" / "20K_fanin200cycle200"
        if (cand / "nodes.csv").exists() and (cand / "transactions.csv").exists():
            return "amlsim", None
        raise RuntimeError(f"AMLSim sample CSVs not found in {cand}")
    if mode == "ellipticpp":
        pp = data_dir / "ellipticpp"
        required = ("txs_features.csv", "txs_classes.csv", "txs_edgelist.csv")
        if all((pp / name).exists() and (pp / name).stat().st_size > 0 for name in required):
            return "ellipticpp", None
        raise RuntimeError(f"Elliptic++ CSVs not found in {pp}")
    if D.files_present(str(data_dir)):
        return "elliptic", None
    if mode == "elliptic":
        raise RuntimeError(f"Elliptic CSVs not found in {data_dir}; run download_data.py first")
    # auto: try download, then fall back to toy
    ledger_note = None
    try:
        proc = subprocess.run(
            [sys.executable, str(HERE / "download_data.py"), "--out", str(data_dir)],
            capture_output=True, text=True, timeout=300,
        )
        ledger_note = (proc.stdout or "")[-2000:]
        if proc.returncode == 0 and D.files_present(str(data_dir)):
            return "elliptic", ledger_note
    except Exception as exc:
        ledger_note = f"download failed: {type(exc).__name__}: {exc}"
    return "toy", ledger_note


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def leakage_report(ledger: G.Ledger, n_boot: int) -> Path | None:
    rows = []
    for proto in ("P1", "P2", "P3", "P4"):
        pair = {}
        for model in ("sage", "xgb"):
            objs = ledger.load_results(f"E1_{proto}_{model}")
            for obj in objs:
                if obj.get("completed"):
                    pair.setdefault(int(obj["config"]["seed"]), {})[model] = obj
        for seed, obj_map in sorted(pair.items()):
            if "sage" not in obj_map or "xgb" not in obj_map:
                continue
            a, b = obj_map["sage"], obj_map["xgb"]
            import numpy as np
            boot = E.paired_block_bootstrap(
                np.asarray(a["test_y"]), np.asarray(a["test_time"]),
                np.asarray(a["test_prob"]), np.asarray(b["test_prob"]),
                seed=seed, n_boot=n_boot,
            )
            rows.append({
                "protocol": proto, "seed": seed,
                "test_prior": float(np.mean(np.asarray(a["test_y"]) == 1)),
                "sage_pr_auc": a["metrics"]["pr_auc"],
                "xgb_pr_auc": b["metrics"]["pr_auc"],
                "sage_minus_xgb": boot["delta_mean"],
                "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
            })
    if not rows:
        return None
    import pandas as pd
    path = ledger.root / "analysis_leakage.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def calibration_report(ledger: G.Ledger) -> Path | None:
    rows = []
    for model in ("xgb", "sage", "racsage"):
        objs = [o for o in ledger.load_results(f"E5_{model}") if o.get("completed")]
        if not objs:
            continue
        obj = objs[0]
        import numpy as np
        yv = np.asarray(obj["val_y"])
        yt = np.asarray(obj["test_y"])
        raw = np.asarray(obj["test_prob"])
        a, b = E.fit_platt(np.asarray(obj["val_logits"]), yv)
        platt = E.apply_platt(np.asarray(obj["test_logits"]), a, b)
        iso = E.fit_isotonic(np.asarray(obj["val_prob"]), yv)
        isotonic = np.clip(iso.predict(raw), 0.0, 1.0)
        for tag, prob in (("raw", raw), ("platt", platt), ("isotonic", isotonic)):
            m = E.metrics(yt, prob)
            rows.append({"model": model, "method": tag, "fit_set": "validation_only",
                         "n_bins": 15, "ece_definition": "equal-width binning of predicted probability",
                         "pr_auc": m["pr_auc"], "brier": m["brier"], "ece": m["ece"],
                         "platt_a": a, "platt_b": b})
    if not rows:
        return None
    import pandas as pd
    path = ledger.root / "analysis_calibration.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def feature_provenance_report(bundle, ledger: G.Ledger) -> Path | None:
    """Correlate the 72 aggregate features with past vs future neighbour means."""
    import numpy as np
    import pandas as pd
    src = bundle.edge_index[0].numpy()
    dst = bundle.edge_index[1].numpy()
    n = bundle.num_nodes
    x_local = bundle.x_local.numpy()
    agg = bundle.x_agg.numpy()

    def neighbour_mean(targets, neighbours):
        acc = np.zeros((n, D.LOCAL_DIM), dtype=np.float64)
        cnt = np.zeros(n, dtype=np.float64)
        np.add.at(acc, targets, x_local[neighbours])
        np.add.at(cnt, targets, 1.0)
        mask = cnt > 0
        acc[mask] /= cnt[mask, None]
        return acc

    past = neighbour_mean(dst, src)      # incoming = t_src <= t_dst
    future = neighbour_mean(src, dst)    # outgoing = potentially future information
    rows = []
    half = min(D.AGG_DIM // 2, D.LOCAL_DIM)
    for group, neighbour, offset in (
        ("past_incoming", past, 0),
        ("future_outgoing", future, D.AGG_DIM // 2),
    ):
        vals = []
        for j in range(half):
            a, b = agg[:, offset + j], neighbour[:, j]
            if np.std(a) > 0 and np.std(b) > 0:
                c = np.corrcoef(a, b)[0, 1]
                if np.isfinite(c):
                    vals.append(abs(float(c)))
        rows.append({
            "group": group,
            "n_features": len(vals),
            "mean_abs_corr": float(np.mean(vals)) if vals else float("nan"),
            "max_abs_corr": float(np.max(vals)) if vals else float("nan"),
        })
    path = ledger.root / "analysis_feature_provenance.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def significance_report(ledger: G.Ledger) -> Path | None:
    """Exact Wilcoxon + exact McNemar + Holm across E2 models vs XGBoost."""
    import numpy as np
    import pandas as pd
    objs_by_model = {}
    for name in ("lr", "rf", "extratrees", "xgb", "lgbm", "sage", "gcn", "gat", "mlp", "racsage"):
        objs = [o for o in ledger.load_results(f"E2_{name}") if o.get("completed")]
        if objs:
            objs_by_model[name] = {int(o["config"]["seed"]): o for o in objs}
    if "xgb" not in objs_by_model:
        return None
    ref = objs_by_model["xgb"]
    rows = []
    for name, mapping in objs_by_model.items():
        if name == "xgb":
            continue
        seeds = sorted(set(mapping) & set(ref))
        if len(seeds) < 2:
            continue
        diff = [mapping[s]["metrics"]["pr_auc"] - ref[s]["metrics"]["pr_auc"] for s in seeds]
        wy = E.wilcoxon_exact(diff)
        y = np.concatenate([np.asarray(ref[s]["test_y"]) for s in seeds])
        pa = np.concatenate([np.asarray(mapping[s]["test_prob"]) for s in seeds])
        pb = np.concatenate([np.asarray(ref[s]["test_prob"]) for s in seeds])
        mc = E.mcnemar_exact(y, pa, pb)
        rows.append({
            "model": name, "reference": "xgb", "n_seeds": len(seeds),
            "mean_delta_pr_auc": float(np.mean(diff)),
            "wilcoxon_p": wy["p"], "wilcoxon_min_possible_p": wy["min_possible_p"],
            "mcnemar_p": mc["p"], "mcnemar_threshold": 0.5,
            "discordant": mc["n_discordant"],
        })
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame["wilcoxon_p_holm"] = E.holm_adjust(frame["wilcoxon_p"].tolist())
    frame["mcnemar_p_holm"] = E.holm_adjust(frame["mcnemar_p"].tolist())
    path = ledger.root / "analysis_significance.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def reproducibility_report(ledger: G.Ledger) -> Path | None:
    import numpy as np
    rows = []
    for model in ("xgb", "sage", "racsage"):
        a = {int(o["config"]["seed"]): o for o in ledger.load_results(f"E10_repA_{model}") if o.get("completed")}
        b = {int(o["config"]["seed"]): o for o in ledger.load_results(f"E10_repB_{model}") if o.get("completed")}
        for seed in sorted(set(a) & set(b)):
            pa = np.asarray(a[seed]["test_prob"])
            pb = np.asarray(b[seed]["test_prob"])
            rows.append({
                "model": model, "seed": seed,
                "pr_auc_A": a[seed]["metrics"]["pr_auc"],
                "pr_auc_B": b[seed]["metrics"]["pr_auc"],
                "pr_auc_abs_diff": abs(a[seed]["metrics"]["pr_auc"] - b[seed]["metrics"]["pr_auc"]),
                "max_prob_abs_diff": float(np.max(np.abs(pa - pb))) if len(pa) == len(pb) else float("nan"),
            })
    if not rows:
        return None
    import pandas as pd
    path = ledger.root / "analysis_reproducibility.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def counterfactual_report(ledger: G.Ledger) -> Path | None:
    import numpy as np
    rows = []
    for model in ("sage", "racsage"):
        objs = [o for o in ledger.load_results(f"E8_{model}") if o.get("completed")]
        vals = [o.get("edge_counterfactual_delta") for o in objs if o.get("edge_counterfactual_delta") is not None]
        vals = [v for v in vals if np.isfinite(v)] if vals else []
        if vals:
            rows.append({"model": model, "n_seeds": len(vals),
                         "mean_edge_removal_delta": float(np.mean(vals)),
                         "std_edge_removal_delta": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})
    if not rows:
        return None
    import pandas as pd
    path = ledger.root / "analysis_counterfactual.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def resource_report(ledger: G.Ledger) -> Path | None:
    import pandas as pd
    summary = ledger.root / "summary.csv"
    if not summary.exists():
        return None
    frame = pd.read_csv(summary)
    cols = [c for c in ("exp_id", "seconds", "peak_vram_mb", "parameters") if c in frame.columns]
    if len(cols) < 2:
        return None
    grouped = frame[cols].groupby("exp_id").mean(numeric_only=True).round(4).reset_index()
    path = ledger.root / "analysis_resources.csv"
    grouped.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="smoke",
                    choices=["smoke", "E0", "E1", "E2", "E3", "E4", "E5",
                             "E6", "E7", "E8", "E9", "E10", "E11", "E12",
                             "E13", "E13_static", "E14", "E15", "E16", "E17", "E18", "E19", "E20", "E21", "E22", "E23", "E24", "E25", "E26", "E27", "E31", "E32", "E33", "E34", "full", "extra"])
    ap.add_argument("--data-mode", choices=["auto", "toy", "elliptic", "ellipticpp", "amlsim"], default="auto")
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--smoke", action="store_true", help="3 epochs, tiny matrices")
    ap.add_argument("--force", action="store_true", help="rerun completed cells")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=None, help="override epochs for all GNN runs")
    ap.add_argument("--batch-size", type=int, default=None, help="override batch size for all runs")
    ap.add_argument("--time-rank", type=int, default=None, help="rank of EvolveSAGE temporal factors")
    ap.add_argument("--patience", type=int, default=None, help="override early-stopping patience")
    ap.add_argument("--full-batch", action="store_true",
                    help="use full-neighbourhood graph training (fast on RTX 2060)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    ledger = G.Ledger(args.out)
    ledger.note(f"LAUNCH suite={args.suite} mode={args.data_mode} seeds={args.seeds} force={args.force}")
    G.enable_determinism()

    resolved, download_note = ensure_data(data_dir, args.data_mode)
    if download_note:
        ledger.note("DOWNLOAD_NOTE " + download_note.replace("\n", " | "))
    ledger.note(f"DATA_RESOLVED={resolved}")
    if resolved == "elliptic":
        bundle = D.load_elliptic(str(data_dir))
    elif resolved == "ellipticpp":
        bundle = EP.load_ellipticpp(str(data_dir / "ellipticpp"))
    elif resolved == "amlsim":
        bundle = AM.load_amlsim(str(data_dir))
    else:
        bundle = D.make_toy()
    write_json(ledger.root / "data_audit.json", bundle.audit)

    if args.suite == "E0":
        ledger.note("E0 audit written; no training executed")
        return 0

    if args.suite == "full":
        suites = ["E1", "E2", "E3", "E4", "E5"]
    elif args.suite == "extra":
        suites = ["E6", "E7", "E8", "E9", "E10", "E11", "E12"]
    else:
        suites = [args.suite]
    executed_ids = []
    for suite in suites:
        specs = G.build_specs(suite, resolved, args.seeds, args.smoke or suite == "smoke")
        if args.epochs is not None or args.batch_size is not None:
            for cfg in specs:
                if args.epochs is not None:
                    cfg.epochs = args.epochs
                if args.batch_size is not None:
                    cfg.batch_size = args.batch_size
        ledger.note(f"SUITE {suite}: {len(specs)} cells")
        for cfg in specs:
            cfg.device = args.device
            cfg.n_boot = args.n_boot
            cfg.full_batch = args.full_batch
            if args.time_rank is not None:
                cfg.time_rank = args.time_rank
            if args.patience is not None:
                cfg.patience = args.patience
            ran = G.run_one(bundle, cfg, ledger, force=args.force)
            if ran or ledger.is_done(cfg.exp_id, cfg.seed):
                if cfg.exp_id not in executed_ids:
                    executed_ids.append(cfg.exp_id)

    summary = G.summarize(ledger, executed_ids)
    ledger.note(f"SUMMARY={summary}")
    rep = leakage_report(ledger, args.n_boot)
    if rep:
        ledger.note(f"LEAKAGE_REPORT={rep}")
    rep = calibration_report(ledger)
    if rep:
        ledger.note(f"CALIBRATION_REPORT={rep}")
    for name, fn in (
        ("FEATURE_PROVENANCE", lambda: feature_provenance_report(bundle, ledger)),
        ("SIGNIFICANCE", lambda: significance_report(ledger)),
        ("REPRODUCIBILITY", lambda: reproducibility_report(ledger)),
        ("COUNTERFACTUAL", lambda: counterfactual_report(ledger)),
        ("RESOURCES", lambda: resource_report(ledger)),
    ):
        rep = fn()
        if rep:
            ledger.note(f"{name}_REPORT={rep}")
    ledger.note("FINISHED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
