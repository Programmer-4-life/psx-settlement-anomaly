"""Run the whole H1 pipeline:  python main.py [--quick] [--models logreg rf gb] ..."""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

# early folds have all-NaN fundamentals/settlement columns; the imputer drops them -> harmless, very noisy
warnings.filterwarnings("ignore", message="Skipping features without any observed values")

import sys

import pandas as pd

import data_prep, evaluate, explore, features as F, train_walkforward as T


class _Tee:
    """Send everything printed to both the terminal and a log file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "rf", "gb"])
    ap.add_argument("--variants", nargs="+", default=["A_full", "A_lean"])
    ap.add_argument("--min-train", type=int, default=None, help="days in first training window")
    ap.add_argument("--test-days", type=int, default=None, help="days per walk-forward test block")
    ap.add_argument("--cost-bps", type=float, default=50.0, help="transaction cost per trade, basis points")
    ap.add_argument("--settlement-lag", type=int, default=F.SETTLEMENT_LAG)
    ap.add_argument("--min-trade-frac", type=float, default=F.LIQ_MIN_TRADE_FRAC,
                    help="liquidity filter: share of last 20 days traded (0 disables)")
    ap.add_argument("--force-settlement", action="store_true",
                    help="use group B even if the settlement file fails the validity check")
    ap.add_argument("--entry", choices=["close", "open"], default="close",
                    help="returns measured from close of t (default) or from open of t+1 (use with --settlement-lag 0)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true",
                    help="fast check: models logreg+rf (100 trees), A_lean only, 63-day test blocks")
    ap.add_argument("--skip-inspect", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.models, a.variants, a.test_days = ["logreg", "rf"], ["A_lean"], a.test_days or 63
        T.RF_TREES = 100
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    log_path = out / f"run_log_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    print(f"[run] started {time.strftime('%Y-%m-%d %H:%M:%S')} | log: {log_path.resolve()}")
    t_start = time.time()

    if not a.skip_inspect:
        data_prep.inspect_files()                                     # step 0
    data_prep.ENTRY = a.entry
    print(f"[run] settlement lag = {a.settlement_lag}, returns measured from "
          f"{'close of t' if a.entry == 'close' else 'open of t+1'}")
    settle_ok = data_prep.validate_settlement() or a.force_settlement
    panel = data_prep.build_panel()                                    # step 1
    data_prep.summarize(panel, "merged panel")
    df = F.build_features(panel, a.settlement_lag)                     # step 3
    df = F.eligible(df, a.min_trade_frac)
    data_prep.summarize(df, f"modelling set (warm-up done, both targets known, traded >= {a.min_trade_frac:.0%} of last 20 days)")
    n_days = int(df["day_rank"].max()) + 1
    (out / "feature_groups.json").write_text(json.dumps(       # which columns this run used (read by app.py)
        {"A_full": F.A_FULL, "A_lean": F.A_LEAN, "B": F.B_COLS, "C": F.C_COLS,
         "settlement_lag": a.settlement_lag, "entry": a.entry}, indent=1))

    if settle_ok:
        explore.run_explore(df, out)                                   # step 2
    else:
        print("[explore] SKIPPED: settlement data invalid.")

    pilot = n_days < 300
    min_train = a.min_train or (max(30, n_days // 3) if pilot else 252)
    test_days = a.test_days or (max(5, n_days // 10) if pilot else 21)
    if pilot:
        print(f"\n!!! PILOT MODE: only {n_days} modelling days. Walk-forward windows shrunk to "
              f"min_train={min_train}, test_days={test_days}. Results are NOT conclusive evidence for H1. !!!")

    args = (df, a.models, (1, 5), min_train, test_days, tuple(a.variants))
    wf = T.run_all(*args, "walkforward", settle_ok)                    # step 4
    sp = T.run_all(*args, "split8020", settle_ok)
    mt_wf, mt_sp = evaluate.metrics_table(df, wf, "walkforward"), evaluate.metrics_table(df, sp, "split8020")
    pd.concat([mt_wf, mt_sp]).to_csv(out / "metrics_all.csv", index=False)
    cmp_wf, cmp_sp = evaluate.compare(df, wf, "walkforward"), evaluate.compare(df, sp, "split8020")
    pd.concat([cmp_wf, cmp_sp]).to_csv(out / "h1_comparison.csv", index=False)
    abl = evaluate.ablation(mt_wf)
    if len(abl):
        abl.to_csv(out / "ablation_walkforward.csv", index=False)
    evaluate.plot_metrics(mt_wf, out, "walkforward")
    evaluate.plot_metrics(mt_sp, out, "split8020")

    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print("\n=== WALK-FORWARD metrics (pooled out-of-sample) ===")
        print(mt_wf[["horizon", "model", "A_variant", "feature_set", "accuracy", "precision", "recall", "f1",
                     "balanced_acc", "roc_auc", "fold_auc_mean", "majority_acc"]].to_string(index=False))
        cols = ["horizon", "model", "A_variant", "baseline", "enhanced", "d_acc", "d_f1", "d_auc",
                "folds_enh_better", "n_folds", "wilcoxon_p", "mcnemar_p_holm", "enhanced_wins"]
        print("\n=== Baseline vs enhanced (walk-forward) ===")
        print(cmp_wf[cols].to_string(index=False) if len(cmp_wf) else "none")
        print("\n=== Baseline vs enhanced (paper-style 80/20) ===")
        print(cmp_sp[[c for c in cols if c in cmp_sp]].to_string(index=False) if len(cmp_sp) else "none")

    if not settle_ok:
        print("\n[H1] Settlement data invalid -> H1 (settlement) NOT TESTED. Only A vs A+C (fundamentals) was run.")
    else:
        for base, enh, what in evaluate.PAIRS[:2]:
            sub = cmp_wf[(cmp_wf.baseline == base) & (cmp_wf.enhanced == enh)]
            print(f"[H1] {enh} vs {base} ({what}): enhanced wins {int(sub.enhanced_wins.sum())}/{len(sub)}")

    sig = evaluate.signal_analysis(df, wf, a.cost_bps, out, min_train, test_days, settle_ok)   # step 5

    # feature importance (RF) on the richest available set, best A variant
    rich = "A+B+C" if settle_ok else "A+C"
    for h in (1, 5):
        cand = mt_wf[(mt_wf.horizon == f"y{h}") & (mt_wf.feature_set == rich) & (mt_wf.model == "rf")]
        if cand.empty:
            continue
        v = cand.sort_values("roc_auc").iloc[-1].A_variant
        cols = T.feature_sets((v,), settle_ok)[(v, rich)]
        imp = T.rf_importance(df, cols, h, min_train, test_days)
        imp.to_csv(out / f"feature_importance_y{h}.csv")
        evaluate.plot_importance(imp, f"RF importance, {rich} ({v}), y{h}", out / f"feature_importance_y{h}.png")

    info = {
        "modelling rows": f"{len(df):,}", "stocks": df.symbol.nunique(), "days": n_days,
        "period": f"{df.date.min().date()} to {df.date.max().date()}",
        "y1 up-rate": f"{df.y1.mean():.3f}", "y5 up-rate": f"{df.y5.mean():.3f}",
        "settlement_valid": settle_ok, "settlement_lag": a.settlement_lag,
        "returns measured from": "close of t" if a.entry == "close" else "open of t+1",
        "fundamentals lag": f"{data_prep.FUND_LAG_DAYS} days after each company's FY end (30 Jun or 31 Dec)",
        "liquidity filter": f"traded on >= {a.min_trade_frac:.0%} of last 20 days",
        "signal universe": f"traded on all of last 20 days and median traded value >= Rs {F.SIGNAL_MIN_VALUE:,}",
        "SELL signal": "from a dedicated down model (close[t+h] < close[t])",
        "models": ", ".join(a.models), "A variants": ", ".join(a.variants),
        "walk-forward": f"expanding, first train {min_train} days, test blocks {test_days} days, embargo = horizon",
        "pilot mode": pilot, "runtime": f"{(time.time() - t_start) / 60:.1f} min",
    }
    evaluate.write_report(out / "h1_report.md", info, mt_wf, cmp_wf, cmp_sp, sig)
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Outputs in {out.resolve()}  (start with h1_report.md)")


if __name__ == "__main__":
    main()
