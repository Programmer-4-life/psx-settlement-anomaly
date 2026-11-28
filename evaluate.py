"""Step 4 (evaluation half) + Step 5 (BUY/HOLD/SELL signal) + plots + auto-written H1 report.

H1 decision rule (fixed before looking at results, as the proposal requires):
an enhanced feature set "beats" its baseline in the walk-forward test only if ALL hold:
  1. McNemar test (paired, same rows) is significant after Holm correction (p_holm < 0.05),
     and the enhanced model is the one with more uniquely-correct predictions (c > b);
  2. mean per-fold ROC-AUC difference > 0, and a Wilcoxon signed-rank test over folds gives p < 0.05.
Condition 2 guards against McNemar's optimism (stock-days on one date are not independent).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

# (baseline set, enhanced set, what the comparison measures)
PAIRS = [
    ("A", "A+B", "settlement added to technical"),
    ("A+C", "A+B+C", "settlement added to technical+fundamental"),
    ("A", "A+C", "fundamentals added to technical"),
    ("A", "A+B+C", "H1 main: settlement+fundamental added to technical"),
]
SET_ORDER = ["A", "A+B", "A+C", "A+B+C", "B+C"]


def metrics(y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    two = len(np.unique(y)) > 1
    return dict(n=len(y), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), balanced_acc=balanced_accuracy_score(y, pred) if two else np.nan,
                mcc=matthews_corrcoef(y, pred) if two else np.nan, roc_auc=roc_auc_score(y, p) if two else np.nan,
                majority_acc=max(y.mean(), 1 - y.mean()), up_rate=y.mean(), pred_up_share=pred.mean())


def _fold_auc(y, p, fid) -> dict:
    out = {}
    for k in np.unique(fid):
        m = fid == k
        if len(np.unique(y[m])) > 1:
            out[k] = roc_auc_score(y[m], p[m])
    return out


def metrics_table(df, results, tag) -> pd.DataFrame:
    rows = []
    for (h, model, v, name), (idx, p, fid) in results.items():
        y = df[f"y{h}"].values[idx].astype(int)
        fa = list(_fold_auc(y, p, fid).values())
        rows.append(dict(split=tag, horizon=f"y{h}", model=model, A_variant=v, feature_set=name, **metrics(y, p),
                         n_folds=len(fa), fold_auc_mean=np.mean(fa) if fa else np.nan,
                         fold_auc_std=np.std(fa) if fa else np.nan))
    return pd.DataFrame(rows)


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def compare(df, results, tag, n_boot=1000, seed=0) -> pd.DataFrame:
    """Paired baseline-vs-enhanced tests on identical out-of-sample rows (same model/horizon/A-variant)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (h, model, v, name) in list(results):
        if name != "A":
            continue
        for base, enh, what in PAIRS:
            kb, ke = (h, model, v, base), (h, model, v, enh)
            if kb not in results or ke not in results:
                continue
            idx, b_p, fid = results[kb]
            idx_e, e_p, _ = results[ke]
            assert np.array_equal(idx, idx_e), "baseline and enhanced must be scored on the same rows"
            y = df[f"y{h}"].values[idx].astype(int)
            cb, ce = ((b_p >= 0.5).astype(int) == y), ((e_p >= 0.5).astype(int) == y)
            b, c = int((cb & ~ce).sum()), int((~cb & ce).sum())     # b: only baseline right, c: only enhanced right
            p_mc = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
            # date-cluster bootstrap CI of the accuracy difference
            _, inv = np.unique(df["date"].values[idx], return_inverse=True)
            nd = np.bincount(inv).astype(float)
            dd = np.bincount(inv, weights=ce.astype(float) - cb.astype(float))
            bs = np.array([dd[s].sum() / nd[s].sum() for s in (rng.integers(0, len(nd), len(nd)) for _ in range(n_boot))])
            # fold-level AUC differences (folds are disjoint time blocks)
            fb, fe = _fold_auc(y, b_p, fid), _fold_auc(y, e_p, fid)
            diffs = np.array([fe[k] - fb[k] for k in fb if k in fe])
            w_p = (stats.wilcoxon(diffs).pvalue if len(diffs) >= 5 and np.any(diffs != 0) else np.nan)
            mb, me = metrics(y, b_p), metrics(y, e_p)
            rows.append(dict(split=tag, horizon=f"y{h}", model=model, A_variant=v, baseline=base, enhanced=enh,
                             measures=what, n=len(y),
                             acc_base=mb["accuracy"], acc_enh=me["accuracy"], d_acc=me["accuracy"] - mb["accuracy"],
                             d_acc_ci_lo=np.percentile(bs, 2.5), d_acc_ci_hi=np.percentile(bs, 97.5),
                             d_precision=me["precision"] - mb["precision"], d_recall=me["recall"] - mb["recall"],
                             d_f1=me["f1"] - mb["f1"], d_balanced_acc=me["balanced_acc"] - mb["balanced_acc"],
                             auc_base=mb["roc_auc"], auc_enh=me["roc_auc"], d_auc=me["roc_auc"] - mb["roc_auc"],
                             fold_d_auc_mean=diffs.mean() if len(diffs) else np.nan,
                             folds_enh_better=int((diffs > 0).sum()), n_folds=len(diffs), wilcoxon_p=w_p,
                             b_only_base_right=b, c_only_enh_right=c, mcnemar_p=p_mc,
                             odds_ratio_c_over_b=(c / b) if b else np.inf,
                             cohens_g=abs(c / (b + c) - 0.5) if b + c else 0.0))
    out = pd.DataFrame(rows)
    if len(out):
        out["mcnemar_p_holm"] = _holm(out["mcnemar_p"].values)
        rule = (out["mcnemar_p_holm"] < 0.05) & (out["c_only_enh_right"] > out["b_only_base_right"])
        if tag == "walkforward":
            rule &= (out["fold_d_auc_mean"] > 0) & (out["wilcoxon_p"] < 0.05)
        else:                                       # single 80/20 split: no folds, use pooled AUC sign
            rule &= out["d_auc"] > 0
        out["enhanced_wins"] = rule
    return out


def ablation(mt: pd.DataFrame) -> pd.DataFrame:
    """Remove one group from A+B+C at a time (only when A+B+C exists)."""
    rows = []
    for (hz, model, v), g in mt.groupby(["horizon", "model", "A_variant"]):
        g = g.set_index("feature_set")
        if "A+B+C" not in g.index:
            continue
        full = g.loc["A+B+C"]
        for removed, name in [("none", "A+B+C"), ("A", "B+C"), ("B", "A+C"), ("C", "A+B")]:
            if name not in g.index:
                continue
            r = g.loc[name]
            rows.append(dict(horizon=hz, model=model, A_variant=v, removed=removed, accuracy=r.accuracy,
                             f1=r.f1, roc_auc=r.roc_auc, d_auc_vs_full=r.roc_auc - full.roc_auc,
                             d_acc_vs_full=r.accuracy - full.accuracy))
    return pd.DataFrame(rows)


def plot_metrics(mt: pd.DataFrame, out_dir: Path, tag: str) -> None:
    variants = [v for v in ("A_full", "A_lean") if v in set(mt.A_variant)]
    horizons = sorted(mt.horizon.unique())
    for metric in ("roc_auc", "balanced_acc", "accuracy"):
        fig, axes = plt.subplots(len(horizons), len(variants), figsize=(6 * len(variants), 3.5 * len(horizons)),
                                 sharey=True, squeeze=False)
        for r, hz in enumerate(horizons):
            for c, v in enumerate(variants):
                ax = axes[r][c]
                sub = mt[(mt.horizon == hz) & (mt.A_variant == v)]
                pv = sub.pivot(index="feature_set", columns="model", values=metric)
                pv = pv.reindex([s for s in SET_ORDER if s in pv.index])
                pv.plot.bar(ax=ax, rot=0, width=0.8)
                ref = 0.5 if metric in ("roc_auc", "balanced_acc") else sub.majority_acc.mean()
                ax.axhline(ref, color="k", ls="--", lw=0.8)
                ax.set_title(f"{hz} | baseline={v}")
                ax.set_ylabel(metric)
                lo = min(ref, sub[metric].min())
                ax.set_ylim(lo - 0.02, sub[metric].max() + 0.02)
        ref_txt = "0.5 (chance)" if metric in ("roc_auc", "balanced_acc") else "majority-class accuracy"
        fig.suptitle(f"{metric} ({tag}); dashed = {ref_txt}")
        fig.tight_layout()
        fig.savefig(out_dir / f"metric_comparison_{metric}_{tag}.png", dpi=150)
        plt.close(fig)


def plot_importance(imp: pd.Series, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    imp[::-1].plot.barh(ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ step 5: signal
def _stats(sub: pd.DataFrame, cost: float) -> list[dict]:
    """sub = liquid rows only. BUY precision = share that went UP; SELL precision = share that went DOWN.
    Flat (no price change) is counted separately and is never 'correct'."""
    rows = []
    for sig in ("BUY", "HOLD", "SELL"):
        s = sub[sub.signal == sig]
        if s.empty:
            rows.append(dict(signal=sig, n=0))
            continue
        up, down = (s.y == 1).mean(), (s.d == 1).mean()
        prec = up if sig == "BUY" else (down if sig == "SELL" else np.nan)
        rows.append(dict(signal=sig, n=len(s), share=len(s) / len(sub), precision=prec,
                         up_share=up, flat_share=1 - up - down, down_share=down,
                         mean_fwd=s.fwd.mean(), median_fwd=s.fwd.median(),
                         mean_net_long=s.fwd.mean() - cost if sig == "BUY" else np.nan,
                         mean_net_short=-s.fwd.mean() - cost if sig == "SELL" else np.nan))
    up, down = (sub.y == 1).mean(), (sub.d == 1).mean()
    rows.append(dict(signal="ALL liquid stock-days", n=len(sub), share=1.0, precision=np.nan,
                     up_share=up, flat_share=1 - up - down, down_share=down,
                     mean_fwd=sub.fwd.mean(), median_fwd=sub.fwd.median()))
    return rows


def signal_analysis(df, results, cost_bps, out_dir: Path, min_train: int, test_days: int,
                    include_b: bool = True) -> pd.DataFrame:
    """BUY from the 'up' model, SELL from a dedicated 'down' model, signals only on liquid stocks.

    1. Best configuration per horizon = highest VALIDATION-half AUC of the up model (liquid rows).
    2. The same configuration (model + feature set) is trained again, walk-forward with the same folds,
       on the DOWN target (close[t+h] < close[t]), so a SELL means 'likely to fall', not 'unlikely to rise'.
    3. Signals only where features.signal_liquid == 1 (traded all of the last 20 days, median traded
       value >= Rs 1m); other rows are SKIP.
    4. Thresholds (quantiles of p_up and p_down) chosen on the VALIDATION half only, maximising
       BUY up-rate + SELL down-rate with at least 1% of validation rows each; reported on the evaluation half.
    """
    import train_walkforward as T
    cost = cost_bps / 1e4
    n_days = int(df["day_rank"].max()) + 1
    all_stats, preds = [], None
    for h in (1, 5):
        cands = {k: v for k, v in results.items() if k[0] == h}
        if not cands:
            continue
        any_idx = next(iter(cands.values()))[0]
        dates = np.sort(np.unique(df["date"].values[any_idx]))
        cut = dates[len(dates) // 2]

        best, best_auc = None, -1
        for k, (idx, p, _) in cands.items():
            m = (df["date"].values[idx] < cut) & (df["signal_liquid"].values[idx] == 1)
            y = df[f"y{h}"].values[idx][m].astype(int)
            if len(np.unique(y)) < 2:
                continue
            a = roc_auc_score(y, p[m])
            if a > best_auc:
                best, best_auc = k, a
        _, model, v, name = best
        idx, p_up, _ = cands[best]

        # dedicated DOWN model: same model, same features, same walk-forward folds
        cols = T.feature_sets((v,), include_b)[(v, name)]
        folds = T.make_folds(n_days, min_train, test_days, h)
        print(f"[signal] y{h}: training the DOWN model ({model}/{v}/{name}) on {len(folds)} walk-forward folds ...", flush=True)
        didx, p_dn, _ = T.run_config(df[cols].values.astype(np.float32), df[f"d{h}"].values.astype(int),
                                     df["day_rank"].values, folds, model)
        p_down = pd.Series(p_dn, index=didx).reindex(idx).values

        o = pd.DataFrame({"date": df["date"].values[idx], "symbol": df["symbol"].values[idx],
                          "y": df[f"y{h}"].values[idx], "d": df[f"d{h}"].values[idx],
                          "p": p_up, "p_down": p_down, "fwd": df[f"fwd{h}"].values[idx],
                          "liquid": df["signal_liquid"].values[idx] == 1})
        o["split"] = np.where(o["date"] < cut, "validation", "evaluation")
        val = o[(o.split == "validation") & o.liquid & o.p_down.notna()]

        qs = [.8, .9, .95, .98]
        min_n, bestobj, hi, hd = max(50, int(0.01 * len(val))), -np.inf, None, None
        for a in np.quantile(val.p, qs):
            for b in np.quantile(val.p_down, qs):
                bu = (val.p >= a) & (val.p_down < b)
                se = (val.p_down >= b) & (val.p < a)
                if bu.sum() < min_n or se.sum() < min_n:
                    continue
                obj = val.y[bu].mean() + val.d[se].mean()
                if obj > bestobj:
                    bestobj, hi, hd = obj, a, b
        if hi is None:
            hi, hd = np.quantile(val.p, .9), np.quantile(val.p_down, .9)
            print(f"[signal] y{h}: no threshold pair met min count on validation; fell back to top-10% quantiles")
        buy = (o.p >= hi) & (o.p_down < hd)
        sell = (o.p_down >= hd) & (o.p < hi)
        o["signal"] = np.select([~o.liquid, buy, sell], ["SKIP", "BUY", "SELL"], "HOLD")
        print(f"\n[signal] y{h}: config = {best[1:]} (val AUC {best_auc:.4f}); BUY if p_up >= {hi:.4f}, "
              f"SELL if p_down >= {hd:.4f}; liquid evaluation rows = {((o.split == 'evaluation') & o.liquid).sum():,} "
              f"of {(o.split == 'evaluation').sum():,}; cost={cost_bps}bps per trade")
        for split in ("validation", "evaluation"):
            for r in _stats(o[(o.split == split) & o.liquid], cost):
                all_stats.append(dict(horizon=f"y{h}", config="/".join(map(str, best[1:])), hi=hi, hi_down=hd,
                                      split=split, **r))
        o = o.drop(columns="liquid").rename(columns={
            "y": f"y{h}", "d": f"d{h}", "p": f"p_y{h}", "p_down": f"pdown_y{h}", "fwd": f"fwd{h}",
            "signal": f"signal_y{h}", "split": f"split_y{h}"})
        preds = o if preds is None else preds.merge(o, on=["date", "symbol"], how="outer")
    st = pd.DataFrame(all_stats)
    st.to_csv(out_dir / "signal_summary.csv", index=False)
    if preds is not None:
        preds.sort_values(["date", "symbol"]).to_csv(out_dir / "predictions_per_stock_daily.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(st[st.split == "evaluation"].to_string(index=False))
    return st


# ------------------------------------------------------------------ report
def _md(df: pd.DataFrame, cols, fmt="{:.4f}") -> str:
    df = df[cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [fmt.format(x) if isinstance(x, (float, np.floating)) else str(x) for x in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path: Path, info: dict, mt_wf, cmp_wf, cmp_sp, sig) -> None:
    """Every number in this file is read from this run's result tables; nothing is typed in by hand."""
    L = ["# H1 results (auto-generated by main.py)", ""]
    L += ["## Run", ""] + [f"- **{k}**: {v}" for k, v in info.items()] + [""]
    if not info.get("settlement_valid", True):
        L += ["> **Settlement data INVALID** (one constant value per symbol across all dates). Every feature set "
              "containing B was skipped. **H1 cannot be tested for settlement in this run**; only the "
              "fundamentals comparison (A vs A+C) is reported.", ""]
    L += ["## Out-of-sample metrics (walk-forward, pooled)", "",
          _md(mt_wf.sort_values(["horizon", "A_variant", "model", "feature_set"]),
              ["horizon", "model", "A_variant", "feature_set", "accuracy", "precision", "recall", "f1",
               "balanced_acc", "roc_auc", "fold_auc_mean", "fold_auc_std", "majority_acc"]), ""]
    for name, c in (("walk-forward (main test)", cmp_wf), ("paper-style 80/20 split", cmp_sp)):
        L += [f"## Baseline vs enhanced: {name}", ""]
        if c is None or c.empty:
            L += ["No comparisons available.", ""]
            continue
        L += [_md(c, ["horizon", "model", "A_variant", "baseline", "enhanced", "d_acc", "d_acc_ci_lo", "d_acc_ci_hi",
                      "d_f1", "d_auc", "fold_d_auc_mean", "folds_enh_better", "n_folds", "wilcoxon_p",
                      "mcnemar_p", "mcnemar_p_holm", "cohens_g", "enhanced_wins"]), ""]
    L += ["## Verdict (decision rule in evaluate.py docstring)", ""]
    for base, enh, what in PAIRS:
        sub = cmp_wf[(cmp_wf.baseline == base) & (cmp_wf.enhanced == enh)] if len(cmp_wf) else cmp_wf
        if sub is None or sub.empty:
            L.append(f"- **{enh} vs {base}** ({what}): not tested in this run.")
            continue
        wins = int(sub.enhanced_wins.sum())
        L.append(f"- **{enh} vs {base}** ({what}): enhanced wins in {wins} of {len(sub)} model x horizon x baseline "
                 f"combinations; median d_AUC = {sub.d_auc.median():+.4f}, median d_acc = {sub.d_acc.median():+.4f}.")
    L += ["", "H1 (settlement adds predictive value) is supported only if 'A+B vs A' and 'A+B+C vs A+C' win "
          "consistently across models and horizons. A single win among many comparisons is not support.", ""]
    if sig is not None and len(sig):
        ev = sig[sig.split == "evaluation"]
        L += ["## BUY/HOLD/SELL signal (held-out second half of walk-forward predictions)", "",
              "BUY comes from the up model, SELL from a dedicated down model trained on close[t+h] < close[t]. "
              "Signals are given only on liquid stocks (traded all of the last 20 days, median traded value >= Rs 1m). "
              "precision = share that went up (BUY) or down (SELL); flat days are never counted as correct.", "",
              _md(ev, ["horizon", "config", "signal", "n", "share", "precision", "up_share", "flat_share",
                       "down_share", "mean_fwd", "median_fwd", "mean_net_long", "mean_net_short"]), ""]
    L += ["## Limitations and leakage risks", "",
          "- Fundamentals have no publication date; availability is assumed 120 days after each company's fiscal year end (30 Jun or 31 Dec).",
          f"- Settlement for day t is used with a lag of {info.get('settlement_lag')} trading day(s); NCCPL's publication "
          "time is undocumented.",
          "- Stock-days on the same date are correlated, so pooled McNemar p-values are optimistic; the fold-level "
          "Wilcoxon test and the date-cluster bootstrap CI are the more honest guides.",
          "- Weekdays missing from the price file are treated as non-trading days; scrape gaps make a few 'next-day' "
          "labels span two days (no look-ahead, but noisier labels).",
          "- The universe filter uses only past trading activity; it still changes the population relative to "
          "Raza & Akhtar (2024), who predict the KSE-100 index, not individual stocks.",
          "- 5-day labels overlap across consecutive days; the embargo equals the horizon to stop train/test overlap.",
          "- Signal returns ignore market impact and short-sale constraints on PSX; costs are a flat per-trade figure."]
    path.write_text("\n".join(L), encoding="utf-8")
