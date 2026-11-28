"""Step 2: descriptive bucket analysis (no ML).

Per-symbol rolling-20 z-scores of volume and settlement ratio -> pooled terciles (low/mid/high)
x same-day price direction (up/down) -> mean forward 1d / 5d return and counts, with tests.
Caveat: terciles use pooled cut-offs from the whole sample (fine for description, NOT used by any model).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

LABELS = ["low", "mid", "high"]


def _holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m, out, run = len(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def run_explore(df: pd.DataFrame, out_dir: Path) -> None:
    if df["settle_z20"].notna().sum() == 0:
        print("[explore] SKIPPED: settlement z-scores are all NaN (settlement series is constant per symbol -> invalid data).")
        return
    d = df.dropna(subset=["settle_z20", "volume_z20", "ret1", "fwd1", "fwd5"]).copy()
    d = d[d["ret1"] != 0]
    d["dir"] = np.where(d["ret1"] > 0, "up", "down")
    d["settle_b"] = pd.qcut(d["settle_z20"], 3, labels=LABELS)
    d["vol_b"] = pd.qcut(d["volume_z20"], 3, labels=LABELS)
    # market-adjusted forward returns: remove the same-day cross-sectional mean (common market move)
    for h in (1, 5):
        d[f"adj{h}"] = d[f"fwd{h}"] - d.groupby("date")[f"fwd{h}"].transform("mean")
    print(f"\n[explore] rows used: {len(d):,} ({d.symbol.nunique()} stocks, {d.date.nunique()} days)")

    rows, tests = [], []
    for var, bcol in [("settlement_z20", "settle_b"), ("volume_z20", "vol_b")]:
        for direction in ("up", "down"):
            sub = d[d["dir"] == direction]
            for b in LABELS:
                s = sub[sub[bcol] == b]
                rows.append(dict(variable=var, price_dir=direction, bucket=b, n=len(s),
                                 mean_fwd1=s.fwd1.mean(), mean_fwd5=s.fwd5.mean(),
                                 mean_adj1=s.adj1.mean(), mean_adj5=s.adj5.mean()))
            for h in (1, 5):
                for kind in ("fwd", "adj"):
                    col = f"{kind}{h}"
                    groups = [sub.loc[sub[bcol] == b, col].values for b in LABELS]
                    f_p = stats.f_oneway(*groups).pvalue
                    t = stats.ttest_ind(groups[2], groups[0], equal_var=False)
                    tests.append(dict(variable=var, price_dir=direction, target=col, anova_p=f_p,
                                      welch_high_minus_low=groups[2].mean() - groups[0].mean(), welch_p=t.pvalue))
    table = pd.DataFrame(rows)
    tt = pd.DataFrame(tests)
    tt["anova_p_holm"] = _holm(tt["anova_p"].tolist())
    tt["significant_holm_5pct"] = tt["anova_p_holm"] < 0.05
    table.to_csv(out_dir / "bucket_table.csv", index=False)
    tt.to_csv(out_dir / "bucket_tests.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.5f}".format):
        print(table.to_string(index=False))
        print("\n[explore] tests (Holm-adjusted across all %d ANOVAs):" % len(tt))
        print(tt.to_string(index=False))

    # 3x3 heatmap settlement x volume, fwd5 market-adjusted, up vs down days
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, direction in zip(axes, ("up", "down")):
        sub = d[d["dir"] == direction]
        pv = sub.pivot_table(index="settle_b", columns="vol_b", values="adj5", aggfunc="mean", observed=False).reindex(index=LABELS, columns=LABELS)
        cnt = sub.pivot_table(index="settle_b", columns="vol_b", values="adj5", aggfunc="size", observed=False).reindex(index=LABELS, columns=LABELS)
        lim = np.nanmax(np.abs(pv.values)) or 1e-9
        im = ax.imshow(pv.values, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{pv.values[i, j] * 100:.2f}%\nn={int(cnt.values[i, j])}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("volume z-20 tercile")
        ax.set_ylabel("settlement z-20 tercile")
        ax.set_title(f"price {direction} day: mean mkt-adj fwd5")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "bucket_heatmap.png", dpi=150)
    plt.close(fig)

    sig = tt[(tt.variable == "settlement_z20") & tt.significant_holm_5pct]
    if sig.empty:
        print("\n[explore] VERDICT: no settlement-tercile difference in forward returns survives Holm correction -> "
              "no reliable descriptive relationship (treat any raw p<0.05 as noise/multiple testing).")
    else:
        print("\n[explore] VERDICT: these settlement comparisons survive Holm correction (still pooled stock-days, "
              "so p-values are optimistic):\n", sig.to_string(index=False))
