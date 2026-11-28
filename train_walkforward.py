"""Step 4 (training half): identical models/settings for every feature set; expanding-window
walk-forward with an embargo of `horizon` days between train end and test start, plus one
paper-style chronological 80/20 split."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import features as F

SEED = 42
RF_TREES = 200


def make_model(name: str):
    # class_weight="balanced": the classes are ~38/62 (y1). Without it every model predicts "down" almost
    # always, accuracy ~= majority rate for every feature set, and the McNemar test compares two
    # near-constant predictors. Same weighting for every feature set, so the H1 comparison stays fair.
    imp = ("imp", SimpleImputer(strategy="median"))       # fit on TRAIN rows only (inside Pipeline.fit)
    if name == "logreg":
        return Pipeline([imp, ("sc", StandardScaler()),
                         ("m", LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced"))])
    if name == "rf":
        return Pipeline([imp, ("m", RandomForestClassifier(n_estimators=RF_TREES, max_depth=8, min_samples_leaf=100,
                                                           max_features="sqrt", max_samples=0.5,
                                                           class_weight="balanced", n_jobs=-1, random_state=SEED))])
    if name == "gb":   # sklearn's histogram gradient boosting: same algorithm family, tractable on ~10^5-10^6 rows
        return Pipeline([imp, ("m", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4,
                                                                   min_samples_leaf=100, class_weight="balanced",
                                                                   random_state=SEED))])
    raise ValueError(name)


def feature_sets(variants=("A_full", "A_lean"), include_b: bool = True) -> dict[tuple[str, str], list[str]]:
    """{(A_variant, set_name): columns}. 'B+C' (ablation: drop A) does not depend on the A variant.
    include_b=False drops every set containing settlement (used when the settlement file is invalid)."""
    out = {}
    for v in variants:
        A = F.GROUPS[v]
        out[(v, "A")] = A
        out[(v, "A+C")] = A + F.C_COLS
        if include_b:
            out[(v, "A+B")] = A + F.B_COLS
            out[(v, "A+B+C")] = A + F.B_COLS + F.C_COLS
            out[(v, "B+C")] = F.B_COLS + F.C_COLS
    return out


def make_folds(n_days: int, min_train: int, test_days: int, embargo: int):
    """Expanding window. Train = days < i; test = days in [i+embargo, i+embargo+test_days)."""
    folds, i = [], min_train
    while i + embargo < n_days:
        ts, te = i + embargo, min(i + embargo + test_days, n_days)
        folds.append((i, ts, te))
        i += test_days
    return folds


def split_8020(n_days: int, embargo: int):
    i = int(0.8 * n_days)
    return [(i, i + embargo, n_days)]


def run_config(X: np.ndarray, y: np.ndarray, day_rank: np.ndarray, folds, model: str):
    idx, prob, fid = [], [], []
    for k, (i, ts, te) in enumerate(folds):
        tr = day_rank < i
        tst = (day_rank >= ts) & (day_rank < te)
        if tr.sum() < 500 or tst.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        m = make_model(model).fit(X[tr], y[tr])
        idx.append(np.where(tst)[0])
        prob.append(m.predict_proba(X[tst])[:, 1])
        fid.append(np.full(tst.sum(), k))
    return np.concatenate(idx), np.concatenate(prob).astype(np.float32), np.concatenate(fid)


def run_all(df: pd.DataFrame, models, horizons=(1, 5), min_train=60, test_days=21, variants=("A_full", "A_lean"),
            split_mode="walkforward", include_b: bool = True):
    """Returns {(horizon, model, variant, set): (row_idx, prob, fold_id)}.
    Row indices refer to df; identical across feature sets for a given horizon."""
    n_days = int(df["day_rank"].max()) + 1
    day_rank = df["day_rank"].values
    results, cache = {}, {}
    sets = feature_sets(variants, include_b)
    for h in horizons:
        y = df[f"y{h}"].values.astype(int)
        folds = make_folds(n_days, min_train, test_days, h) if split_mode == "walkforward" else split_8020(n_days, h)
        print(f"[train:{split_mode}] y{h}: {len(folds)} folds over {n_days} days (min_train={min_train}, test_days={test_days}, embargo={h})")
        for model in models:
            for (v, name), cols in sets.items():
                key = (h, model, tuple(cols))
                if key not in cache:
                    t0 = time.time()
                    X = df[cols].values.astype(np.float32)
                    cache[key] = run_config(X, y, day_rank, folds, model)
                    print(f"[train:{split_mode}] y{h} {model:6s} {v}/{name:6s} done in {time.time() - t0:5.0f}s", flush=True)
                results[(h, model, v, name)] = cache[key]
            print(f"[train:{split_mode}] y{h} {model} done")
    return results


def rf_importance(df: pd.DataFrame, cols: list[str], h: int, min_train: int, test_days: int, top=20) -> pd.Series:
    """Impurity importances of a RF fit on all days up to the start of the last test block."""
    n_days = int(df["day_rank"].max()) + 1
    folds = make_folds(n_days, min_train, test_days, h)
    i = folds[-1][0]
    tr = df["day_rank"].values < i
    m = make_model("rf").fit(df.loc[tr, cols].values.astype(np.float32), df.loc[tr, f"y{h}"].values.astype(int))
    imp = pd.Series(m.named_steps["m"].feature_importances_, index=cols).sort_values(ascending=False)
    return imp.head(top)
