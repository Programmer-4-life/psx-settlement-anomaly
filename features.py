"""Step 3: feature groups A_full / A_lean (technical), B (settlement), C (fundamentals).

Everything at row t uses data <= t of the same symbol (rolling / ewm / shift(+k) only).
No global scaling; scale-free versions of price-unit indicators are divided by Close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# NCCPL's publication time for day t is not documented. Default = 1 trading day lag (conservative: the
# value used at the close of t is the one for t-1). Use --settlement-lag 0 only if it is public before the close of t.
SETTLEMENT_LAG = 1
# Universe filter (past data only): the stock must have traded on >= this share of the last 20 trading days.
# Removes illiquid names whose "next-day direction" is mostly a no-trade flat (labelled 0).
LIQ_WINDOW, LIQ_MIN_TRADE_FRAC = 20, 0.8
# Signal universe (stricter, used only for BUY/SELL, not for training): traded on EVERY one of the last
# 20 trading days AND median daily traded value over those days >= Rs 1 million. Removes stocks whose
# "next day" is often flat because nobody trades them. Past data only.
SIGNAL_MIN_VALUE = 1_000_000

A_BASE = ["pct_k", "pct_d", "roc", "pct_r", "momentum", "disp5", "disp14", "oscp", "cci", "rsi",
          "pp", "s1", "s2", "r1", "r2", "ema", "wma", "bb_upper", "bb_lower", "macd", "macd_signal",
          "atr", "obv_z", "chaikin_z", "mfi"] + [f"dow_{i}" for i in range(5)] + [f"wom_{i}" for i in range(1, 6)]
# Candle + volume of day t (the price part of the settlement rule). They are technical, so they go into A:
# the baseline gets them too, and any A -> A+B gain must come from settlement alone.
CANDLE = ["clv_day", "body_day", "rel_vol20", "day_up"]
A_FULL = A_BASE + CANDLE
A_LEAN = ["pct_r", "momentum", "disp5", "disp14", "chaikin_z", "pct_k", "pct_d", "rsi", "macd", "atr"] + CANDLE
B_COLS = ["settlement_ratio", "settle_chg1", "settle_mean20", "settle_std20", "settle_z20",
          "settle_x_vol", "settle_price_div", "settle_missing"]
C_COLS = ["eps_chg_bv", "sales_growth", "net_margin", "gross_margin", "roe",
          "earn_yield", "book_to_price", "sales_to_price", "cash_yield", "fund_missing"]
GROUPS = {"A_full": A_FULL, "A_lean": A_LEAN, "B": B_COLS, "C": C_COLS}


def _z(s: pd.Series, w: int = 20, minp: int = 10) -> pd.Series:
    sd = s.rolling(w, min_periods=minp).std()
    return (s - s.rolling(w, min_periods=minp).mean()) / sd.where(sd > 0)


def _tech(g: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = g["close"], g["high"], g["low"], g["volume"]
    o = pd.DataFrame(index=g.index)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    rng = (hh - ll).where(hh > ll)
    o["pct_k"] = 100 * (c - ll) / rng
    o["pct_d"] = o["pct_k"].rolling(3).mean()
    o["pct_r"] = -100 * (hh - c) / rng
    o["roc"] = 100 * (c / c.shift(10) - 1)
    o["momentum"] = (c - c.shift(10)) / c
    sma5, sma10, sma14 = c.rolling(5).mean(), c.rolling(10).mean(), c.rolling(14).mean()
    o["disp5"], o["disp14"] = 100 * c / sma5, 100 * c / sma14
    o["oscp"] = (sma5 - sma10) / c
    tp = (h + l + c) / 3
    md = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    o["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * md.where(md > 0))
    d = c.diff()
    au = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ad = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    o["rsi"] = np.where(ad == 0, 100.0, 100 - 100 / (1 + au / ad.where(ad > 0)))
    o.loc[au.isna(), "rsi"] = np.nan
    o["pp"] = tp / c
    o["s1"], o["r1"] = (2 * tp - h) / c, (2 * tp - l) / c
    o["s2"], o["r2"] = (tp - (h - l)) / c, (tp + (h - l)) / c
    o["ema"] = c.ewm(span=10, adjust=False, min_periods=10).mean() / c
    w = np.arange(1, 11)
    o["wma"] = c.rolling(10).apply(lambda x: (x * w).sum() / w.sum(), raw=True) / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    o["bb_upper"], o["bb_lower"] = (m20 + 2 * s20) / c, (m20 - 2 * s20) / c
    macd = c.ewm(span=12, adjust=False, min_periods=12).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    o["macd"] = macd / c
    o["macd_signal"] = macd.ewm(span=9, adjust=False, min_periods=9).mean() / c
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    o["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c
    o["obv_z"] = _z((np.sign(d).fillna(0) * v).cumsum())
    clv = ((c - l) - (h - c)) / (h - l).where(h > l)
    adl = (clv.fillna(0) * v).cumsum()
    o["chaikin_z"] = _z(adl.ewm(span=3, adjust=False).mean() - adl.ewm(span=10, adjust=False).mean())
    rmf = tp * v
    pos = rmf.where(tp > tp.shift(), 0.0).rolling(14).sum()
    neg = rmf.where(tp < tp.shift(), 0.0).rolling(14).sum()
    o["mfi"] = np.where(neg == 0, 100.0, 100 - 100 / (1 + pos / neg.where(neg > 0)))
    o.loc[pos.isna(), "mfi"] = np.nan
    # helper columns for explore / settlement block
    o["ret1"], o["ret5"] = c.pct_change(), c / c.shift(5) - 1
    o["volume_z20"] = _z(np.log1p(v))
    # candle of day t: where the close sits in the day's range, body size, volume vs own past 20-day median
    op = g["open"].where((g["open"] > 0) & (g["open"] >= l * 0.999) & (g["open"] <= h * 1.001))
    day_rng = (h - l).where(h > l)
    o["clv_day"] = (c - l) / day_rng
    o["body_day"] = (c - op) / day_rng
    o["rel_vol20"] = np.log(v / v.shift(1).rolling(20, min_periods=10).median())
    o["day_up"] = (c > c.shift()).astype(float).where(c.shift().notna())
    return o


def _settle(g: pd.DataFrame, lag: int) -> pd.DataFrame:
    r = g["settlement_ratio"].shift(lag) if lag else g["settlement_ratio"]
    o = pd.DataFrame(index=g.index)
    o["settlement_ratio"] = r
    o["settle_chg1"] = r.diff()
    o["settle_mean20"] = r.rolling(20, min_periods=10).mean()
    o["settle_std20"] = r.rolling(20, min_periods=10).std()
    o["settle_z20"] = _z(r)
    o["settle_x_vol"] = r / 100 * np.log1p(g["volume"])
    return o


def build_features(panel: pd.DataFrame, lag: int = SETTLEMENT_LAG) -> pd.DataFrame:
    parts = []
    for _, g in panel.groupby("symbol", sort=False):
        parts.append(pd.concat([_tech(g), _settle(g, lag)], axis=1))
    f = pd.concat(parts).loc[panel.index]
    df = pd.concat([panel.drop(columns=["settlement_ratio"]), f], axis=1)
    # price-vs-settlement divergence: concentration unusually high while 5d price barely moved
    df["settle_price_div"] = ((df["settle_z20"] > 1) & (df["ret5"].abs() < 0.01)).astype(float)
    df.loc[df["settle_z20"].isna(), "settle_price_div"] = np.nan
    # calendar categoricals (no sample means)
    dow, wom = df["date"].dt.dayofweek, (df["date"].dt.day - 1) // 7 + 1
    for i in range(5):
        df[f"dow_{i}"] = (dow == i).astype(float)
    for i in range(1, 6):
        df[f"wom_{i}"] = (wom == i).astype(float)
    # fundamentals (valuation vs *current* close, fundamentals as-of publication date)
    c = df["close_raw"]          # per-share fundamentals are compared with the unadjusted market price
    df["earn_yield"] = (df["eps_annual"] / c).clip(-2, 2)
    df["book_to_price"] = (df["bv"] / c).clip(-10, 20)
    df["sales_to_price"] = (df["sps"] / c).clip(0, 50)
    df["cash_yield"] = (df["cash_ps"] / c).clip(-5, 20)
    df["net_margin"] = df["net_margin"].clip(-200, 200)
    df["gross_margin"] = df["gross_margin"].clip(-200, 200)
    df["roe"] = df["roe"].clip(-2, 2)
    df["eps_chg_bv"] = df["eps_chg_bv"].clip(-2, 2)
    df["sales_growth"] = df["sales_growth"].clip(-1, 5)
    for col in A_FULL + B_COLS + C_COLS:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    df["trade_frac20"] = _trade_frac(df)
    value = df["close_raw"] * df["volume"]
    df["value_med20"] = value.groupby(df["symbol"]).transform(lambda s: s.rolling(LIQ_WINDOW, min_periods=LIQ_WINDOW).median())
    df["signal_liquid"] = ((df["trade_frac20"] >= 1.0) & (df["value_med20"] >= SIGNAL_MIN_VALUE)).astype(int)
    return df


def _trade_frac(df: pd.DataFrame) -> pd.Series:
    """Share of the last LIQ_WINDOW trading days (incl. t) on which the stock traded. Uses only days <= t."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("symbol", sort=False):
        di = g["di"].values
        left = np.searchsorted(di, di - LIQ_WINDOW + 1, side="left")
        out.loc[g.index] = (np.arange(len(di)) - left + 1) / LIQ_WINDOW
    # the first LIQ_WINDOW days of the sample cannot be judged
    out[df["di"] < df["di"].min() + LIQ_WINDOW - 1] = np.nan
    return out


def eligible(df: pd.DataFrame, min_trade_frac: float = LIQ_MIN_TRADE_FRAC) -> pd.DataFrame:
    """Rows usable by every feature set: full technical warm-up, both targets known, and the stock
    liquid by PAST data (trade_frac20). B and C may be NaN (imputed in-pipeline with train-only medians
    + missing flags)."""
    # candle columns may be NaN on a no-range day (high == low); the in-pipeline imputer fills them
    ok = (df[A_BASE].notna().all(axis=1) & df[["y1", "y5", "d1", "d5"]].notna().all(axis=1)
          & (df["trade_frac20"] >= min_trade_frac))
    out = df[ok].sort_values(["date", "symbol"]).reset_index(drop=True)
    out["day_rank"] = out["date"].rank(method="dense").astype(int) - 1
    return out
