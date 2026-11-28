"""Step 0 + 1: inspect, clean and merge the three CSVs into one leak-free panel.

Join key: (date, symbol).  Leakage rules implemented here:
  * fundamentals are attached with merge_asof(direction="backward") on their
    *availability* date (fiscal year end + FUND_LAG_DAYS), never on the fiscal year;
  * missing settlement stays NaN and gets settle_missing=1 (never 0);
  * targets use the NEXT rows of the same symbol, and only if those rows are
    exactly h trading days ahead on the NCCPL trading calendar.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "scraping-files"
PRICE_FILE = DATA_DIR / "psx_historical_data_clean.csv"
SETTLE_FILE = DATA_DIR / "NCCPL_UIN_Settlement.csv"
FUND_FILE = DATA_DIR / "PSX_Stock_Fundamentals_By_Year.csv"

# The fundamentals file has NO publication date -> assume annual figures become public FUND_LAG_DAYS
# after each company's own fiscal year end (30 Jun or 31 Dec, detected per company in load_fundamentals).
FUND_LAG_DAYS = 120
FY_END_YEAR_OFFSET = 0   # 0: row Year=Y is the fiscal year ending 30 Jun Y; 1: it ends 30 Jun Y+1
MIN_ROWS_PER_SYMBOL = 60
# Where returns/targets start: "close" = close of t (default, main results); "open" = open of t+1
# (use with --settlement-lag 0, because day-t settlement is published only after the close of t).
ENTRY = "close"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )


# ----------------------------------------------------------------------------- step 0
def inspect_files() -> None:
    specs = [
        ("PRICES", PRICE_FILE, "Date", None, "SYMBOL", ["SYMBOL", "Date"]),
        ("SETTLEMENT", SETTLE_FILE, "Date", "%d-%m-%Y", "Symbol", ["Symbol", "Date"]),
        ("FUNDAMENTALS", FUND_FILE, None, None, "Symbol", ["Symbol", "Year"]),
    ]
    ranges = {}
    for name, path, dcol, fmt, scol, key in specs:
        raw = pd.read_csv(path, low_memory=False)
        print(f"\n===== {name}: {path.name} =====")
        print("shape:", raw.shape)
        print("dtypes:", {c: str(t) for c, t in raw.dtypes.items()})
        if dcol:
            d = pd.to_datetime(raw[dcol], format=fmt, errors="coerce")
            print(f"date range: {d.min().date()} -> {d.max().date()}  ({d.nunique()} distinct days, {d.isna().sum()} unparsable)")
            ranges[name] = (d.min(), d.max())
        else:
            print(f"Year range: {raw['Year'].min()} -> {raw['Year'].max()}  (NaN years: {raw['Year'].isna().sum()})")
        print("#symbols:", raw[scol].nunique())
        nan = raw.isna().sum()
        print("NaNs:", nan[nan > 0].to_dict() or "none")
        print("duplicate rows:", int(raw.duplicated().sum()), "| duplicate keys", key, ":", int(raw.duplicated(key).sum()))
    lo = max(ranges["PRICES"][0], ranges["SETTLEMENT"][0])
    hi = min(ranges["PRICES"][1], ranges["SETTLEMENT"][1])
    print(f"\nPRICE/SETTLEMENT overlap: {lo.date()} -> {hi.date()}")
    p = set(pd.read_csv(PRICE_FILE, usecols=["SYMBOL"])["SYMBOL"])
    s = set(pd.read_csv(SETTLE_FILE, usecols=["Symbol"])["Symbol"])
    f = set(pd.read_csv(FUND_FILE, usecols=["Symbol"])["Symbol"])
    print(f"symbols: price={len(p)} settle={len(s)} fund={len(f)} | price&settle={len(p & s)} price&fund={len(p & f)}")
    print("Join keys: prices<->settlement on (date, symbol); fundamentals on symbol, as-of availability date.")
    print("Ambiguities: settlement_ratio is taken as 'UIN Percentage Volume' (not Value); fundamentals have no "
          f"publication date -> +{FUND_LAG_DAYS}d after each company's fiscal year end (30 Jun or 31 Dec of 'Year', detected per company); "
          "annual EPS = EPS_Q1+..+EPS_Q4; no leverage column exists in the file.")


# ----------------------------------------------------------------------------- loaders
def _is_right(sym: str, all_syms: set) -> bool:
    """Rights letters trade as <BASE>R, <BASE>R1.., <BASE>BR (e.g. PINLR, OBOYR1, GTECHBR). Only flagged when
    the base symbol itself is listed, so ordinary tickers that merely end in R are kept."""
    m = re.match(r"^(.+?)(B?R\d?)$", sym)
    return bool(m) and m.group(1) in all_syms


def load_prices(verbose: bool = True) -> pd.DataFrame:
    """Clean the scraped daily tables and build a corporate-action-adjusted price series.

    * rights-letter symbols removed (not ordinary shares);
    * stale scrapes removed: whole days whose table is a copy of the previous day (>90% rows identical),
      and single rows identical (O,H,L,C,V,LDCP) to the same stock's previous row;
    * daily return = CLOSE / LDCP - 1. PSX adjusts LDCP for bonus/rights/splits on the ex-date, so this
      return is free of corporate-action jumps. Rows that move more than any PSX price limit allows
      (above 15% of LDCP and above Rs 1.05) are dropped as data errors;
    * adjusted close = forward-chained product of those returns per stock (uses only data <= t).
      open/high/low are rescaled by the same factor; the raw close is kept as close_raw for valuation ratios.
    """
    d = pd.read_csv(PRICE_FILE, dtype=str).rename(columns={
        "SYMBOL": "symbol", "Date": "date", "LDCP": "ldcp", "OPEN": "open", "HIGH": "high",
        "LOW": "low", "CLOSE": "close", "VOLUME": "volume"})
    d["date"] = pd.to_datetime(d["date"])
    k = ["ldcp", "open", "high", "low", "close", "volume"]
    for c in k:
        d[c] = _num(d[c])
    d = d[["symbol", "date"] + k].dropna().drop_duplicates(["symbol", "date"])
    d = d[(d.close > 0) & (d.ldcp > 0) & (d.volume > 0) & (d.high >= d.low) & (d.low > 0)]
    n0 = len(d)

    syms = set(d["symbol"])
    rights = d["symbol"].map(lambda s: _is_right(s, syms))
    d = d[~rights].sort_values(["symbol", "date"])

    same = (d.groupby("symbol")[k].shift() == d[k]).all(axis=1)
    day_share = same.groupby(d["date"]).mean()
    stale_days = day_share[day_share > 0.9].index
    stale = same | d["date"].isin(stale_days)
    d = d[~stale]

    ret = d["close"] / d["ldcp"] - 1
    bad = (d["close"] - d["ldcp"]).abs() > np.maximum(0.15 * d["ldcp"], 1.05)
    d, ret = d[~bad].copy(), ret[~bad]
    if verbose:
        print(f"[prep] price cleaning: {n0:,} rows -> removed rights-letter rows {int(rights.sum()):,} "
              f"({d.symbol.nunique()} equities kept), stale copies {int(stale.sum()):,} "
              f"(incl. {len(stale_days)} whole copied days), beyond-price-limit {int(bad.sum()):,} -> {len(d):,}")

    d["close_raw"] = d["close"]
    adj = (1 + ret).groupby(d["symbol"]).cumprod()
    first_close = d.groupby("symbol")["close"].transform("first") / (1 + ret.groupby(d["symbol"]).transform("first"))
    adj_close = adj * first_close
    factor = adj_close / d["close_raw"]
    d["close"] = adj_close
    for c in ("open", "high", "low"):
        d[c] = d[c] * factor
    return d.drop(columns=["ldcp"]).reset_index(drop=True)


def load_settlement(verbose: bool = False) -> pd.DataFrame:
    """Read the NCCPL file defensively: stray header lines / broken rows (from appends by overlapping scraper
    runs) are dropped, and a (symbol, date) fetched twice is kept once. If the two copies disagree, the
    pair is dropped, because there is no way to tell which one is right."""
    try:
        d = pd.read_csv(SETTLE_FILE, dtype=str)
    except PermissionError as e:
        raise SystemExit(f"Cannot read {SETTLE_FILE.name}: it is open in another program (e.g. Excel). "
                         "Close it and run again.") from e
    d = d.rename(columns={"Date": "date", "Symbol": "symbol", "UIN Percentage Volume": "settlement_ratio",
                          "UIN Percentage Value": "settlement_ratio_value"})
    n0 = len(d)
    d["date"] = pd.to_datetime(d["date"], format="%d-%m-%Y", errors="coerce")
    for c in ("settlement_ratio", "settlement_ratio_value"):
        d[c] = _num(d[c])
    d = d.dropna(subset=["date", "symbol", "settlement_ratio"])
    d = d[(d["settlement_ratio"] >= 0) & (d["settlement_ratio"] <= 100)]
    n_bad = n0 - len(d)
    key = ["symbol", "date"]
    d = d.drop_duplicates(key + ["settlement_ratio", "settlement_ratio_value"])
    conflict = d.duplicated(key, keep=False)
    d = d[~conflict]
    if verbose:
        print(f"[prep] settlement file: {n0:,} rows -> dropped {n_bad} unparsable/out-of-range, "
              f"{int(conflict.sum())} conflicting duplicates -> {len(d):,} rows, {d.date.nunique()} dates")
    return d[["date", "symbol", "settlement_ratio", "settlement_ratio_value"]]


def validate_settlement(min_varying_share: float = 0.5) -> bool:
    """A real settlement series changes from day to day. If most symbols carry one constant value over
    all dates, the file is a repeated snapshot (scraper never changed the date) and B is invalid."""
    s = load_settlement(verbose=True)
    nun = s.groupby("symbol")["settlement_ratio"].nunique()
    share = float((nun > 1).mean())
    ok = share >= min_varying_share
    print(f"[prep] settlement validity: {share:.1%} of {len(nun)} symbols have a time-varying ratio -> "
          + ("OK" if ok else "INVALID (repeated snapshot). Group B is EXCLUDED; H1 for settlement cannot be tested."))
    return ok


def load_fundamentals(verbose: bool = True) -> pd.DataFrame:
    f = pd.read_csv(FUND_FILE).rename(columns={
        "Symbol": "symbol", "Book Value": "bv", "Sales Per Share": "sps", "Cash_Per_Share": "cash_ps",
        "Net Profit Margin": "net_margin", "Gross Profit Margin": "gross_margin"})
    f = f.dropna(subset=["Year"]).copy()
    f["Year"] = f["Year"].astype(int)
    f = f.drop_duplicates(["symbol", "Year"], keep="last").sort_values(["symbol", "Year"]).reset_index(drop=True)
    q = ["EPS_Q1", "EPS_Q2", "EPS_Q3", "EPS_Q4"]

    # Fiscal-year end per company, read from the file itself. The source shows the latest ~6 years as of the
    # scrape (Nov 2026). A June-FY company has either a next-year row (only Q1 of FY Jul 2026-Jun 2027 out) or
    # a complete latest year; a December-FY company's latest year has Q4 = 0 (Oct-Dec not reported yet).
    # Anything not clearly June gets the December (later) date, so it can only be late, never early.
    top = f["Year"].max()
    last = f.loc[f.groupby("symbol")["Year"].idxmax()].set_index("symbol")
    complete = last[q].notna().all(axis=1) & (last[q] != 0).all(axis=1)
    june = set(last.index[(last["Year"] == top) | (complete & (last["Year"] == top - 1))])
    f["fy_end"] = np.where(f["symbol"].isin(june), "Jun", "Dec")

    # Placeholder zeros: in each company's latest year, quarters not yet reported are 0.00 -> missing.
    is_last = f.index.isin(f.groupby("symbol")["Year"].idxmax())
    vals = f[q].to_numpy(dtype=float)
    for i in np.where(is_last)[0]:
        row = vals[i]
        k = 4
        while k > 0 and (row[k - 1] == 0 or np.isnan(row[k - 1])):
            k -= 1
        row[k:] = np.nan
    vals[(vals == 0).all(axis=1)] = np.nan             # four exact zeros = no data, not zero earnings
    f[q] = vals
    # Banks and some others have no "sales": the source fills 0.00 -> missing, not zero.
    no_sales = f["sps"] == 0
    f.loc[no_sales, ["sps", "net_margin", "gross_margin"]] = np.nan

    f["eps_annual"] = f[q].sum(axis=1, min_count=4)          # annual EPS = sum of the four quarters
    f["roe"] = f["eps_annual"] / f["bv"].where(f["bv"] > 0)
    prev = f[["symbol", "Year", "eps_annual", "sps"]].copy()
    prev["Year"] += 1
    f = f.merge(prev, on=["symbol", "Year"], how="left", suffixes=("", "_prev"))
    f["eps_chg_bv"] = (f["eps_annual"] - f["eps_annual_prev"]) / f["bv"].where(f["bv"] > 0)
    f["sales_growth"] = f["sps"] / f["sps_prev"].where(f["sps_prev"] > 0) - 1
    # Row "Year" Y = the fiscal year that ENDS in Y: 30 Jun Y for June-FY companies (PRL's 2027 row holds only
    # Q1 = Jul-Sep 2026), 31 Dec Y for December-FY companies (HBL 2026 has Q1-Q3, Q4 = 0 in Nov 2026).
    # Annual figures are used only FUND_LAG_DAYS after that year end.
    fy_end = np.where(f["fy_end"] == "Jun",
                      pd.to_datetime((f["Year"] + FY_END_YEAR_OFFSET).astype(str) + "-06-30"),
                      pd.to_datetime(f["Year"].astype(str) + "-12-31"))
    f["avail_date"] = pd.to_datetime(fy_end) + pd.Timedelta(days=FUND_LAG_DAYS)
    cols = ["symbol", "avail_date", "eps_annual", "bv", "sps", "cash_ps", "net_margin",
            "gross_margin", "roe", "eps_chg_bv", "sales_growth"]
    feat = cols[2:]
    if verbose:
        print(f"[prep] fundamentals: {len(june)} June-FY and {f.loc[f.fy_end == 'Dec', 'symbol'].nunique()} "
              f"December-FY (or unclear -> later date) companies; usable {FUND_LAG_DAYS} days after FY end")
    return f.dropna(subset=feat, how="all")[cols].sort_values("avail_date")


# ----------------------------------------------------------------------------- merge
def build_panel() -> pd.DataFrame:
    p, s, f = load_prices(), load_settlement(), load_fundamentals()

    # Trading calendar = days present in the price file. (The NCCPL file lists every weekday incl. holidays,
    # so it is not a trading calendar.) Weekdays missing from the price file are either holidays or scrape
    # gaps; they cannot be told apart here, so they are reported and treated as non-trading days.
    cal = np.sort(p["date"].unique())
    day_index = {d: i for i, d in enumerate(cal)}
    p["di"] = p["date"].map(day_index).astype(int)
    missing_wd = len(pd.bdate_range(cal[0], cal[-1]).difference(pd.DatetimeIndex(cal)))
    print(f"[prep] trading calendar: {len(cal)} days with prices; {missing_wd} weekdays in range have no prices "
          "(holidays + scrape gaps; ~20-25 holidays/year expected)")

    panel = p.merge(s, on=["date", "symbol"], how="left")
    panel["settle_missing"] = panel["settlement_ratio"].isna().astype(int)   # NaN kept, never 0

    panel = panel.sort_values("date")
    panel = pd.merge_asof(panel, f, left_on="date", right_on="avail_date", by="symbol", direction="backward")
    panel["fund_missing"] = panel["eps_annual"].isna().astype(int)
    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

    cnt = panel.groupby("symbol")["date"].transform("size")
    panel = panel[cnt >= MIN_ROWS_PER_SYMBOL].reset_index(drop=True)
    return add_targets(panel)


def add_targets(panel: pd.DataFrame) -> pd.DataFrame:
    """Close[t+h] is the last known close as of t+h (a stock that does not trade that day is unchanged),
    so a label never depends on whether the stock trades in the future. Days with no price file at all
    (scrape gaps) give NaN targets instead of a fake 'flat'."""
    d0, d1 = int(panel["di"].min()), int(panel["di"].max())
    wide = panel.pivot(index="di", columns="symbol", values="close").reindex(range(d0, d1 + 1))
    scraped = wide.index.isin(panel["di"].unique())
    filled = wide.ffill()
    filled.loc[~scraped] = np.nan
    rows = (panel["di"] - d0).values
    cols = wide.columns.get_indexer(panel["symbol"])
    if ENTRY == "open":
        # Entry at the NEXT trading day's open (for features that become public only after the close of t,
        # e.g. same-day settlement). No valid next-day open (stock did not trade / bad open) -> NaN target.
        piv = {k: panel.pivot(index="di", columns="symbol", values=k).reindex(range(d0, d1 + 1))
               for k in ("open", "high", "low")}
        o, hi, lo = (piv[k].shift(-1).values[rows, cols] for k in ("open", "high", "low"))
        base = np.where((o > 0) & (o >= lo * 0.999) & (o <= hi * 1.001), o, np.nan)
    else:
        base = panel["close"].values
    for h in (1, 5):
        fut = filled.shift(-h).values[rows, cols]
        fut = np.where(np.isnan(base), np.nan, fut)
        panel[f"fwd{h}"] = fut / base - 1
        panel[f"y{h}"] = np.where(np.isnan(fut), np.nan, (fut > base).astype(float))
        # down target for the SELL model: strictly lower close (flat days are neither up nor down)
        panel[f"d{h}"] = np.where(np.isnan(fut), np.nan, (fut < base).astype(float))
    return panel


def summarize(panel: pd.DataFrame, label: str = "") -> None:
    print(f"\n[prep] {label} rows={len(panel):,} stocks={panel.symbol.nunique()} days={panel.date.nunique()} "
          f"({panel.date.min().date()} -> {panel.date.max().date()})")
    print(f"[prep] settlement missing: {panel.settle_missing.mean():.1%} | fundamentals missing: {panel.fund_missing.mean():.1%}")
    for h in (1, 5):
        y = panel[f"y{h}"].dropna()
        flat = (panel[f"fwd{h}"].dropna() == 0).mean()
        print(f"[prep] y{h}: n={len(y):,} up={y.mean():.3f} down={1 - y.mean():.3f} | zero-return (labelled 0) share={flat:.3f}")
