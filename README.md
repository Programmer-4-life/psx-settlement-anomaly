# Do NCCPL settlement features improve PSX stock direction prediction? (Thesis 1, H1)

MS Artificial Intelligence thesis, FAST-NUCES Karachi. Muhammad Abdullah (25K-7636), supervisor Miss Rubab Jaffar.

Full thesis: *A Multi-Agent AI Framework for Settlement-Aware Anomaly Detection and Automated Equity Research on the Pakistan Stock Exchange*. This repository covers **Thesis 1, hypothesis H1**: does adding NCCPL UIN-wise settlement features to the technical indicators of Raza & Akhtar (2024) improve next-day and next-week direction prediction of individual PSX stocks? The multi-agent system (H2) is Thesis 2.

## Result (final run, `results_v4_full/`)

- Modelling set: 300,157 stock-days, 568 stocks, 882 trading days (21 Jul 2022 – 30 Oct 2026).
- 30-fold expanding walk-forward; 243,995 out-of-sample next-day predictions.
- Settlement raised ROC-AUC in 24 of 24 settlement comparisons (Wilcoxon over folds significant in 21).
- Strict pre-registered rule: A → A+B passed 6/12, A+C → A+B+C passed 3/12. Median ΔAUC +0.0045.
- Best next-day model: gradient boosting, A_lean, AUC 0.5650 → 0.5727.
- Yearly fundamentals add nothing at 1–5 day horizons (0/12).
- **Verdict: H1 partly supported** — a small, consistent gain in ranking quality.

Start with `results_v4_full/h1_report.md`; every number in it is written by the code.

## Run it

```
pip install -r requirements.txt
python main.py --out results_v4_full      # full run, about 8.4 hours on a laptop
python main.py --quick                    # fast check: logreg + rf, A_lean, 63-day test blocks
streamlit run app.py                      # jury dashboard (reads results_v4_full)
```

Useful options: `--models logreg rf gb`, `--settlement-lag 0|1`, `--entry close|open`, `--cost-bps 50`, `--skip-inspect`.

## Pipeline

| Module | Step |
|---|---|
| `data_prep.py` | Inspect, clean and merge prices, settlement and fundamentals; build targets y1, y5 (and d1, d5 for SELL) |
| `features.py` | Feature groups A_full (39), A_lean (14), B settlement (8), C fundamentals (10); liquidity filters |
| `explore.py` | Descriptive tercile analysis of settlement z-score vs next-day returns (no ML) |
| `train_walkforward.py` | Logistic regression, random forest, histogram gradient boosting; walk-forward and 80/20 split |
| `evaluate.py` | Metrics, McNemar + Holm, Wilcoxon over folds, date-cluster bootstrap, ablation, BUY/HOLD/SELL signals, report |
| `main.py` | Runs all steps and writes the results folder |
| `app.py` | Streamlit dashboard for the jury |

## Data (`scraping-files/`)

| Script | Output | Source |
|---|---|---|
| `psx-scraper.py` | `psx_historical_data_clean.csv` | PSX Data Portal, daily OHLCV |
| `uin-settlement.py` | `NCCPL_UIN_Settlement.csv` | NCCPL Sett Info – UIN wise (one request per date, reply date checked) |
| `psx-fundamental-all-shares.py` | `PSX_Stock_Fundamentals_By_Year.csv` | SCSTrade company snapshot |

Each scraper resumes from the last saved date. The settlement file is checked automatically before modelling: if the ratio does not vary over time (a repeated snapshot), group B is excluded.

## Key design choices

- **Settlement ratio** = UIN settlement volume ÷ trade volume × 100 (`UIN Percentage Volume`). Lagged one trading day, because the day-t file is published after the close.
- **Fundamentals** are used 120 days after each company's fiscal-year end (June or December, detected per company).
- **Trading calendar** = days present in the price file. Missing values stay NaN with a flag and are median-imputed inside each training fold.
- **Targets**: y1 = close(t+1) > close(t), y5 = close(t+5) > close(t); unchanged counts as "not up".
- **Walk-forward**: first train 252 days, test blocks of 21 days, embargo equal to the horizon; imputers and scalers fitted on training rows only.
- **Decision rule** (fixed before the final run): McNemar with Holm p < 0.05 and enhanced model right more often, mean fold ΔAUC > 0, and Wilcoxon over folds p < 0.05.

## Other folders

- `results_experiments/label_demo.csv` — same 27 base-paper inputs with a same-day vs next-day target (80/20 split), explaining the gap to the base paper's 85%.
- `h1 docs/` — Thesis 1 report, poster, meeting log, jury presentation and defence guide.

## Limitations

The gain is small; the data covers about four years; NCCPL and fundamentals publication times are assumptions; same-day stock rows are correlated (handled with fold-level tests); signal returns use a flat 50 bps cost and ignore market impact and short-selling limits.
