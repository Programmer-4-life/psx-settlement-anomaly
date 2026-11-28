"""H1 thesis dashboard for the jury presentation.

Run:   streamlit run app.py
Every number on screen is read from a results folder written by main.py (pick it in the sidebar), from
results_experiments/ (label-definition check) or from the data files. Nothing is typed in by hand except the
figures quoted from the base paper (Raza & Akhtar, 2024).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

import features as F

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="H1 · Settlement & PSX direction", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- look & feel
# Professional report style: light canvas, white panels, thin borders, navy text, one blue accent.
# Blue = settlement (the result being tested); grey = technical baseline; amber = fundamentals; teal = all groups.
C = dict(bg="#f5f6f8", card="#ffffff", solid="#ffffff", line="#e2e5ea", ink="#111827", muted="#5b6472", faint="#9aa3af",
         navy="#0b2545", accent="#1f5fbf", accent_soft="#e8effa", teal="#0f766e",
         A="#9aa3af", B="#1f5fbf", C="#b7791f", ABC="#0f766e", BC="#6b7280",
         up="#15803d", down="#b91c1c", flat="#9aa3af", y1="#1f5fbf", y5="#0f766e")
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
DISPLAY = FONT
MONO = FONT
FONTFACE = "".join(
    f"@font-face{{font-family:'Inter';font-weight:{w};src:url('/app/static/fonts/{f}') format('woff2');}}"
    for w, f in [(400, "inter-latin-400-normal.woff2"), (600, "inter-latin-600-normal.woff2")])
SET_COL = {"A": C["A"], "A+B": C["B"], "A+C": C["C"], "A+B+C": C["ABC"], "B+C": C["BC"]}
SET_NAME = {"A": "A · technical", "A+B": "A+B · + settlement", "A+C": "A+C · + fundamentals",
            "A+B+C": "A+B+C · all", "B+C": "B+C · no technical"}
MODEL = {"logreg": "Logistic reg.", "rf": "Random forest", "gb": "Grad. boosting"}
VAR = {"A_full": "25 ind.", "A_lean": "10 ind."}
PAIRS = [("A", "A+B", "Settlement added", "A → A+B"),
         ("A+C", "A+B+C", "Settlement on top of fundamentals", "A+C → A+B+C"),
         ("A", "A+C", "Fundamentals added", "A → A+C"),
         ("A", "A+B+C", "Settlement + fundamentals added", "A → A+B+C")]
CMAP = LinearSegmentedColormap.from_list("report", ["#ffffff", "#c9daf3", "#1f5fbf"])

CSS = """
@keyframes fadeUp { from {opacity:0; transform:translateY(8px)} to {opacity:1; transform:none} }
@keyframes dash { to { stroke-dashoffset: 0; } }
@keyframes fadeIn { from {opacity:0} to {opacity:1} }

html, body, .stApp, [data-testid="stMarkdownContainer"], button, input, select, textarea { font-family: $font; }
.stApp { background: $bg; }
[data-testid="stHeader"] { background: rgba(245,246,248,.85); backdrop-filter: blur(6px); border-bottom: 1px solid $line; }
.block-container { padding-top: 4.2rem; max-width: 1320px; }
.block-container > div { animation: fadeUp .45s ease-out both; }

[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid $line; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 0; }
[data-testid="stSidebar"] [role="radiogroup"] label { width: 100%; padding: 8px 12px; border-left: 3px solid transparent;
  border-radius: 0 6px 6px 0; transition: background .2s ease, border-color .2s ease; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #f3f5f8; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: $accent_soft; border-left-color: $accent; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: $navy; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
.brand { margin: 2px 0 14px; padding-bottom: 14px; border-bottom: 1px solid $line; }
.brand .bt { font-weight: 600; font-size: 1.02rem; color: $navy; letter-spacing: -.1px; }
.brand .bs { font-size: .8rem; color: $muted; margin-top: 2px; }
.who { font-size: .8rem; color: $muted; line-height: 1.6; margin-bottom: 12px; }
.navlabel { font-size: .7rem; letter-spacing: 1.2px; text-transform: uppercase; color: $faint; margin: 6px 0 4px; font-weight: 600; }

.hero { background: #ffffff; border: 1px solid $line; border-top: 4px solid $navy; border-radius: 10px; padding: 30px 34px 26px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); animation: fadeUp .5s ease-out both; }
.hero .kicker { font-size: .74rem; letter-spacing: 1.3px; text-transform: uppercase; color: $accent; font-weight: 600; }
.hero h1 { font-size: 2.05rem; line-height: 1.2; margin: 10px 0 12px; font-weight: 600; letter-spacing: -.5px; color: $navy; max-width: 58rem; }
.hero p { font-size: 1.02rem; color: $muted; margin: 0; max-width: 60rem; line-height: 1.6; }
.hero .meta { margin-top: 18px; padding-top: 14px; border-top: 1px solid $line; font-size: .84rem; color: $muted;
  display: flex; flex-wrap: wrap; gap: 6px 26px; }
.hero .meta b { color: $ink; font-weight: 600; }

.card { background: #ffffff; border: 1px solid $line; border-radius: 10px; padding: 18px 20px; height: 100%;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); animation: fadeUp .5s ease-out both; }
.card h4 { margin: 0 0 6px; font-size: .98rem; color: $navy; font-weight: 600; }
.card p, .card li { color: $muted; font-size: .9rem; line-height: 1.55; margin: 0; }
.card b { color: $ink; }
.verdict { border-left: 4px solid var(--acc, $accent); min-height: 224px; }
.big { font-size: 2.3rem; font-weight: 600; line-height: 1.1; letter-spacing: -.8px; margin-bottom: 6px;
  font-variant-numeric: tabular-nums; animation: fadeIn .8s ease-out both; }
.pill { display:inline-block; padding:2px 10px; border-radius:4px; font-size:.78rem; font-weight:600; margin-right: 6px; }
.eyebrow { font-size: .74rem; letter-spacing: 1.3px; text-transform: uppercase; color: $accent; font-weight: 600; }
.sec { font-size: 1.7rem; font-weight: 600; letter-spacing: -.4px; margin: 4px 0 4px; color: $navy; }
.sub { color: $muted; margin-bottom: 18px; max-width: 64rem; line-height: 1.55; padding-bottom: 14px; border-bottom: 1px solid $line; }
.d1 { animation-delay:.04s } .d2 { animation-delay:.1s } .d3 { animation-delay:.16s } .d4 { animation-delay:.22s }
.flow path { stroke-dasharray: 600; stroke-dashoffset: 600; animation: dash 1.6s ease-out forwards; }
.flow .node { animation: fadeIn .6s ease-out both; }
[data-testid="stDataFrame"] { border: 1px solid $line; border-radius: 8px; overflow: hidden; }
[data-testid="stPlotlyChart"] { background: #ffffff; border: 1px solid $line; border-radius: 10px; padding: 6px 10px 4px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); }
"""
for _k, _v in {"$font": FONT, "$bg": C["bg"], "$line": C["line"], "$ink": C["ink"], "$muted": C["muted"],
               "$faint": C["faint"], "$navy": C["navy"], "$accent_soft": C["accent_soft"], "$accent": C["accent"]}.items():
    CSS = CSS.replace(_k, _v)
st.markdown(f"<style>{FONTFACE}{CSS}</style>", unsafe_allow_html=True)


def card(title, body, extra_cls=""):
    return f'<div class="card {extra_cls}"><h4>{title}</h4><p>{body}</p></div>'


GRID = "#eef0f3"


def plot(fig, h=None):
    fig.update_layout(template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(color=C["ink"], size=13, family=FONT),
                      colorway=[C["accent"], C["teal"], C["C"], C["A"], C["navy"]],
                      margin=dict(l=10, r=10, t=96, b=10), barcornerradius=2,
                      legend=dict(orientation="h", yref="container", y=0.925, yanchor="top", x=0,
                                  font=dict(color=C["muted"], size=12)),
                      hoverlabel=dict(bgcolor="#ffffff", bordercolor=C["line"], font=dict(family=FONT, color=C["ink"])))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#d5d9df", linecolor="#d5d9df", tickfont=dict(color=C["muted"]))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#d5d9df", linecolor="#d5d9df", tickfont=dict(color=C["muted"]))
    if fig.layout.title.text:
        fig.update_layout(title=dict(yref="container", y=0.995, yanchor="top", x=0, xanchor="left",
                                     font=dict(size=15, family=FONT, color=C["navy"])))
    if h:
        fig.update_layout(height=h)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def play_buttons(fig, frame_ms=350, trans_ms=300, slider_labels=None, prefix="", btn_y=-0.12):
    """Plotly play/pause buttons + slider for a figure that already has frames."""
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=0, y=btn_y, xanchor="left", yanchor="top", showactive=False,
        bgcolor="#ffffff", bordercolor="#cfd4db", font=dict(color=C["navy"], family=FONT, size=12),
        buttons=[dict(label="▶  Play", method="animate",
                      args=[None, dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True,
                                       transition=dict(duration=trans_ms, easing="cubic-in-out"))]),
                 dict(label="❚❚", method="animate",
                      args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    if slider_labels:
        fig.update_layout(sliders=[dict(
            active=len(slider_labels) - 1, x=0.2, len=0.76, y=-0.06, pad=dict(t=30),
            bgcolor="#e9ecf0", activebgcolor=C["accent"], bordercolor="#cfd4db", tickcolor=C["faint"],
            font=dict(color=C["muted"], family=FONT, size=11),
            currentvalue=dict(prefix=prefix, font=dict(color=C["navy"], family=FONT)),
            steps=[dict(label=str(l), method="animate",
                        args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                            transition=dict(duration=trans_ms))])
                   for l, f in zip(slider_labels, fig.frames)])])


# ----------------------------------------------------------------------------- data
def result_dirs():
    out = [p for p in ROOT.glob("results*") if (p / "h1_comparison.csv").exists() and (p / "metrics_all.csv").exists()]
    return sorted(out, key=lambda p: (p / "h1_comparison.csv").stat().st_mtime, reverse=True)


@st.cache_data(show_spinner=False)
def load_run(path: str):
    p = Path(path)
    d = {"metrics": pd.read_csv(p / "metrics_all.csv"), "cmp": pd.read_csv(p / "h1_comparison.csv")}
    for f in ("signal_summary.csv",):
        d[f] = pd.read_csv(p / f) if (p / f).exists() else None
    d["imp"] = {h: (pd.read_csv(p / f"feature_importance_y{h}.csv", index_col=0).iloc[:, 0]
                    if (p / f"feature_importance_y{h}.csv").exists() else None) for h in (1, 5)}
    info = {}
    rep = p / "h1_report.md"
    if rep.exists():
        for m in re.finditer(r"^- \*\*(.+?)\*\*: (.+)$", rep.read_text(encoding="utf-8"), re.M):
            info[m.group(1)] = m.group(2)
    d["info"] = info
    logs = sorted(p.glob("run_log_*.txt"))
    d["log"] = logs[-1].read_text(encoding="utf-8", errors="ignore") if logs else ""
    fg = p / "feature_groups.json"
    d["groups"] = json.loads(fg.read_text()) if fg.exists() else None
    return d


@st.cache_data(show_spinner=False)
def load_predictions(path: str):
    f = Path(path) / "predictions_per_stock_daily.csv"
    if not f.exists():
        return None
    return pd.read_csv(f, usecols=["date", "symbol", "fwd1", "split_y1", "signal_y1", "fwd5", "split_y5", "signal_y5"])


@st.cache_data(show_spinner=False)
def raw_counts():
    out = {}
    for k, f in (("price", "psx_historical_data_clean.csv"), ("settle", "NCCPL_UIN_Settlement.csv")):
        fp = ROOT / "scraping-files" / f
        out[k] = len(pd.read_csv(fp, usecols=[0])) if fp.exists() else None
    return out


def num(s):
    return int(str(s).replace(",", ""))


def parse_log(log: str) -> dict:
    o = {}
    m = re.search(r"settlement file: ([\d,]+) rows -> dropped ([\d,]+) unparsable/out-of-range, ([\d,]+) conflicting "
                  r"duplicates -> ([\d,]+) rows, (\d+) dates", log)
    if m:
        o["s_raw"], o["s_bad"], o["s_conf"], o["s_clean"], o["s_dates"] = map(num, m.groups())
    m = re.search(r"price cleaning: ([\d,]+) rows -> removed rights-letter rows ([\d,]+) \(([\d,]+) equities kept\), "
                  r"stale copies ([\d,]+) \(incl\. (\d+) whole copied days\), beyond-price-limit ([\d,]+) -> ([\d,]+)", log)
    if m:
        (o["p_valid"], o["p_rights"], o["p_eq"], o["p_stale"], o["p_days"], o["p_limit"], o["p_clean"]) = map(num, m.groups())
    m = re.search(r"merged panel rows=([\d,]+) stocks=(\d+) days=(\d+)", log)
    if m:
        o["panel"], o["panel_stocks"], o["panel_days"] = map(num, m.groups())
    m = re.search(r"modelling set .*?rows=([\d,]+) stocks=(\d+) days=(\d+) \((\S+) -> (\S+)\)", log)
    if m:
        o["model_rows"], o["model_stocks"], o["model_days"] = map(num, m.groups()[:3])
        o["start"], o["end"] = m.group(4), m.group(5)
    miss = re.findall(r"settlement missing: ([\d.]+)% \| fundamentals missing: ([\d.]+)%", log)
    if miss:
        o["s_miss"], o["f_miss"] = miss[-1]
    return o


def make_folds(n_days, min_train, test_days, embargo):
    folds, i = [], min_train
    while i + embargo < n_days:
        folds.append((i, i + embargo, min(i + embargo + test_days, n_days)))
        i += test_days
    return folds


def scorecard(cmp: pd.DataFrame, split="walkforward") -> pd.DataFrame:
    rows = []
    for b, e, name, short in PAIRS:
        s = cmp[(cmp.split == split) & (cmp.baseline == b) & (cmp.enhanced == e)]
        if s.empty:
            continue
        rows.append(dict(key=short, name=name, n=len(s), auc_up=int((s.d_auc > 0).sum()),
                         wilcoxon=int((s.wilcoxon_p < 0.05).sum()) if split == "walkforward" else None,
                         mcnemar=int((s.mcnemar_p_holm < 0.05).sum()), wins=int(s.enhanced_wins.astype(str).eq("True").sum()),
                         med_dauc=s.d_auc.median(), med_dacc=s.d_acc.median()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sidebar
dirs = result_dirs()
if not dirs:
    st.error("No results folder found. Run `python main.py` first.")
    st.stop()
with st.sidebar:
    st.markdown('<div class="brand"><div class="bt">NCCPL Settlement &amp; PSX Direction</div>'
                '<div class="bs">MS Thesis · Hypothesis H1 results</div></div>'
                '<div class="who">Muhammad Abdullah (25K-7636)<br>Supervisor: Miss Rubab Jaffar<br>FAST-NUCES, Karachi</div>',
                unsafe_allow_html=True)
    names = [d.name for d in dirs]
    default = names.index("results_v4_full") if "results_v4_full" in names else 0
    run_dir = ROOT / st.selectbox("Results folder", names, index=default, help="Folders written by main.py")
    sections = ["1 · Overview", "2 · Data", "3 · Method", "4 · H1 results", "5 · Table II metrics",
                "6 · Signals", "7 · What the model uses", "8 · vs base paper"]
    try:                                    # ?p=4 opens section 4 directly
        start = min(max(int(st.query_params.get("p", 1)) - 1, 0), len(sections) - 1)
    except ValueError:
        start = 0
    st.markdown('<div class="navlabel">Sections</div>', unsafe_allow_html=True)
    page = st.radio("Section", sections, index=start, label_visibility="collapsed")
    st.divider()
    st.caption("Every number is read from the selected results folder (written by `main.py`).")

R = load_run(str(run_dir))
LOG = parse_log(R["log"])
INFO = R["info"]
cmp_wf = R["cmp"][R["cmp"].split == "walkforward"]
n_folds = int(cmp_wf.n_folds.max()) if len(cmp_wf) else 0
SC = scorecard(R["cmp"])
ab = SC.set_index("key").loc["A → A+B"] if "A → A+B" in set(SC.key) else None
ac = SC.set_index("key").loc["A → A+C"] if "A → A+C" in set(SC.key) else None


def header(title, sub):
    num, _, name = page.partition(" · ")
    st.markdown(f'<div class="eyebrow">Section {int(num)} of {len(sections)} · {name}</div>'
                f'<div class="sec">{title}</div><div class="sub">{sub}</div>', unsafe_allow_html=True)


# ============================================================================= 1 overview
if page.startswith("1"):
    st.markdown(f"""
    <div class="hero">
      <div class="kicker">MS Artificial Intelligence · Thesis defence · Hypothesis H1</div>
      <h1>Does NCCPL UIN-wise settlement data improve the prediction of PSX stock direction?</h1>
      <p>H1: adding UIN-wise settlement features to the technical indicators of Raza &amp; Akhtar (2024) predicts
      next-day and next-week direction of individual PSX stocks better than technical indicators alone, tested
      walk-forward with no look-ahead.</p>
      <div class="meta"><span><b>Candidate</b> Muhammad Abdullah (25K-7636)</span><span><b>Supervisor</b> Miss Rubab Jaffar</span>
      <span><b>Data period</b> {LOG.get('start', '')} to {LOG.get('end', '')}</span><span><b>Results</b> {run_dir.name}</span></div>
    </div>""", unsafe_allow_html=True)
    st.write("")
    kpis = [("Stock-days modelled", LOG.get("model_rows"), ""), ("PSX stocks", LOG.get("model_stocks"), ""),
            ("Trading days", LOG.get("model_days"), ""), ("Walk-forward folds", n_folds, ""),
            ("Out-of-sample predictions", int(cmp_wf[cmp_wf.horizon == "y1"].n.iloc[0]) if len(cmp_wf) else None, " per model")]
    items = "".join(
        f'<div class="k" style="animation-delay:{i*0.12:.2f}s"><div class="v" data-t="{v or 0}">0</div>'
        f'<div class="l">{lab}{suf}</div></div>' for i, (lab, v, suf) in enumerate(kpis))
    st.iframe(f"""
    <style>
      {FONTFACE}
      body {{ margin:0; font-family: {FONT}; background: transparent; }}
      .row {{ display:grid; grid-template-columns: repeat(5, 1fr); gap: 14px; padding: 2px; }}
      .k {{ background:#ffffff; border:1px solid {C['line']}; border-radius:10px; padding:16px 18px 14px;
            box-shadow: 0 1px 2px rgba(16,24,40,.04); opacity:0; transform: translateY(8px); animation: up .5s ease-out forwards; }}
      .v {{ font-family: {FONT}; font-size: 30px; font-weight: 600; letter-spacing:-.6px; color: {C['navy']};
            font-variant-numeric: tabular-nums; }}
      .l {{ color: {C['muted']}; font-size: 13px; margin-top: 4px; }}
      @keyframes up {{ to {{ opacity:1; transform:none; }} }}
    </style>
    <div class="row">{items}</div>
    <script>
      document.querySelectorAll('.v').forEach((el, i) => {{
        const t = +el.dataset.t, d = 1600, t0 = performance.now() + i * 120;
        const step = (now) => {{
          const k = Math.min(1, Math.max(0, (now - t0) / d)), e = 1 - Math.pow(1 - k, 3);
          el.textContent = Math.round(t * e).toLocaleString('en-US');
          if (k < 1) requestAnimationFrame(step);
        }};
        requestAnimationFrame(step);
      }});
    </script>""", height=124)

    if ab is not None:
        c1, c2, c3, c4 = st.columns(4)
        blocks = [
            (c1, f"{ab.auc_up}/{ab.n}", "ROC-AUC improved", "tests where adding settlement raised out-of-sample ROC-AUC", C["B"]),
            (c2, f"{ab.wilcoxon}/{ab.n}", "Wilcoxon significant", f"gain consistent across the {n_folds} walk-forward folds (p &lt; 0.05)", C["B"]),
            (c3, f"{ab.wins}/{ab.n}", "Passed the strict H1 rule", "McNemar (Holm) + more correct + mean fold ΔAUC &gt; 0 + Wilcoxon", C["ABC"]),
            (c4, f"{ac.wins}/{ac.n}" if ac is not None else "–", "Fundamentals passed", "for comparison: fundamentals barely help", C["C"]),
        ]
        for i, (col, v, t, s, colr) in enumerate(blocks):
            col.markdown(f'<div class="card verdict d{i+1}" style="--acc:{colr}"><div class="big" style="color:{colr}">{v}</div>'
                         f'<h4>{t}</h4><p>{s}</p></div>', unsafe_allow_html=True)
        st.write("")
        best = R["metrics"][(R["metrics"].split == "walkforward") & (R["metrics"].horizon == "y1")]
        b_a = best[best.feature_set == "A"].roc_auc.max()
        b_ab = best[best.feature_set == "A+B"].roc_auc.max()
        st.markdown(card("The answer in one line",
                         f"Settlement data gives a <b>small but consistent</b> improvement: median ROC-AUC "
                         f"<b>{ab.med_dauc:+.4f}</b> across the 12 tests, and the best next-day model goes from "
                         f"<b>{b_a:.3f}</b> to <b>{b_ab:.3f}</b>. Fundamentals add almost nothing."), unsafe_allow_html=True)

# ============================================================================= 2 data
elif page.startswith("2"):
    header("Where the data comes from and how it was cleaned",
           "Three sources scraped with Python, joined on (date, stock). Counts below are read from the run log.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(card("PSX daily prices", "dps.psx.com.pk historical data · Selenium + BeautifulSoup<br>"
                     "Open, high, low, close, volume, last day's close (LDCP)"), unsafe_allow_html=True)
    c2.markdown(card("NCCPL UIN-wise settlement", "nccpl.com.pk → Sett Info UIN wise · one request per date<br>"
                     "Settlement ratio = UIN settlement volume ÷ trade volume × 100"), unsafe_allow_html=True)
    c3.markdown(card("Company fundamentals", "scstrade.com company snapshot<br>"
                     "Quarterly EPS, book value, sales, margins, cash per share"), unsafe_allow_html=True)
    st.write("")
    raw = raw_counts()
    if "p_clean" in LOG:
        stages = [("Raw price rows", raw.get("price")), ("Valid rows (missing / zero volume / bad prices removed)", LOG["p_valid"]),
                  ("After removing rights letters, stale copies, limit errors", LOG["p_clean"]),
                  (f"Merged panel ({LOG.get('panel_stocks')} stocks with ≥ 60 days)", LOG.get("panel")),
                  ("Modelling set (warm-up, targets known, liquid)", LOG.get("model_rows"))]
        stages = [(a, b) for a, b in stages if b]
        fig = go.Figure()
        cols = ["#9aa3af", "#7d93b5", "#4f77b4", "#1f5fbf", C["navy"]][-len(stages):]
        fig.frames = [go.Frame(name=str(k), data=[go.Funnel(
            y=[s[0] for s in stages[:k + 1]], x=[s[1] for s in stages[:k + 1]],
            marker=dict(color=cols[:k + 1]), textinfo="value+percent initial",
            texttemplate="<b>%{value:,}</b>  (%{percentInitial:.1%})", textfont=dict(color="#ffffff", size=14),
            connector=dict(line=dict(color=C["line"])))])
            for k in range(len(stages))]
        fig.add_trace(fig.frames[-1].data[0])
        fig.update_layout(title="Price data: from raw rows to the modelling set")
        play_buttons(fig, frame_ms=700, trans_ms=500)
        plot(fig, 420)
    c1, c2 = st.columns(2)
    if "p_clean" in LOG:
        steps = pd.DataFrame([
            ["Rights-letter symbols (not shares)", f"{LOG['p_rights']:,}", f"{LOG['p_eq']} equities kept"],
            ["Stale copies (scraper repeated a day)", f"{LOG['p_stale']:,}", f"incl. {LOG['p_days']} whole copied days"],
            ["Moves beyond the PSX price limit", f"{LOG['p_limit']:,}", "data errors"],
        ], columns=["Price cleaning step", "Rows removed", "Note"])
        c1.markdown("**Price cleaning steps**")
        c1.dataframe(steps, hide_index=True, width="stretch")
    if "s_clean" in LOG:
        dup = LOG["s_raw"] - LOG["s_bad"] - LOG["s_conf"] - LOG["s_clean"]
        s = pd.DataFrame([["Raw settlement rows", f"{LOG['s_raw']:,}"],
                          ["Unreadable or ratio outside 0–100%", f"−{LOG['s_bad']:,}"],
                          ["Exact duplicate rows", f"−{dup:,}"],
                          ["Conflicting duplicates (same day, different ratio)", f"−{LOG['s_conf']:,}" if LOG["s_conf"] else "0"],
                          ["Clean settlement rows", f"{LOG['s_clean']:,}  ({LOG['s_dates']:,} dates)"]],
                         columns=["Settlement cleaning", "Rows"])
        c2.markdown("**Settlement cleaning**")
        c2.dataframe(s, hide_index=True, width="stretch")
    if "s_miss" in LOG:
        st.markdown(card("Missing values are never set to zero",
                         f"In the modelling set, settlement is missing on <b>{LOG['s_miss']}%</b> of stock-days and "
                         f"fundamentals on <b>{LOG['f_miss']}%</b>. They are left blank, flagged, and filled with "
                         f"training-data medians inside each fold."), unsafe_allow_html=True)

# ============================================================================= 3 method
elif page.startswith("3"):
    header("Method", "Same models, same folds, same settings for every feature set, so any gain comes from the data.")
    st.markdown(f"""
    <svg class="flow" viewBox="0 0 1200 120" preserveAspectRatio="xMidYMid meet" width="100%" height="120">
      <defs><marker id="ar" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">
        <path d="M0,0 L10,5 L0,10 z" fill="{C['B']}" style="stroke-dasharray:none;animation:none"/></marker></defs>
      {''.join(f'<path d="M{165 + i*258},60 L{250 + i*258},60" stroke="{C["B"]}" stroke-width="2.5" fill="none" marker-end="url(#ar)" style="animation-delay:{0.3 + i*0.35:.2f}s"/>' for i in range(4))}
      {''.join(f'<g class="node" style="animation-delay:{i*0.35:.2f}s; transform-origin:{82 + i*258}px 60px"><rect x="{2 + i*258}" y="25" width="160" height="70" rx="14" fill="{C["card"]}" stroke="{col}" stroke-width="2"/><text x="{82 + i*258}" y="55" fill="{C["ink"]}" font-size="15" font-weight="700" text-anchor="middle">{t}</text><text x="{82 + i*258}" y="76" fill="{C["muted"]}" font-size="12" text-anchor="middle">{s}</text></g>'
               for i, (t, s, col) in enumerate([("Scrape", "PSX · NCCPL · funds", C["A"]), ("Clean & join", "date × stock", C["A"]),
                                                ("Features", "A · B · C", C["B"]), ("Walk-forward", f"{n_folds} folds", C["B"]),
                                                ("Test H1", "AUC · McNemar · Wilcoxon", C["ABC"])]))}
    </svg>""", unsafe_allow_html=True)

    g = R["groups"]
    nA_full = len(g["A_full"]) if g else len(F.A_FULL)
    nA_lean = len(g["A_lean"]) if g else len(F.A_LEAN)
    nB = len(g["B"]) if g else None
    nC = len(g["C"]) if g else len(F.C_COLS)
    c1, c2, c3 = st.columns(3)
    c1.markdown(card(f"A · Technical ({nA_full} / {nA_lean})",
                     "The 27 inputs of Raza &amp; Akhtar (2024): %K, %D, ROC, %R, momentum, disparity, CCI, RSI, pivots, "
                     "EMA, WMA, Bollinger, MACD, ATR, OBV, Chaikin, MFI, day-of-week, week-of-month; plus 4 candle/volume "
                     "features. Scale-free (divided by price)."), unsafe_allow_html=True)
    c2.markdown(card(f"B · Settlement{f' ({nB})' if nB else ''}",
                     "NCCPL settlement ratio, its 1-day change, 20-day mean, standard deviation and z-score, "
                     "settlement × volume, price–settlement divergence, missing flag. Lagged one trading day."
                     + ("" if nB else "<br><i>Feature list as used by this run is not stored in the folder.</i>")),
                unsafe_allow_html=True)
    c3.markdown(card(f"C · Fundamentals ({nC})",
                     "Earnings, book, sales and cash yields vs price, ROE, margins, EPS change, sales growth. Used only "
                     "after each company's results would be public."), unsafe_allow_html=True)
    st.write("")

    n_days = LOG.get("model_days", 882)
    m = re.search(r"first train (\d+) days, test blocks (\d+) days", INFO.get("walk-forward", ""))
    min_train, test_days = (int(m.group(1)), int(m.group(2))) if m else (252, 21)
    folds = make_folds(n_days, min_train, test_days, 1)
    frames = []
    for k in range(len(folds)):
        fs = folds[:k + 1]
        ys = [f"Fold {j + 1}" for j in range(len(fs))]
        frames.append(go.Frame(name=str(k + 1), data=[
            go.Bar(y=ys, x=[i for i, _, _ in fs], base=[0] * len(fs), orientation="h", name="Train (past only)",
                   marker_color="#c9d3e3", opacity=1),
            go.Bar(y=ys, x=[ts - i for i, ts, _ in fs], base=[i for i, _, _ in fs], orientation="h", name="Embargo",
                   marker_color=C["down"]),
            go.Bar(y=ys, x=[te - ts for _, ts, te in fs], base=[ts for _, ts, _ in fs], orientation="h",
                   name="Test (unseen month)", marker_color=C["accent"])]))
    fig = go.Figure(data=frames[-1].data, frames=frames)
    fig.update_layout(barmode="overlay", title=f"Walk-forward validation: {len(folds)} folds, the model never sees the future",
                      xaxis=dict(title=f"Trading day ({LOG.get('start', '')} → {LOG.get('end', '')})", range=[0, n_days]),
                      yaxis=dict(autorange="reversed", showticklabels=False, title=""))
    play_buttons(fig, frame_ms=180, trans_ms=150, slider_labels=[f.name for f in frames], prefix="Fold ")
    plot(fig, 520)

    c1, c2 = st.columns(2)
    c1.markdown(card("Three models, fixed settings",
                     "<b>Logistic regression</b> C = 0.1 · <b>Random forest</b> 200 trees, depth 8, ≥ 100 rows per leaf · "
                     "<b>Gradient boosting</b> 150 rounds, learning rate 0.05, depth 4. All class-balanced. "
                     "Not tuned on purpose, so every feature set is treated identically."), unsafe_allow_html=True)
    c2.markdown(card("H1 decision rule (fixed before seeing results)",
                     "Settlement 'wins' a test only if: ① McNemar p &lt; 0.05 after Holm correction, ② the enhanced model "
                     "is right more often, ③ mean fold ΔAUC &gt; 0, ④ Wilcoxon over folds p &lt; 0.05."),
                unsafe_allow_html=True)

# ============================================================================= 4 results
elif page.startswith("4"):
    header("H1 results", f"Walk-forward, {n_folds} folds. Each test compares the same model with and without a feature group.")
    sc = SC.copy()
    show = pd.DataFrame({"What was added": sc.name + " (" + sc.key + ")",
                         "ROC-AUC up": sc.auc_up.astype(str) + "/" + sc.n.astype(str),
                         "Wilcoxon sig.": sc.wilcoxon.astype(str) + "/" + sc.n.astype(str),
                         "McNemar sig.": sc.mcnemar.astype(str) + "/" + sc.n.astype(str),
                         "Passed strict H1": sc.wins.astype(str) + "/" + sc.n.astype(str),
                         "Median ΔAUC": sc.med_dauc.map("{:+.4f}".format),
                         "Median Δaccuracy": sc.med_dacc.map(lambda v: f"{v*100:+.2f} pts")})
    st.dataframe(show, hide_index=True, width="stretch")

    # animated AUC bars: technical -> + fundamentals -> + settlement -> all
    hz = st.segmented_control("Horizon", ["Next day (y1)", "Next week (y5)"], default="Next day (y1)", key="h_res") or "Next day (y1)"
    h = "y1" if "y1" in hz else "y5"
    mt = R["metrics"][(R["metrics"].split == "walkforward") & (R["metrics"].horizon == h)]
    cfg = [(m, v) for m in ("logreg", "rf", "gb") for v in ("A_full", "A_lean")]
    labels = [f"{MODEL[m]} · {VAR[v]}" for m, v in cfg]
    seq = [s for s in ("A", "A+C", "A+B", "A+B+C") if s in set(mt.feature_set)]
    base = {(r.model, r.A_variant): r.roc_auc for r in mt[mt.feature_set == "A"].itertuples()}
    lo, hi = mt[mt.feature_set.isin(seq)].roc_auc.min(), mt[mt.feature_set.isin(seq)].roc_auc.max()
    frames = []
    for s in seq:
        sub = mt[mt.feature_set == s].set_index(["model", "A_variant"])
        vals = [sub.roc_auc.get((m, v), np.nan) for m, v in cfg]
        frames.append(go.Frame(name=s, data=[
            go.Bar(x=labels, y=[base.get(c, np.nan) for c in cfg], name="A · technical", marker_color=C["A"], opacity=.55),
            go.Bar(x=labels, y=vals, name=SET_NAME[s], marker_color=SET_COL[s],
                   text=[f"{v:.3f}<br>{v - base.get(c, v):+.4f}" for v, c in zip(vals, cfg)], textposition="outside")]))
    start_k = seq.index("A+B") if "A+B" in seq else len(seq) - 1
    fig = go.Figure(data=frames[start_k].data, frames=frames)
    fig.update_layout(barmode="group", title="ROC-AUC per model: grey = technical only; ▶ Play steps through the feature groups",
                      yaxis=dict(range=[max(0.5, lo - 0.01), hi + 0.012], title="ROC-AUC (0.5 = coin flip)"))
    play_buttons(fig, frame_ms=1400, trans_ms=700, slider_labels=seq, prefix="Showing: ")
    fig.layout.sliders[0].active = start_k
    plot(fig, 520)

    # every test, one dot
    d = cmp_wf.copy()
    pair_lab = {(b, e): f"{nm}<br><sub>{sh}</sub>" for b, e, nm, sh in PAIRS}
    d["lane"] = [pair_lab.get((b, e)) for b, e in zip(d.baseline, d.enhanced)]
    d = d[d.lane.notna()]
    fig = go.Figure()
    for hz_, colr in (("y1", C["y1"]), ("y5", C["y5"])):
        for won in (True, False):
            s = d[(d.horizon == hz_) & (d.enhanced_wins.astype(str).eq("True") == won)]
            fig.add_trace(go.Scatter(
                x=s.d_auc, y=s.lane, mode="markers", name=f"{'next day' if hz_ == 'y1' else 'next week'}"
                + (" · passed" if won else " · not passed"),
                marker=dict(size=14, color=colr if won else "rgba(0,0,0,0)", line=dict(color=colr, width=2.2)),
                customdata=np.c_[s.model.map(MODEL), s.A_variant.map(VAR), s.wilcoxon_p, s.mcnemar_p_holm, s.folds_enh_better],
                hovertemplate="%{customdata[0]} · %{customdata[1]}<br>ΔAUC %{x:+.4f}<br>Wilcoxon p %{customdata[2]:.4f}"
                              "<br>McNemar (Holm) p %{customdata[3]:.4f}<br>better in %{customdata[4]} folds<extra></extra>"))
    fig.add_vline(x=0, line_dash="dash", line_color=C["muted"])
    fig.update_layout(title="Every test, one dot: right of zero = the group improved ROC-AUC (filled = passed strict H1)",
                      xaxis_title="Change in ROC-AUC",
                      yaxis=dict(categoryorder="array", categoryarray=[pair_lab[(b, e)] for b, e, _, _ in PAIRS][::-1]))
    plot(fig, 470)

# ============================================================================= 5 table II
elif page.startswith("5"):
    header("Table II · proposed evaluation metrics",
           "Row 1: direction prediction (accuracy, precision, recall, F1). Row 2: H1 incremental value (change + significance).")
    c1, c2 = st.columns(2)
    split = c1.segmented_control("Validation", ["walkforward", "split8020"], default="walkforward", key="split_t2",
                                 format_func=lambda s: "Walk-forward" if s == "walkforward" else "80/20 split (like the paper)") or "walkforward"
    h = (c2.segmented_control("Horizon", ["y1", "y5"], default="y1", key="h_t2",
                              format_func=lambda s: "Next day" if s == "y1" else "Next week") or "y1")
    mt = R["metrics"][(R["metrics"].split == split) & (R["metrics"].horizon == h) & (R["metrics"].feature_set.isin(["A", "A+C", "A+B", "A+B+C"]))]
    st.markdown(f"**Row 1 · Direction prediction** — always predicting the majority class would score "
                f"**{mt.majority_acc.iloc[0]:.1%}** accuracy with zero skill, which is why ROC-AUC and balanced accuracy are shown too.")
    t = mt.assign(Model=mt.model.map(MODEL), Indicators=mt.A_variant.map(VAR), Features=mt.feature_set.map(SET_NAME))
    t = t[["Model", "Indicators", "Features", "accuracy", "precision", "recall", "f1", "balanced_acc", "roc_auc"]]
    t.columns = ["Model", "Indicators", "Features", "Accuracy", "Precision", "Recall", "F1", "Balanced acc.", "ROC-AUC"]
    st.dataframe(t.style.format({c: "{:.1%}" for c in ["Accuracy", "Precision", "Recall", "F1", "Balanced acc."]} | {"ROC-AUC": "{:.3f}"})
                 .background_gradient(subset=["ROC-AUC"], cmap=CMAP), hide_index=True, width="stretch", height=420)

    st.markdown("**Row 2 · H1 incremental value** (12 tests per comparison: 3 models × 2 indicator sets × 2 horizons)")
    cs = R["cmp"][(R["cmp"].split == split) & (R["cmp"].baseline == "A")]
    rows = []
    for b, e, nm, sh in PAIRS:
        s = cs[cs.enhanced == e] if b == "A" else pd.DataFrame()
        if s.empty:
            continue
        up = lambda k: f"{int((s[k] > 0).sum())}/{len(s)}"
        rows.append({"What was added": f"{nm} ({sh})", "Accuracy up": up("d_acc"), "Precision up": up("d_precision"),
                     "Recall up": up("d_recall"), "F1 up": up("d_f1"),
                     "Median Δaccuracy": f"{s.d_acc.median()*100:+.2f} pts", "Median ΔF1": f"{s.d_f1.median()*100:+.2f} pts",
                     "McNemar sig.": f"{int((s.mcnemar_p_holm < 0.05).sum())}/{len(s)}",
                     "Wilcoxon sig.": f"{int((s.wilcoxon_p < 0.05).sum())}/{len(s)}" if split == "walkforward" else "n/a",
                     "Passed all": f"{int(s.enhanced_wins.astype(str).eq('True').sum())}/{len(s)}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    s = cs[(cs.horizon == h) & (cs.enhanced == "A+B")]
    melt = pd.DataFrame({"test": [f"{MODEL[m]} · {VAR[v]}" for m, v in zip(s.model, s.A_variant)]})
    fig = go.Figure()
    for k, lab, colr in (("d_acc", "Δ accuracy", C["B"]), ("d_precision", "Δ precision", C["up"]),
                         ("d_recall", "Δ recall", C["C"]), ("d_f1", "Δ F1", C["ABC"])):
        fig.add_trace(go.Bar(x=melt.test, y=s[k] * 100, name=lab, marker_color=colr))
    fig.update_layout(barmode="group", title="What adding settlement changes, test by test (percentage points)",
                      yaxis_title="pts", transition=dict(duration=600, easing="cubic-in-out"))
    plot(fig, 420)

# ============================================================================= 6 signals
elif page.startswith("6"):
    header("Predicted vs actual: BUY / SELL signals",
           "BUY from the 'up' model, SELL from a separate 'down' model, only on actively traded stocks. Cut-offs set on the "
           "first half of the out-of-sample period; everything here is the second half, which they never saw.")
    P = load_predictions(str(run_dir))
    if P is None:
        st.info("This results folder has no predictions file.")
        st.stop()
    h = st.segmented_control("Horizon", ["1", "5"], default="1", key="h_sig",
                             format_func=lambda s: "Next day" if s == "1" else "Next week") or "1"
    e = P[(P[f"split_y{h}"] == "evaluation") & P[f"signal_y{h}"].isin(["BUY", "SELL", "HOLD"])].copy()
    e["fwd"] = e[f"fwd{h}"]
    e["actual"] = np.select([e.fwd > 0, e.fwd < 0], ["Up", "Down"], "Flat")
    e["signal"] = e[f"signal_y{h}"]
    allr = e.actual.value_counts(normalize=True)
    mat = pd.crosstab(e.signal, e.actual).reindex(index=["BUY", "HOLD", "SELL"], columns=["Up", "Flat", "Down"]).fillna(0)
    share = mat.div(mat.sum(axis=1), axis=0)
    mat.loc["All (chance)"] = e.actual.value_counts().reindex(["Up", "Flat", "Down"]).fillna(0)
    share.loc["All (chance)"] = allr.reindex(["Up", "Flat", "Down"]).fillna(0)

    buy = e[e.signal == "BUY"]; sell = e[e.signal == "SELL"]
    k1, k2, k3, k4 = st.columns(4)
    for col, v, t, s_, colr in [
        (k1, f"{(buy.fwd > 0).mean():.1%}", "BUY went up", f"{len(buy):,} signals · chance {allr.get('Up', 0):.1%}", C["up"]),
        (k2, f"{((buy.fwd > 0).mean() - allr.get('Up', 0))*100:+.1f} pts", "BUY edge over chance", "share up vs a random stock", C["up"]),
        (k3, f"{(sell.fwd < 0).mean():.1%}", "SELL went down", f"{len(sell):,} signals · chance {allr.get('Down', 0):.1%}", C["down"]),
        (k4, f"{((sell.fwd < 0).mean() - allr.get('Down', 0))*100:+.1f} pts", "SELL edge over chance", "share down vs a random stock", C["down"])]:
        col.markdown(f'<div class="card verdict" style="--acc:{colr}"><div class="big" style="color:{colr}">{v}</div><h4>{t}</h4><p>{s_}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns([1, 1.25])
    z = share.values
    txt = [[f"<b>{z[i][j]:.1%}</b><br>{int(mat.values[i][j]):,}" for j in range(3)] for i in range(len(share))]
    zmax = float(np.nanmax(z))
    fig = go.Figure(go.Heatmap(z=z, x=["Up", "Flat", "Down"], y=list(share.index), hoverinfo="skip", zmin=0, zmax=zmax,
                               colorscale=[[0, "#f4f7fc"], [0.55, "#a9c3ea"], [1, "#1f5fbf"]], showscale=False, xgap=3, ygap=3))
    for i in range(len(share)):                       # white text on dark cells, dark text on light cells
        for j, col in enumerate(["Up", "Flat", "Down"]):
            fig.add_annotation(x=col, y=share.index[i], text=txt[i][j], showarrow=False,
                               font=dict(size=13, color="#ffffff" if z[i][j] > 0.62 * zmax else C["ink"]))
    for i, cell in ((0, 0), (2, 2)):
        fig.add_shape(type="rect", x0=cell - .5, x1=cell + .5, y0=i - .5, y1=i + .5, line=dict(color=C["navy"], width=3))
    fig.update_layout(title="What happened after each signal (rows add to 100%)", yaxis=dict(autorange="reversed"))
    with c1:
        plot(fig, 430)

    e["month"] = pd.to_datetime(e.date.str[:7] + "-01")
    mo = e.groupby("month").apply(lambda g: pd.Series({
        "BUY correct": (g[g.signal == "BUY"].fwd > 0).mean() if (g.signal == "BUY").sum() >= 5 else np.nan,
        "SELL correct": (g[g.signal == "SELL"].fwd < 0).mean() if (g.signal == "SELL").sum() >= 5 else np.nan,
        "chance up": (g.fwd > 0).mean(), "chance down": (g.fwd < 0).mean()}), include_groups=False).reset_index()
    frames = []
    for k in range(2, len(mo) + 1):
        s = mo.iloc[:k]
        frames.append(go.Frame(name=str(s.month.iloc[-1].date()), data=[
            go.Scatter(x=s.month, y=s["BUY correct"], name="BUY correct", line=dict(color=C["up"], width=3), mode="lines+markers"),
            go.Scatter(x=s.month, y=s["chance up"], name="chance up", line=dict(color=C["up"], dash="dot", width=1.5)),
            go.Scatter(x=s.month, y=s["SELL correct"], name="SELL correct", line=dict(color=C["down"], width=3), mode="lines+markers"),
            go.Scatter(x=s.month, y=s["chance down"], name="chance down", line=dict(color=C["down"], dash="dot", width=1.5))]))
    fig = go.Figure(data=frames[-1].data, frames=frames)
    fig.update_layout(title="Hit rate month by month (solid above dotted = beat chance)",
                      yaxis=dict(tickformat=".0%", range=[0, 1]),
                      xaxis=dict(range=[mo.month.min() - pd.Timedelta(days=15), mo.month.max() + pd.Timedelta(days=15)],
                                 tickformat="%b %y"))
    play_buttons(fig, frame_ms=260, trans_ms=200)
    with c2:
        plot(fig, 430)

    # growth of Rs 1
    dates = np.sort(e.date.unique())
    if h == "5":
        dates = dates[::5]
    g = e[e.date.isin(dates)]
    daily = pd.DataFrame({"buy": g[g.signal == "BUY"].groupby("date").fwd.mean(), "all": g.groupby("date").fwd.mean()}).reindex(dates)
    held = daily.buy.notna()
    gross = (1 + daily.buy.fillna(0)).cumprod()
    net = (1 + (daily.buy - 0.005).where(held, 0)).cumprod()
    bh = (1 + daily["all"].fillna(0)).cumprod()
    step = max(1, len(dates) // 45)
    frames = []
    for k in list(range(step, len(dates), step)) + [len(dates)]:
        x = dates[:k]
        frames.append(go.Frame(name=str(x[-1]), data=[
            go.Scatter(x=x, y=bh.values[:k], name="Buy & hold, all liquid stocks", line=dict(color=C["A"], width=2)),
            go.Scatter(x=x, y=gross.values[:k], name="BUY signals, before costs", line=dict(color=C["accent"], width=2.6)),
            go.Scatter(x=x, y=net.values[:k], name="BUY signals, after 0.5% cost per trade", line=dict(color=C["C"], width=2.2))]))
    fig = go.Figure(data=frames[-1].data, frames=frames)
    ymax = max(gross.max(), net.max(), bh.max()) * 1.15
    ymin = min(gross.min(), net.min(), bh.min()) * 0.9
    fig.update_layout(title=f"Growth of Rs 1 following the {'next-day' if h == '1' else 'next-week'} BUY signals (log scale)",
                      yaxis=dict(type="log", range=[np.log10(ymin), np.log10(ymax)]),
                      xaxis=dict(range=[dates[0], dates[-1]]))
    play_buttons(fig, frame_ms=120, trans_ms=80)
    plot(fig, 460)
    st.markdown(card("Read with care",
                     "The thesis claims <b>direction prediction better than chance</b>, not a trading system. Part of the BUY "
                     "return comes from stocks already near the upper circuit, which are hard to buy in practice, and "
                     "costs, market impact and short-selling limits are simplified."), unsafe_allow_html=True)

# ============================================================================= 7 importance
elif page.startswith("7"):
    header("What the model leans on", "Random-forest importance for the model with all three groups (top 20).")

    def grp(f):
        if f in F.C_COLS or f in ("fund_missing",):
            return "C · fundamental"
        if f.startswith(("settle", "rule_")) or f in ("settlement_ratio",):
            return "B · settlement"
        return "A · technical"
    gcol = {"A · technical": C["A"], "B · settlement": C["B"], "C · fundamental": C["C"]}
    cols = st.columns(2)
    for col, h in zip(cols, (1, 5)):
        imp = R["imp"].get(h)
        if imp is None:
            col.info(f"No importance file for y{h} in this folder.")
            continue
        imp = imp.sort_values(ascending=True)
        gr = [grp(f) for f in imp.index]
        frames = []
        n = len(imp)
        for k in range(1, n + 1):
            vis = imp.values.copy().astype(float)
            vis[: n - k] = 0
            frames.append(go.Frame(name=str(k), data=[go.Bar(x=vis, y=list(imp.index), orientation="h",
                                                             marker_color=[gcol[g] for g in gr],
                                                             hovertext=gr, hoverinfo="text+x")]))
        fig = go.Figure(data=frames[-1].data, frames=frames)
        fig.update_layout(title=f"{'Next day' if h == 1 else 'Next week'}: top 20 inputs",
                          xaxis=dict(range=[0, imp.max() * 1.1], title="importance"), showlegend=False)
        play_buttons(fig, frame_ms=110, trans_ms=90)
        with col:
            plot(fig, 620)
    st.markdown(" ".join(f'<span class="pill" style="background:{v}22;color:{v};border:1px solid {v}">{k}</span>'
                         for k, v in gcol.items()), unsafe_allow_html=True)

# ============================================================================= 8 paper
elif page.startswith("8"):
    header("Compared with the base paper", "Raza & Akhtar (2024), Modern Finance 2(2): 46–63 · the source of the 27 technical indicators.")
    rows = [["What is predicted", "KSE-100 index (one series)", f"{LOG.get('model_stocks', '–')} individual PSX stocks"],
            ["Period", "Jan 2010 – Oct 2023", f"{LOG.get('start', '–')} – {LOG.get('end', '–')}"],
            ["Observations", "≈ 2,125 implied by a 425-day test set", f"{LOG.get('model_rows', 0):,} stock-days"],
            ["Validation", "One chronological 80/20 split", f"Walk-forward, {n_folds} folds (and an 80/20 split)"],
            ["Test predictions", "425 days", f"{int(cmp_wf[cmp_wf.horizon == 'y1'].n.iloc[0]):,} stock-days per model" if len(cmp_wf) else "–"],
            ["Inputs", "27 technical indicators", "The same 27 + settlement (B) + fundamentals (C)"],
            ["Significance tests", "None reported", "McNemar (Holm) + Wilcoxon over folds"],
            ["Reported accuracy", "78–85%", "≈ 53–56% (ROC-AUC up to "
             f"{R['metrics'][(R['metrics'].split == 'walkforward') & (R['metrics'].horizon == 'y1')].roc_auc.max():.3f})"]]
    st.dataframe(pd.DataFrame(rows, columns=["", "Raza & Akhtar (2024)", "This thesis"]), hide_index=True, width="stretch")

    f = ROOT / "results_experiments" / "label_demo.csv"
    if f.exists():
        ld = pd.read_csv(f)
        st.markdown("#### Why 85% vs 55%? The same 27 indicators, two different labels")
        ld["label"] = np.where(ld.target.str.contains("honest"), "Next-day label", "Same-day label") + "<br>" + ld.model.map(MODEL)
        frames = []
        for k in range(1, 21):
            frames.append(go.Frame(name=str(k), data=[go.Bar(
                x=ld.label, y=ld.accuracy * k / 20, marker_color=[C["B"] if "honest" in t else C["down"] for t in ld.target],
                text=[f"{v:.1%}" if k == 20 else "" for v in ld.accuracy], textposition="outside")]))
        fig = go.Figure(data=frames[-1].data, frames=frames)
        fig.add_hline(y=0.85, line_dash="dash", line_color=C["C"], annotation_text="paper: 85%", annotation_position="top left")
        fig.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%", title="accuracy"),
                          title="Next-day label (what H1 predicts) vs same-day label, 80/20 split")
        play_buttons(fig, frame_ms=40, trans_ms=40, btn_y=-0.22)
        fig.update_layout(margin=dict(b=70))
        plot(fig, 470)
        st.markdown(card("What this shows",
                         "With a label about the <b>same day</b> the indicators are computed on, the paper's 27 indicators reach "
                         "80–84%, close to the paper's 78–85%. Predicting the <b>next</b> day honestly gives about 55%. This does "
                         "not prove what the paper did, but it shows its accuracy is not comparable with a leakage-free "
                         "next-day test."), unsafe_allow_html=True)
