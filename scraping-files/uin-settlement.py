"""NCCPL 'Sett Info UIN Wise' scraper (fixed).

The old version never changed the date on the page, so every date in the CSV held the same table
(the latest day's). This version:
  1. opens NCCPL market-information (SeleniumBase UC mode passes Cloudflare),
  2. clicks 'Unlisted TFC Report/Settlement' -> 'Sett Info UIN Wise',
  3. for each weekday asks for that date's data with the SAME request the Search button sends
     (POST /api/sett-info-uin-wise/data {"date": "YYYY-MM-DD"}), run inside the page so it carries the
     browser's Cloudflare cookies,
  4. checks that the reply is for the requested date (reply 'date' and every row's 'published_date'),
  5. appends the rows to the CSV at once (resume-safe). Dates already in the CSV are skipped; dates that
     NCCPL reports as empty (holidays) are written to nccpl_no_data_dates.txt and skipped next time too.

Output columns are unchanged, so the analysis code reads the new file as before.
"""
from datetime import datetime, timedelta
import json
import os
import time

import pandas as pd
from seleniumbase import SB

# ---------------- CONFIG ----------------
START_DATE = "01-06-2022"  # dd-mm-yyyy
END_DATE = "06-11-2026"    # dd-mm-yyyy
OUTPUT_CSV = "NCCPL_UIN_Settlement.csv"
NO_DATA_FILE = "nccpl_no_data_dates.txt"
BAD_BACKUP = "NCCPL_UIN_Settlement_BAD.csv"

URL = "https://www.nccpl.com.pk/market-information"
PARENT_TAB = "//button[contains(text(), 'Unlisted TFC Report/Settlement')]"
UIN_TAB = "button[data-bs-target='#sett-info-uin-wise']"
DELAY_BETWEEN_DATES = 0.7
MAX_RETRIES = 3

COLUMNS = ["Date", "Symbol", "Name", "Trade Volume", "Trade Value", "UIN Settlement Volume",
           "UIN Settlement Value", "UIN Percentage Volume", "UIN Percentage Value"]
API_FIELDS = ["symbol", "name", "trade_volume", "trade_value", "uin_settlement_volume",
              "uin_settlement_value", "uin_percentage_volume", "uin_percentage_value"]

FETCH_JS = """
const cb = arguments[arguments.length - 1];
const tok = document.querySelector('meta[name="csrf-token"]');
const headers = {'Content-Type': 'application/json', 'Accept': 'application/json',
                 'X-Requested-With': 'XMLHttpRequest'};
if (tok) headers['X-CSRF-TOKEN'] = tok.content;
fetch('/api/sett-info-uin-wise/data', {method: 'POST', headers: headers, credentials: 'same-origin',
                                       body: JSON.stringify({date: arguments[0]})})
  .then(r => r.text().then(t => cb(JSON.stringify({status: r.status, body: t}))))
  .catch(e => cb(JSON.stringify({status: -1, body: String(e)})));
"""


def daterange(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def quarantine_bad_file():
    """If the existing CSV is the old repeated-snapshot output, move it aside so its dates are not 'done'."""
    if not os.path.exists(OUTPUT_CSV):
        return
    df = pd.read_csv(OUTPUT_CSV, dtype=str)
    if df["Date"].nunique() < 5:
        return
    per_symbol = df.groupby("Symbol")["UIN Percentage Volume"].nunique()
    if (per_symbol > 1).mean() < 0.05:          # nobody's ratio ever changes -> repeated snapshot
        os.replace(OUTPUT_CSV, BAD_BACKUP)
        print(f"Old {OUTPUT_CSV} is a repeated snapshot ({df['Date'].nunique()} dates, constant per symbol). "
              f"Moved to {BAD_BACKUP}; starting a clean file.")


def already_done():
    done = set()
    if os.path.exists(OUTPUT_CSV):
        done |= set(pd.read_csv(OUTPUT_CSV, usecols=["Date"], dtype=str)["Date"])
    if os.path.exists(NO_DATA_FILE):
        with open(NO_DATA_FILE, encoding="utf-8") as f:
            done |= {line.strip() for line in f if line.strip()}
    return done


def open_tab(sb):
    sb.uc_open_with_reconnect(URL, reconnect_time=4)
    if sb.is_element_visible('iframe[src*="challenge-platform"]'):
        sb.uc_gui_click_captcha()
    sb.wait_for_element_clickable(PARENT_TAB, timeout=30)
    sb.click(PARENT_TAB)
    sb.wait_for_element_present(UIN_TAB, timeout=15)
    sb.execute_script("document.querySelector(arguments[0]).click()", UIN_TAB)
    time.sleep(2)
    sb.driver.set_script_timeout(60)


def fetch_day(sb, iso):
    """Returns list of row dicts (empty list = NCCPL has no data for that date). Raises on any problem."""
    raw = json.loads(sb.driver.execute_async_script(FETCH_JS, iso))
    if raw["status"] != 200:
        raise RuntimeError(f"HTTP {raw['status']}: {raw['body'][:120]}")
    j = json.loads(raw["body"])
    if not j.get("success", False):
        raise RuntimeError(f"success=false: {raw['body'][:120]}")
    if str(j.get("date")) != iso:
        raise RuntimeError(f"reply is for {j.get('date')}, asked {iso}")
    rows = j.get("sett") or []
    wrong = [r.get("published_date") for r in rows if r.get("published_date") != iso]
    if wrong:
        raise RuntimeError(f"{len(wrong)} rows have published_date != {iso} (e.g. {wrong[0]})")
    return rows


def main():
    start = datetime.strptime(START_DATE, "%d-%m-%Y")
    end = datetime.strptime(END_DATE, "%d-%m-%Y")
    quarantine_bad_file()
    done = already_done()
    write_header = not os.path.exists(OUTPUT_CSV)
    todo = [d for d in daterange(start, end) if d.strftime("%d-%m-%Y") not in done]
    print(f"{len(todo)} weekdays to fetch ({len(done)} already done or known holidays).")

    with SB(uc=True, test=False) as sb:
        open_tab(sb)
        for i, d in enumerate(todo, 1):
            iso, ddmmyy = d.strftime("%Y-%m-%d"), d.strftime("%d-%m-%Y")
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    rows = fetch_day(sb, iso)
                    break
                except Exception as e:
                    print(f"[{ddmmyy}] attempt {attempt} failed: {e}")
                    time.sleep(5 * attempt)
                    try:
                        open_tab(sb)            # Cloudflare may have re-challenged: reload the page
                    except Exception as e2:
                        print(f"   reload failed: {e2}")
            else:
                print(f"[{ddmmyy}] SKIPPED after {MAX_RETRIES} attempts (will retry on next run)")
                continue

            if rows:
                out = pd.DataFrame([[ddmmyy] + [r.get(k) for k in API_FIELDS] for r in rows], columns=COLUMNS)
                out.to_csv(OUTPUT_CSV, mode="a", header=write_header, index=False)
                write_header = False
                print(f"[{ddmmyy}] {len(rows)} rows  ({i}/{len(todo)})")
            else:
                with open(NO_DATA_FILE, "a", encoding="utf-8") as f:
                    f.write(ddmmyy + "\n")
                print(f"[{ddmmyy}] no data (holiday)  ({i}/{len(todo)})")
            time.sleep(DELAY_BETWEEN_DATES)
    print("Finished.")


if __name__ == "__main__":
    main()
