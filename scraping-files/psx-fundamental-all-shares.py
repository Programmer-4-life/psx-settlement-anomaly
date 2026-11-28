import json
import re
import pandas as pd
import requests
from bs4 import BeautifulSoup


def get_stock_fundamentals(symbol):
    """Fetches all Highcharts fundamental metrics for a single PSX stock symbol

    and returns a consolidated DataFrame indexed by Year.
    """
    symbol = symbol.upper().strip()
    url = f"https://www.scstrade.com/stockscreening/SS_CompanySnapShot.aspx?symbol={symbol}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            " (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            print(
                f"[{symbol}] Failed to fetch page (Status code:"
                f" {response.status_code})"
            )
            return pd.DataFrame()
    except Exception as e:
        print(f"[{symbol}] Connection error: {e}")
        return pd.DataFrame()

    soup = BeautifulSoup(response.text, "html.parser")
    scripts = soup.find_all("script")

    def parse_container(container_id):
        for script in scripts:
            if script.string and container_id in script.string:
                pattern = (
                    r"['\"]#?"
                    + re.escape(container_id)
                    + r"['\"]\s*[\s\S]*?\}\s*\);"
                )
                match = re.search(pattern, script.string)
                js_block = match.group(0) if match else script.string

                cats_match = re.search(r"categories:\s*(\[[^\]]+\])", js_block)
                years = (
                    json.loads(cats_match.group(1).replace("'", '"'))
                    if cats_match
                    else []
                )

                series_matches = re.findall(
                    r"name:\s*['\"]([^'\"]+)['\"][\s\S]*?data:\s*(\[[^\]]+\])",
                    js_block,
                )

                series_dict = {}
                for series_name, data_str in series_matches:
                    clean_data = data_str.replace("'", '"')
                    series_dict[series_name] = json.loads(clean_data)

                if series_dict:
                    df = pd.DataFrame(series_dict)
                    if years and len(years) == len(df):
                        df.index = [str(y) for y in years]
                        df.index.name = "Year"
                    else:
                        df.index = df.index.astype(str)

                    # --- FIX FOR INVALID INDEX ERROR ---
                    # 1. Deduplicate index if any year repeats
                    if not df.index.is_unique:
                        df = df.loc[~df.index.duplicated(keep="first")]

                    # 2. Deduplicate column names if any match
                    if not df.columns.is_unique:
                        df = df.loc[:, ~df.columns.duplicated(keep="first")]

                    return df
        return pd.DataFrame()

    # Parse individual chart containers
    df_eps = parse_container("cont_eps")
    if not df_eps.empty:
        df_eps.columns = [f"EPS_{col}" for col in df_eps.columns]

    df_bv = parse_container("cont_bookvalue")
    df_sales = parse_container("cont_sales")
    df_margin = parse_container("cont_profitablility")

    df_cash = parse_container("cont_cash")
    if not df_cash.empty:
        df_cash.columns = ["Cash_Per_Share"]

    # Filter out empty DataFrames
    dfs = [
        d
        for d in [df_eps, df_bv, df_sales, df_margin, df_cash]
        if not d.empty
    ]

    if not dfs:
        print(f"[{symbol}] No fundamental charts found.")
        return pd.DataFrame()

    # Safely concatenate all dataframes along columns
    df_combined = pd.concat(dfs, axis=1)

    # Insert Symbol column and reset index for output
    df_combined.reset_index(inplace=True)
    df_combined.insert(0, "Symbol", symbol)

    return df_combined


def scrape_csv_symbols_to_csv(
    input_csv_path, output_csv_path="PSX_Stock_Fundamentals_By_Year.csv"
):
    """Reads stock symbols from an input CSV file, scrapes all fundamentals,

    and exports a flat CSV containing all metrics by symbol and year.
    """
    symbols_df = pd.read_csv(input_csv_path)

    symbols = (
        symbols_df["SYMBOL"].dropna().astype(str).str.strip().str.upper().unique()
    )
    print(f"Found {len(symbols)} symbol(s) to process: {list(symbols)}\n")

    all_stocks_data = []

    for sym in symbols:
        print(f"Scraping fundamentals for {sym}...")
        df_stock = get_stock_fundamentals(sym)
        if not df_stock.empty:
            all_stocks_data.append(df_stock)

    if not all_stocks_data:
        print("No fundamental data extracted.")
        return

    master_df = pd.concat(all_stocks_data, ignore_index=True)

    master_df.to_csv(output_csv_path, index=False)
    print(f"\nSuccessfully generated fundamental CSV file: {output_csv_path}")


# Execute pipeline
if __name__ == "__main__":
    INPUT_CSV = "psx_historical_data_clean.csv"

    scrape_csv_symbols_to_csv(
        input_csv_path=INPUT_CSV,
        output_csv_path="PSX_Stock_Fundamentals_By_Year.csv",
    )