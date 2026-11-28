import time
import os
import pandas as pd
from datetime import datetime, timedelta
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup

def setup_driver():
    chrome_options = Options()
    # chrome_options.add_argument("--headless") # Uncomment later to run silently
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    return driver

def scrape_psx_historical(start_date, end_date, output_filename="psx_historical_data_clean.csv"):
    driver = setup_driver()
    url = "https://dps.psx.com.pk/historical"
    
    date_range = pd.bdate_range(start=start_date, end=end_date)
    
    # Checkpoint/Resume: Load already scraped dates if the file exists
    scraped_dates = set()
    if os.path.exists(output_filename):
        try:
            existing_df = pd.read_csv(output_filename)
            if 'Date' in existing_df.columns:
                scraped_dates = set(existing_df['Date'].astype(str).unique())
                print(f"Resuming... Found {len(scraped_dates)} already scraped dates in {output_filename}.")
        except Exception:
            print("Existing CSV found but could not read dates. Starting fresh or appending carefully.")

    consecutive_empty = 0
    empty_retry_dates = []
    last_saved = None
    driver.get(url)
    print("Loading PSX Portal...")
    time.sleep(4) 
    
    for current_date in date_range:
        date_str = current_date.strftime('%Y-%m-%d')
        
        if date_str in scraped_dates:
            print(f"Skipping {date_str} (already scraped)")
            continue
            
        print(f"\nScraping data for: {date_str}")
        daily_dfs = []
        
        try:
            # 1. Enter the date and click search
            date_input = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "//input[@type='date' or @name='date']"))
            )
            driver.execute_script(f"arguments[0].value = '{date_str}';", date_input)
            
            search_button = date_input.find_element(
                By.XPATH, 
                "./following::button[contains(translate(text(), 'search', 'SEARCH'), 'SEARCH')][1]"
            )
            driver.execute_script("arguments[0].click();", search_button)
            time.sleep(3) # Wait for initial table to load
            
            # 2. Loop through the pagination safely
            page_num = 1
            
            while True:
                soup = BeautifulSoup(driver.page_source, 'lxml')
                table = soup.find('table')
                
                if not table:
                    break # No table found
                    
                df = pd.read_html(str(table))[0]
                
                if df.empty:
                    break
                    
                daily_dfs.append(df)
                print(f"  - Scraped page {page_num} ({len(df)} rows)")
                
                # Memorize the very first value in the table to verify when the NEXT page has loaded
                first_row_value = df.iloc[0, 0] 
                
                try:
                    next_btn = driver.find_element(By.CSS_SELECTOR, ".paginate_button.next, .page-item.next")
                    
                    if "disabled" in next_btn.get_attribute("class"):
                        break # We are on the last page
                    
                    # Click "Next"
                    driver.execute_script("arguments[0].click();", next_btn)
                    page_num += 1
                    
                    # SMART WAIT: Wait until the first row's value changes
                    wait_time = 0
                    while wait_time < 5: # Max wait 5 seconds per page
                        time.sleep(0.5)
                        temp_soup = BeautifulSoup(driver.page_source, 'lxml')
                        temp_table = temp_soup.find('table')
                        if temp_table:
                            temp_df = pd.read_html(str(temp_table))[0]
                            if not temp_df.empty and temp_df.iloc[0, 0] != first_row_value:
                                break 
                        wait_time += 0.5
                        
                except Exception:
                    break # Next button not found

            # 3. Process day data and append immediately to CSV (Checkpointing)
            if daily_dfs:
                final_daily_df = pd.concat(daily_dfs, ignore_index=True)
                final_daily_df['Date'] = date_str 
                
                # STRICT DUPLICATE REMOVAL: Drop duplicates based strictly on the Symbol column (1st column)
                first_column_name = final_daily_df.columns[0]
                final_daily_df = final_daily_df.drop_duplicates(subset=[first_column_name], keep='first')
                
                # Clean row-level condition (removing hyphen symbols as requested in your cleaner)
                if 'SYMBOL' in final_daily_df.columns:
                    final_daily_df = final_daily_df[~final_daily_df['SYMBOL'].str.contains('-', na=False)].copy()

                # STALE-PAGE GUARD: if the table is (almost) the same as the last saved day, the page did not
                # refresh (or it is a holiday showing the previous session). Do not save; a re-run retries it.
                if last_saved is not None and 'SYMBOL' in final_daily_df.columns:
                    cmp_cols = [c for c in ('SYMBOL', 'CLOSE', 'VOLUME') if c in final_daily_df.columns]
                    cur = final_daily_df[cmp_cols].astype(str)
                    same = cur.merge(last_saved[cmp_cols].astype(str), how='inner').shape[0] / max(len(cur), 1)
                    if same > 0.9:
                        print(f"--> {date_str}: table is {same:.0%} identical to the previous saved day -> stale page/holiday, NOT saved.")
                        with open("scrape_debug.log", "a", encoding="utf-8") as lf:
                            lf.write(f"{date_str}\tSTALE {same:.0%} identical to previous saved day\n")
                        continue
                last_saved = final_daily_df

                # Append directly to CSV file so progress is saved instantly
                file_exists = os.path.exists(output_filename)
                final_daily_df.to_csv(output_filename, mode='a', index=False, header=not file_exists)
                
                print(f"--> Saved {len(final_daily_df)} unique rows for {date_str} to disk.")
            else:
                # Empty result: could be a real holiday OR the site throttling/blocking us.
                # Save what the page actually says so the two can be told apart.
                try:
                    body = driver.find_element(By.TAG_NAME, "body").text[:300].replace("\n", " | ")
                except Exception:
                    body = "<no body>"
                with open("scrape_debug.log", "a", encoding="utf-8") as lf:
                    lf.write(f"{date_str}\t{body}\n")
                consecutive_empty += 1
                print(f"--> No data found for {date_str} (holiday or blocked; streak={consecutive_empty}).")
                if consecutive_empty >= 5:
                    # No PSX holiday run is this long for weekdays -> almost surely blocked. Cool down + new browser.
                    print("!! 5 empty weekdays in a row: restarting browser after 120s cool-down. See scrape_debug.log")
                    driver.quit()
                    time.sleep(120)
                    driver = setup_driver()
                    driver.get(url)
                    time.sleep(4)
                    consecutive_empty = 0
                    empty_retry_dates.append(date_str)
                continue
            consecutive_empty = 0

        except Exception as e:
            print(f"--> Failed on {date_str}. Error: {type(e).__name__}")
            time.sleep(3)
            
    driver.quit()
    if empty_retry_dates:
        print(f"Possible blocked stretches ended at: {empty_retry_dates}. Just re-run the script - it resumes and retries every date that has no rows saved.")
    print("Scraping session finished.")

if __name__ == "__main__":
    START_DATE = datetime(2022, 6, 1)
    END_DATE = datetime(2026, 11, 6)
    output_filename = "psx_historical_data_clean.csv"
    
    print(f"Starting scrape from {START_DATE.strftime('%Y-%m-%d')} to {END_DATE.strftime('%Y-%m-%d')}")
    
    scrape_psx_historical(START_DATE, END_DATE, output_filename=output_filename)
    print(f"Process complete! Data is stored in {output_filename}")