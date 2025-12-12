import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import io

# --- APP CONFIGURATION ---
st.set_page_config(page_title="RupeeRise Universal Scanner", layout="wide", page_icon="🏢")

# --- 1. THE SMART ENGINE (Benchmark Mapper) ---
# This dictionary maps keywords in the ETF name to their Yahoo Finance Benchmark Ticker
BENCHMARK_RULES = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK": "^NSEBANK",
    "PSU BANK": "^CNXPSU",
    "IT": "^CNXIT",
    "AUTO": "^CNXAUTO",
    "PHARMA": "^CNXPHR",
    "FMCG": "^CNXFMCG",
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "NASDAQ": "^NDX",
    "FANG": "^NYFANG",
    "LIQUID": "^NSEI", # Proxy (Debt is hard to track live, assuming flat/market)
    "MIDCAP": "^NSMIDCP",
    "NEXT 50": "^NSMIDCP", # Proxy
    "NEXT50": "^NSMIDCP",
    "MOMENTUM": "^NSEI",   # Smart Beta generally correlates to Nifty for direction
    "QUALITY": "^NSEI",
    "LOW VOL": "^NSEI",
}

@st.cache_data
def get_all_nse_etfs():
    """
    Fetches the official CSV from NSE Archives to get the latest list of ALL symbols.
    Filters for ETFs only.
    """
    try:
        # Official NSE Equity List URL
        url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')))
        
        # Filter: Unfortunately, NSE doesn't explicitly flag ETFs in this specific CSV easily.
        # We rely on specific naming conventions or ISINs, but for this 'Ready to Use' version,
        # we will use a fallback list of the top 150 most traded ETFs if the live fetch is too messy,
        # OR we filter by names containing "ETF" or "BEES".
        
        # Robust filtering for ETFs
        df = df[df['NAME OF COMPANY'].str.contains("ETF|BeES|Fund", case=False, na=False)]
        
        # Clean Tickers for Yahoo Finance (Append .NS)
        df['Yahoo_Ticker'] = df['SYMBOL'] + ".NS"
        return df[['SYMBOL', 'Yahoo_Ticker', 'NAME OF COMPANY']]
        
    except Exception as e:
        st.error(f"Could not fetch live list from NSE. Using offline fallback. Error: {e}")
        # Fallback: A hardcoded list of the top 50 most popular for reliability
        data = {
            'SYMBOL': ['NIFTYBEES', 'BANKBEES', 'GOLDBEES', 'SILVERBEES', 'JUNIORBEES', 'LIQUIDBEES', 'CPSEETF', 'ITBEES', 'MON100', 'MAFANG'],
            'NAME OF COMPANY': ['Nippon Nifty 50', 'Nippon Bank', 'Nippon Gold', 'Nippon Silver', 'Nippon Next 50', 'Nippon Liquid', 'CPSE ETF', 'Nippon IT', 'Motilal Nasdaq', 'Mirae Fang']
        }
        df = pd.DataFrame(data)
        df['Yahoo_Ticker'] = df['SYMBOL'] + ".NS"
        return df

def guess_benchmark(etf_name):
    """
    The 'Brain': Assigns a benchmark based on the name.
    """
    name_upper = etf_name.upper()
    for keyword, ticker in BENCHMARK_RULES.items():
        if keyword in name_upper:
            return ticker
    return "^NSEI" # Default to Nifty 50 if unknown

# --- 2. DATA FETCHING (Bulk Mode) ---
def fetch_universal_data(df_etfs):
    
    # 1. Assign Benchmarks
    df_etfs['Benchmark'] = df_etfs['NAME OF COMPANY'].apply(guess_benchmark)
    
    # 2. Bulk Download ETF Data (Much faster than loops)
    etf_list = df_etfs['Yahoo_Ticker'].tolist()
    # Also fetch all unique benchmarks
    bench_list = list(set(df_etfs['Benchmark'].tolist()))
    
    # Combined Download
    all_tickers = etf_list + bench_list
    
    status_text = st.empty()
    status_text.info("📡 Connecting to Exchange... Downloading data for all ETFs...")
    
    # Fetch 5 days to handle weekends/holidays safely
    data = yf.download(all_tickers, period="5d", group_by='ticker', progress=False)
    
    results = []
    
    for index, row in df_etfs.iterrows():
        ticker = row['Yahoo_Ticker']
        bench = row['Benchmark']
        name = row['NAME OF COMPANY']
        
        try:
            # Check if we have data for this ticker
            if ticker not in data.columns.levels[0]:
                continue
                
            # Get Ticker Data
            ticker_df = data[ticker]
            # Get Benchmark Data
            bench_df = data[bench]
            
            # Check for empty data
            if ticker_df.empty or bench_df.empty:
                continue

            # Latest Prices
            # Drop NA to handle cases where ETF traded today but Benchmark (e.g. US) didn't yet
            ticker_series = ticker_df['Close'].dropna()
            bench_series = bench_df['Close'].dropna()

            if len(ticker_series) < 2 or len(bench_series) < 2:
                continue

            ltp = ticker_series.iloc[-1]
            prev_close = ticker_series.iloc[-2]
            
            # Benchmark math for iNAV
            # We align dates. If dates mismatch (e.g., US vs India time), use last available.
            bench_now = bench_series.iloc[-1]
            bench_prev = bench_series.iloc[-2]
            
            index_change = (bench_now - bench_prev) / bench_prev
            inav = prev_close * (1 + index_change)
            
            prem_disc = ((ltp - inav) / inav) * 100
            
            # Volume check (Liquidity Filter)
            vol = ticker_df['Volume'].iloc[-1]
            
            if vol > 0: # Only show active ETFs
                results.append({
                    "Symbol": row['SYMBOL'],
                    "Name": name,
                    "Price": round(ltp, 2),
                    "iNAV": round(inav, 2),
                    "P/D %": round(prem_disc, 2),
                    "Benchmark Used": bench,
                    "Volume": vol
                })
                
        except Exception as e:
            continue
            
    status_text.empty()
    return pd.DataFrame(results)

# --- 3. UI LAYOUT ---
st.title("🇮🇳 RupeeRise Universal ETF Scanner")
st.markdown("Analyzing the entire NSE ETF Universe using Smart Benchmark Mapping.")

if st.button("🚀 Scan All NSE ETFs"):
    
    # Step 1: Get the Universe
    with st.spinner("Fetching Master List from NSE Archives..."):
        etf_master_df = get_all_nse_etfs()
        st.success(f"Found {len(etf_master_df)} potential ETFs listed on NSE.")
    
    # Step 2: Fetch & Process
    with st.spinner("Crunching numbers... this may take 10-15 seconds..."):
        final_df = fetch_universal_data(etf_master_df)
    
    if not final_df.empty:
        # Formatting
        final_df = final_df.sort_values(by='P/D %')
        
        # Separate Displays
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💎 Top Discounts (Buy)")
            st.dataframe(final_df[final_df['P/D %'] < 0].head(20).style.format({"P/D %": "{:.2f}%", "Price": "{:.2f}"}))
            
        with col2:
            st.subheader("⚠️ High Premiums (Sell/Avoid)")
            st.dataframe(final_df[final_df['P/D %'] > 0].sort_values('P/D %', ascending=False).head(20).style.format({"P/D %": "{:.2f}%"}))
        
        # Full Data Download
        st.subheader("📥 Download Full Universe Report")
        csv = final_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV", csv, "rupeerise_all_etfs.csv", "text/csv")
        
    else:
        st.error("No data returned. Market might be closed or API connection failed.")

# Guide for the Expert
with st.expander("ℹ️ How the 'Smart Mapper' works"):
    st.write("""
    Since NSE has 190+ ETFs, we cannot hardcode benchmarks for all. 
    This app scans the ETF Name. 
    * If it sees **'GOLD'**, it compares against **Gold Futures (GC=F)**.
    * If it sees **'NASDAQ'**, it compares against **Nasdaq 100 (^NDX)**.
    * If it sees **'BANK'**, it compares against **Nifty Bank (^NSEBANK)**.
    * Default: **Nifty 50**.
    """)
