import streamlit as st
import yfinance as yf
import pandas as pd
import time
from datetime import datetime
import pytz

# --- 1. APP CONFIGURATION (The "Frontend" Setup) ---
st.set_page_config(
    page_title="RupeeRise Live Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed" # Focus on data
)

# Custom CSS for that "Bloomberg Terminal" look
st.markdown("""
<style>
    .big-font {font-size: 24px !important; font-weight: bold; color: #2C3E50;}
    .metric-container {background-color: #f8f9fa; border-left: 5px solid #2980b9; padding: 10px; margin-bottom: 10px;}
    .buy-signal {color: #27ae60; font-weight: bold;}
    .sell-signal {color: #c0392b; font-weight: bold;}
    .stDataFrame {font-family: 'Roboto', sans-serif;}
</style>
""", unsafe_allow_html=True)

# --- 2. THE BACKEND (Hidden Logic) ---
# This runs invisibly to fetch data and process algorithms

# Expert Watchlist: Mapped to Yahoo Finance Tickers
ETF_WATCHLIST = {
    # Core
    "NIFTYBEES.NS": "^NSEI",       # Nifty 50
    "BANKBEES.NS": "^NSEBANK",     # Bank Nifty
    "JUNIORBEES.NS": "^NSMIDCP",   # Nifty Next 50 (Proxy)
    "MID150BEES.NS": "^CNXMID",    # Midcap 150
    # Sector
    "ITBEES.NS": "^CNXIT",         # IT Sector
    "AUTOBEES.NS": "^CNXAUTO",     # Auto Sector
    "PHARMABEES.NS": "^CNXPHR",    # Pharma
    "PSUBNKBEES.NS": "^CNXPSU",    # PSU Banks
    # Commodities / Global
    "GOLDBEES.NS": "GC=F",         # Gold Futures
    "SILVERBEES.NS": "SI=F",       # Silver Futures
    "MON100.NS": "^NDX",           # Nasdaq 100
    "MAFANG.NS": "^NYFANG",        # NYSE FANG+
}

def get_ist_time():
    utc_now = datetime.now(pytz.utc)
    ist_now = utc_now.astimezone(pytz.timezone('Asia/Kolkata'))
    return ist_now.strftime('%H:%M:%S')

def calculate_market_data():
    """
    The engine: Fetches prices, calculates iNAV, and detects opportunities.
    """
    data_rows = []
    
    for etf_ticker, bench_ticker in ETF_WATCHLIST.items():
        try:
            # Fetch ETF and Benchmark data
            etf = yf.Ticker(etf_ticker)
            bench = yf.Ticker(bench_ticker)
            
            # Get 2 days of history to calculate changes
            etf_hist = etf.history(period="2d")
            bench_hist = bench.history(period="2d")
            
            if len(etf_hist) < 2 or len(bench_hist) < 1:
                continue

            # ETF Data
            ltp = etf_hist['Close'].iloc[-1]
            prev_close = etf_hist['Close'].iloc[-2]
            
            # Benchmark Data (for iNAV)
            bench_now = bench_hist['Close'].iloc[-1]
            bench_prev = bench_hist['Close'].iloc[-2] if len(bench_hist) > 1 else bench_now
            
            # Algorithms
            # 1. Real-time Index Change
            index_change_pct = (bench_now - bench_prev) / bench_prev
            
            # 2. Implied iNAV (Fair Value)
            inav = prev_close * (1 + index_change_pct)
            
            # 3. Premium / Discount %
            prem_disc = ((ltp - inav) / inav) * 100
            
            # 4. Signal Generation
            signal = "HOLD"
            if prem_disc < -0.3: signal = "🟢 BUY"     # Discount > 0.3%
            if prem_disc < -1.0: signal = "💎 STRONG BUY" # Discount > 1%
            if prem_disc > 0.5: signal = "🔴 SELL"     # Premium > 0.5%
            if prem_disc > 1.5: signal = "⚠️ AVOID"    # High Premium

            data_rows.append({
                "ETF": etf_ticker.replace(".NS", ""),
                "Price (₹)": round(ltp, 2),
                "iNAV (₹)": round(inav, 2),
                "P/D %": round(prem_disc, 2),
                "Signal": signal
            })
            
        except Exception:
            continue
            
    return pd.DataFrame(data_rows)

# --- 3. THE FRONTEND DISPLAY (What you see) ---

# Header
st.title("RupeeRise ETF Terminal 🚀")
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("Live Arbitrage & Fair Value Scanner")
with col_h2:
    if st.button("🔄 Force Refresh"):
        st.rerun()

# Auto-Refresh Logic (Simulates a Live Feed)
if 'last_run' not in st.session_state:
    st.session_state['last_run'] = time.time()

# Main Data Container
placeholder = st.empty()

with placeholder.container():
    # Fetch Data (The backend runs here)
    with st.spinner('Scanning NSE data...'):
        df = calculate_market_data()

    if not df.empty:
        # Sort so "Opportunities" (Discounts) are at the top
        df = df.sort_values(by="P/D %", ascending=True)

        # 1. Top Alerts Section
        st.markdown("### ⚡ Actionable Alerts")
        col1, col2, col3 = st.columns(3)
        
        # Best Buy
        best_buy = df.iloc[0]
        with col1:
            st.markdown(f"""
            <div class="metric-container">
                <small>Top Buy Opportunity</small><br>
                <span class="big-font">{best_buy['ETF']}</span><br>
                <span class="buy-signal">{best_buy['P/D %']}% Discount</span>
            </div>
            """, unsafe_allow_html=True)
            
        # Most Overpriced
        most_expensive = df.sort_values(by="P/D %", ascending=False).iloc[0]
        with col2:
            st.markdown(f"""
            <div class="metric-container">
                <small>Most Expensive (Avoid)</small><br>
                <span class="big-font">{most_expensive['ETF']}</span><br>
                <span class="sell-signal">+{most_expensive['P/D %']}% Premium</span>
            </div>
            """, unsafe_allow_html=True)
            
        # Market Status
        with col3:
            st.markdown(f"""
            <div class="metric-container">
                <small>Last Update</small><br>
                <span class="big-font">{get_ist_time()}</span><br>
                <span>Scanning {len(df)} ETFs</span>
            </div>
            """, unsafe_allow_html=True)

        # 2. The Main Data Table
        st.markdown("### 📋 Live Market Watch")
        
        # Color Coding for the Table
        def highlight_opportunities(val):
            if 'BUY' in str(val): return 'color: green; font-weight: bold'
            if 'SELL' in str(val): return 'color: red; font-weight: bold'
            if 'AVOID' in str(val): return 'color: red; font-weight: bold'
            return ''

        st.dataframe(
            df.style.map(highlight_opportunities, subset=['Signal'])
            .format({"Price (₹)": "{:.2f}", "iNAV (₹)": "{:.2f}", "P/D %": "{:+.2f}%"}),
            use_container_width=True,
            height=600
        )
    else:
        st.error("Market Data Unavailable. Try Refreshing.")

# Auto-Refresh Footer (Loops every 60 seconds)
time.sleep(60) 
st.rerun()
