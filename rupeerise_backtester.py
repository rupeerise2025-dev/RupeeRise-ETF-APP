import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- PAGE CONFIG ---
st.set_page_config(page_title="RupeeRise Backtesting Tool", page_icon="📈", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main-header {font-size: 30px; font-weight: bold; color: #1f77b4;}
    .stat-card {background-color: #f0f2f6; padding: 15px; border-radius: 10px; text-align: center;}
    .stat-val {font-size: 24px; font-weight: bold; color: #333;}
    .stat-label {font-size: 14px; color: #666;}
</style>
""", unsafe_allow_html=True)

# --- TICKER MAP (Reliable NSE Tickers) ---
# We use standard ETF tickers. 
# --- COMPREHENSIVE NSE ETF LIST ---
# Grouped by Category for easier finding in the dropdown
# --- MASTER NSE ETF LIST (Updated for RupeeRise) ---
# Format: "Display Name" : "Yahoo_Ticker.NS"
TICKERS = {
    # --- 1. EQUITY: MARKET CAP (The Core) ---
    "Nifty 50 (Nippon)": "NIFTYBEES.NS",
    "Nifty Next 50 (JuniorBees)": "JUNIORBEES.NS",
    "Sensex (SBI)": "SETFNN50.NS",
    "Nifty Midcap 150 (Nippon)": "MID150BEES.NS",
    "Nifty Midcap 100 (Motilal)": "MOM100.NS",
    "Nifty Smallcap 250 (Motilal)": "MOLOTUS.NS",
    "Nifty Total Market (Nippon)": "NIFTYTOTAL.NS", # Very new, tracks 750 stocks
    
    # --- 2. SECTORAL: HEALTH & PHARMA ---
    "Healthcare (ICICI) - Hospitals/Diagnostics": "ICICIPHARM.NS", # Tracks Nifty Healthcare
    "Pharma (Nippon) - Drug Makers": "PHARMABEES.NS",
    
    # --- 3. SECTORAL: BANKS & FINANCE ---
    "Bank Nifty (Nippon)": "BANKBEES.NS",
    "Private Bank (SBI)": "SETFPRIVBK.NS",
    "PSU Bank (Nippon)": "PSUBNKBEES.NS",
    "Nifty Financial Services (Kotak)": "KOTAKBKETF.NS", 
    
    # --- 4. SECTORAL: OTHERS ---
    "IT Tech (Nippon)": "ITBEES.NS",
    "Auto (Nippon)": "AUTOBEES.NS",
    "FMCG (Nippon)": "FMCGIETF.NS",
    "Metal (ICICI)": "ICICIMETAL.NS",
    "Infra (Nippon)": "INFRABEES.NS",
    "Realty (Kotak)": "KOTAKREAL.NS",
    
    # --- 5. THEMATIC (Niche Growth) ---
    "India Consumption (Nippon)": "CONSUMBEES.NS",
    "MNC Companies (Kotak)": "KOTAKMNC.NS",
    "India Digital (Tata)": "TATADIGITL.NS",
    "Services Sector (HDFC)": "HDFCSER.NS",
    "ESG (Mirae Asset)": "ESG.NS",
    "CPSE (Govt PSUs)": "CPSEETF.NS",
    "Bharat 22 (Govt Divestment)": "ICICIB22.NS",
    
    # --- 6. SMART BETA (Factors) ---
    "Momentum 30 (Nippon)": "MOMENTUM30.NS",
    "Alpha 50 (Kotak)": "ALPHA.NS",
    "Low Volatility 30 (ICICI)": "LOWVOL1.NS",
    "Quality 50 (SBI)": "SETFQUALITY.NS",
    "Value 20 (Nippon)": "NV20BEES.NS",
    "Dividend Opportunities (Tata)": "TATAETFDIV.NS",
    
    # --- 7. GLOBAL (International) ---
    "Nasdaq 100 (Motilal)": "MON100.NS",
    "NYSE FANG+ (Mirae)": "MAFANG.NS",
    "Hang Seng Tech (Mirae)": "MAHKTECH.NS",
    "S&P 500 Top 50 (Mirae)": "MASPTOP50.NS",
    
    # --- 8. COMMODITIES (Hedges) ---
    "Gold (Nippon)": "GOLDBEES.NS",
    "Silver (Nippon)": "SILVERBEES.NS",
    
    # --- 9. DEBT & CASH (Safety) ---
    "Liquid Cash (Nippon)": "LIQUIDBEES.NS",
    "G-Sec 10 Year (Nippon)": "GSEC10YEAR.NS",
    "Bharat Bond 2030 (Edelweiss)": "EBBETF0430.NS",
    "SDL State Debt (Nippon)": "SDL26BEES.NS",
}

# --- HELPER FUNCTIONS ---
def fetch_data(tickers, period_years):
    """Fetches historical adjusted close prices."""
    start_date = (datetime.now() - timedelta(days=period_years*365)).strftime('%Y-%m-%d')
    data = yf.download(tickers, start=start_date, progress=False)['Close']
    return data

def calculate_metrics(daily_returns):
    """Calculates CAGR, Volatility, Sharpe, Drawdown."""
    # CAGR
    total_return = (1 + daily_returns).prod() - 1
    days = len(daily_returns)
    cagr = (1 + total_return) ** (252 / days) - 1
    
    # Volatility (Annualized)
    volatility = daily_returns.std() * np.sqrt(252)
    
    # Sharpe Ratio (Assuming 6% Risk Free Rate)
    rf = 0.06
    sharpe = (cagr - rf) / volatility
    
    # Max Drawdown
    cumulative_returns = (1 + daily_returns).cumprod()
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    max_drawdown = drawdown.min()
    
    return cagr, volatility, sharpe, max_drawdown

# --- MAIN APP ---
st.markdown('<div class="main-header">🚀 RupeeRise Portfolio Backtester</div>', unsafe_allow_html=True)
st.markdown("Design your ETF portfolio and test it against historical data.")

# --- SIDEBAR: PORTFOLIO BUILDER ---
st.sidebar.header("🛠 Build Your Portfolio")

# 1. Select Assets
# NOTE: The 'default' names must MATCH the keys in the TICKERS dictionary exactly.
selected_assets = st.sidebar.multiselect(
    "Select ETFs",
    options=list(TICKERS.keys()),
    # Make sure these strings exist in the NEW list above!
    default=["Nifty 50 (Nippon)", "Gold (Nippon)"] 
)
# 2. Assign Weights
weights = {}
st.sidebar.subheader("Assign Allocations (%)")
total_weight = 0

for asset in selected_assets:
    w = st.sidebar.number_input(f"{asset} %", min_value=0, max_value=100, value=50, step=5)
    weights[TICKERS[asset]] = w / 100.0
    total_weight += w

if total_weight != 100:
    st.sidebar.error(f"Total Allocation must be 100%. Current: {total_weight}%")
else:
    st.sidebar.success("Allocation Verified: 100%")

# 3. Select Timeframe
period = st.sidebar.radio("Backtest Period", [3, 5], format_func=lambda x: f"{x} Years")
initial_capital = st.sidebar.number_input("Initial Investment (₹)", value=100000, step=10000)

# --- RUN BACKTEST ---
if st.sidebar.button("Run Backtest ⚡", type="primary"):
    if total_weight == 100 and selected_assets:
        with st.spinner("Fetching historical data and simulating returns..."):
            
            # 1. Fetch Data
            selected_tickers = [TICKERS[a] for a in selected_assets]
            # Add Benchmark (Nifty 50)
            all_tickers = selected_tickers + ["NIFTYBEES.NS"] 
            
            df = fetch_data(all_tickers, period)
            
            # Clean Data (Drop NaNs)
            df.dropna(inplace=True)
            
            if df.empty:
                st.error("Not enough historical data for these ETFs. Try a shorter period (some ETFs are new).")
            else:
                # 2. Normalize to 100 (Rebased)
                normalized = df / df.iloc[0] * 100
                
                # 3. Calculate Portfolio Value (Daily Rebalancing Assumption for Index-like behavior)
                # Weighted Sum of the normalized prices (Simulates Buy & Hold of fixed qty roughly)
                # Ideally, we calculate daily weighted returns.
                
                pct_change = df.pct_change().dropna()
                
                # Portfolio Daily Returns
                portfolio_returns = pct_change[selected_tickers].dot(pd.Series(weights))
                benchmark_returns = pct_change["NIFTYBEES.NS"]
                
                # Wealth Index (Growth of Initial Capital)
                portfolio_equity = initial_capital * (1 + portfolio_returns).cumprod()
                benchmark_equity = initial_capital * (1 + benchmark_returns).cumprod()
                
                # Metrics
                p_cagr, p_vol, p_sharpe, p_dd = calculate_metrics(portfolio_returns)
                b_cagr, b_vol, b_sharpe, b_dd = calculate_metrics(benchmark_returns)
                
                # --- DISPLAY RESULTS ---
                
                # A. Summary Cards
                st.subheader("📊 Performance Summary")
                c1, c2, c3, c4 = st.columns(4)
                
                # Helper for color
                def get_color(val, benchmark_val, inverse=False):
                    if inverse:
                        return "green" if val > benchmark_val else "red" # For Drawdown (Logic flipped below)
                    return "green" if val > benchmark_val else "red"

                with c1:
                    st.metric("Final Value", f"₹{portfolio_equity.iloc[-1]:,.0f}", 
                              delta=f"{(portfolio_equity.iloc[-1] - initial_capital):,.0f} Profit")
                with c2:
                    st.metric("CAGR (Annual Return)", f"{p_cagr*100:.2f}%", 
                              delta=f"{(p_cagr-b_cagr)*100:.2f}% vs Nifty")
                with c3:
                    st.metric("Max Drawdown (Risk)", f"{p_dd*100:.2f}%", 
                              delta=f"{(p_dd-b_dd)*100:.2f}% vs Nifty", delta_color="inverse")
                with c4:
                    st.metric("Sharpe Ratio", f"{p_sharpe:.2f}", 
                              help="Higher is better. >1 is good.")

                # B. The Chart
                st.subheader("📈 Wealth Growth Curve")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=portfolio_equity.index, y=portfolio_equity, mode='lines', name='RupeeRise Strategy', line=dict(color='green', width=2)))
                fig.add_trace(go.Scatter(x=benchmark_equity.index, y=benchmark_equity, mode='lines', name='Nifty 50 Benchmark', line=dict(color='gray', dash='dot')))
                
                fig.update_layout(
                    title=f"Growth of ₹{initial_capital:,} over {period} Years",
                    xaxis_title="Date",
                    yaxis_title="Portfolio Value (₹)",
                    hovermode="x unified",
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # C. Drawdown Chart
                with st.expander("See Risk Analysis (Drawdown Chart)"):
                    # Calculate drawdowns series
                    p_cum = (1 + portfolio_returns).cumprod()
                    p_peak = p_cum.cummax()
                    p_drawdown = (p_cum - p_peak) / p_peak
                    
                    fig_dd = go.Figure()
                    fig_dd.add_trace(go.Scatter(x=p_drawdown.index, y=p_drawdown*100, fill='tozeroy', line=dict(color='red'), name='Drawdown %'))
                    fig_dd.update_layout(title="Portfolio Drawdown (How much it fell from peak)", yaxis_title="Percentage (%)")
                    st.plotly_chart(fig_dd, use_container_width=True)

    else:
        st.warning("Please ensure Total Allocation is 100%.")

# --- FOOTER ---
st.markdown("---")
st.caption("Disclaimer: Past performance is not indicative of future results. Data provided by Yahoo Finance.")
