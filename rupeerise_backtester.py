import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- PAGE CONFIG ---
st.set_page_config(page_title="RupeeRise Pro Backtester", page_icon="📈", layout="wide")

# --- CSS STYLING ---
st.markdown("""
<style>
    .metric-box {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .score-circle {
        font-size: 24px; font-weight: bold; color: #2c3e50;
    }
    .cat-badge {
        font-size: 18px; font-weight: bold; padding: 5px 15px; border-radius: 15px; color: white; display: inline-block;
    }
    .cat-conservative {background-color: #27ae60;}
    .cat-moderate {background-color: #f39c12;}
    .cat-aggressive {background-color: #e67e22;}
    .cat-super {background-color: #c0392b;}
</style>
""", unsafe_allow_html=True)

# --- MASTER ETF LIST ---
TICKERS = {
    # EQUITY - BROAD
    "Nifty 50 (Nippon)": "NIFTYBEES.NS",
    "Nifty Next 50 (JuniorBees)": "JUNIORBEES.NS",
    "Nifty Midcap 150 (Nippon)": "MID150BEES.NS",
    "Nifty Smallcap 250 (Motilal)": "MOLOTUS.NS",
    # SECTOR
    "Bank Nifty (Nippon)": "BANKBEES.NS",
    "IT Tech (Nippon)": "ITBEES.NS",
    "Pharma (Nippon)": "PHARMABEES.NS",
    "Auto (Nippon)": "AUTOBEES.NS",
    "Healthcare (ICICI)": "ICICIPHARM.NS",
    "FMCG (Nippon)": "FMCGIETF.NS",
    "Private Bank (SBI)": "SETFPRIVBK.NS",
    "PSU Bank (Nippon)": "PSUBNKBEES.NS",
    # SMART BETA
    "Momentum 30 (Nippon)": "MOMENTUM30.NS",
    "Alpha 50 (Kotak)": "ALPHA.NS",
    "Low Volatility 30 (ICICI)": "LOWVOL1.NS",
    "Value 20 (Nippon)": "NV20BEES.NS",
    # GLOBAL
    "Nasdaq 100 (Motilal)": "MON100.NS",
    "NYSE FANG+ (Mirae)": "MAFANG.NS",
    "Hang Seng Tech (Mirae)": "MAHKTECH.NS",
    # HEDGES
    "Gold (Nippon)": "GOLDBEES.NS",
    "Silver (Nippon)": "SILVERBEES.NS",
    "Liquid Cash (Nippon)": "LIQUIDBEES.NS",
}

# --- ANALYTICS ENGINE ---

def calculate_detailed_metrics(portfolio_returns, benchmark_returns):
    # 1. Basic Setup
    days = len(portfolio_returns)
    years = days / 252
    
    # 2. Return Metrics
    total_return = (1 + portfolio_returns).prod() - 1
    cagr = (1 + total_return) ** (1 / years) - 1
    
    # 3. Risk Metrics
    volatility = portfolio_returns.std() * np.sqrt(252)
    
    # Drawdown
    cum_returns = (1 + portfolio_returns).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_drawdown = drawdown.min()
    
    # 4. Efficiency Metrics
    rf = 0.065 # Risk Free Rate (6.5%)
    sharpe = (cagr - rf) / volatility if volatility != 0 else 0
    
    # Sortino Ratio (Downside Risk only)
    downside_returns = portfolio_returns[portfolio_returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(252)
    sortino = (cagr - rf) / downside_vol if downside_vol != 0 else 0
    
    # 5. Alpha & Beta (vs Benchmark)
    # Covariance for Beta
    covariance = np.cov(portfolio_returns, benchmark_returns)[0][1]
    bench_var = np.var(benchmark_returns)
    beta = covariance / bench_var
    
    # Alpha (Jensen's Alpha)
    # Alpha = Portfolio Return - [Risk Free + Beta * (Benchmark Return - Risk Free)]
    bench_cagr = (1 + benchmark_returns.prod()) ** (1/years) - 1
    alpha = cagr - (rf + beta * (bench_cagr - rf))
    
    return {
        "CAGR": cagr,
        "Vol": volatility,
        "Sharpe": sharpe,
        "MaxDD": max_drawdown,
        "Alpha": alpha,
        "Beta": beta,
        "Sortino": sortino
    }

def get_risk_category(volatility, max_dd):
    # Logic: Risk Categorization based on Volatility (Std Dev)
    vol_pct = volatility * 100
    if vol_pct < 8: return "Conservative", "cat-conservative"
    elif vol_pct < 15: return "Moderate", "cat-moderate"
    elif vol_pct < 22: return "Aggressive", "cat-aggressive"
    else: return "Super Aggressive", "cat-super"

def calculate_scores(metrics):
    # Normalize metrics to a 0-10 scale
    
    # Growth Score (CAGR)
    # >20% = 10, <6% = 0
    growth_score = min(10, max(0, (metrics['CAGR'] - 0.06) * (10 / 0.14)))
    
    # Risk Score (Inverse of Drawdown)
    # 0% DD = 10, >40% DD = 0
    risk_score = min(10, max(0, 10 - (abs(metrics['MaxDD']) * 25)))
    
    # Efficiency (Sharpe)
    # >1.5 = 10, <0 = 0
    eff_score = min(10, max(0, metrics['Sharpe'] * 6.6))
    
    # Alpha Score
    # >5% Alpha = 10
    alpha_score = min(10, max(0, 5 + (metrics['Alpha'] * 100)))
    
    # Overall Score (Weighted Average)
    overall = (growth_score * 0.3) + (risk_score * 0.3) + (eff_score * 0.2) + (alpha_score * 0.2)
    
    return {
        "Growth": round(growth_score, 1),
        "Risk": round(risk_score, 1), # Higher is better (Less risk)
        "Efficiency": round(eff_score, 1),
        "Alpha": round(alpha_score, 1),
        "Overall": round(overall, 1)
    }

# --- MAIN APP LOGIC ---

st.markdown('<h1 style="color:#1e3799;">🚀 RupeeRise Pro Analytics</h1>', unsafe_allow_html=True)

# SIDEBAR
st.sidebar.header("🛠 Portfolio Config")
selected_assets = st.sidebar.multiselect(
    "Select Components", 
    options=list(TICKERS.keys()),
    default=["Nifty 50 (Nippon)", "Gold (Nippon)"]
)

weights = {}
total_weight = 0
st.sidebar.subheader("Allocations (%)")
for asset in selected_assets:
    w = st.sidebar.number_input(f"{asset}", 0, 100, 50, 5)
    weights[TICKERS[asset]] = w/100
    total_weight += w

if total_weight != 100:
    st.sidebar.error(f"Total: {total_weight}%. Must be 100%.")

years = st.sidebar.selectbox("Timeframe", [1, 3, 5])
capital = st.sidebar.number_input("Capital", value=100000)

if st.sidebar.button("Run Deep Analysis ⚡", type="primary"):
    if total_weight == 100 and selected_assets:
        with st.spinner("Fetching Data & Calculating Alpha..."):
            
            # DATA FETCHING
            start_date = (datetime.now() - timedelta(days=years*365 + 30)).strftime('%Y-%m-%d')
            asset_tickers = [TICKERS[a] for a in selected_assets]
            # Always fetch Benchmark
            all_tickers = asset_tickers + ["NIFTYBEES.NS"]
            
            raw_data = yf.download(all_tickers, start=start_date, progress=False)['Close']
            
            # --- DATE DIAGNOSTIC TOOL (The Fix for your visual issue) ---
            first_valid_dates = raw_data.apply(pd.Series.first_valid_index)
            latest_start = first_valid_dates.max()
            limiting_asset = first_valid_dates.idxmax()
            
            # Drop NaNs to align data
            df = raw_data.dropna()
            
            if df.empty:
                st.error("No common data overlap found.")
            else:
                # DATA WARNING
                if latest_start.year > (datetime.now().year - years + 1):
                    # Check which user-friendly name maps to the limiting ticker
                    limiting_name = [k for k, v in TICKERS.items() if v == limiting_asset]
                    limiting_name = limiting_name[0] if limiting_name else limiting_asset
                    
                    st.warning(f"⚠️ **Data Limitation Alert:** You selected 3/5 years, but the analysis starts from **{latest_start.strftime('%b %Y')}**.")
                    st.info(f"Reason: **'{limiting_name}'** was listed recently. It limits the history of the entire portfolio. Remove it to see longer history.")

                # CALCULATION ENGINE
                pct_change = df.pct_change().dropna()
                
                # Portfolio Returns
                port_ret = pct_change[asset_tickers].dot(pd.Series(weights))
                bench_ret = pct_change["NIFTYBEES.NS"]
                
                # Metrics Calculation
                m = calculate_detailed_metrics(port_ret, bench_ret)
                scores = calculate_scores(m)
                risk_cat, risk_css = get_risk_category(m['Vol'], m['MaxDD'])
                
                # --- DASHBOARD DISPLAY ---
                
                # 1. CATEGORY HEADER
                st.markdown(f"""
                <div style="text-align:center; margin-bottom: 20px;">
                    <h3>Risk Profile: <span class="cat-badge {risk_css}">{risk_cat}</span></h3>
                </div>
                """, unsafe_allow_html=True)
                
                # 2. SCORECARD (Your Requirement)
                st.subheader("🏆 Portfolio Scorecard (0-10)")
                c1, c2, c3, c4, c5 = st.columns(5)
                
                def score_box(label, val, explanation):
                    return f"""
                    <div class="metric-box">
                        <div style="font-size:14px; color:#7f8c8d;">{label}</div>
                        <div class="score-circle">{val}</div>
                        <div style="font-size:10px; color:#95a5a6;">{explanation}</div>
                    </div>
                    """
                
                c1.markdown(score_box("Overall Score", scores['Overall'], "Weighted Rating"), unsafe_allow_html=True)
                c2.markdown(score_box("Growth", scores['Growth'], "Based on CAGR"), unsafe_allow_html=True)
                c3.markdown(score_box("Risk Safety", scores['Risk'], "Stability Score"), unsafe_allow_html=True)
                c4.markdown(score_box("Efficiency", scores['Efficiency'], "Sharpe Ratio"), unsafe_allow_html=True)
                c5.markdown(score_box("Alpha", scores['Alpha'], "vs Benchmark"), unsafe_allow_html=True)
                
                st.divider()
                
                # 3. DETAILED METRICS GRID
                st.subheader("📊 Deep Dive Metrics")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("CAGR (Return)", f"{m['CAGR']*100:.1f}%", help="Annualized Growth Rate")
                k2.metric("Max Drawdown", f"{m['MaxDD']*100:.1f}%", help="Maximum fall from peak", delta_color="inverse")
                k3.metric("Sharpe Ratio", f"{m['Sharpe']:.2f}", help="Return per unit of risk")
                k4.metric("Alpha", f"{m['Alpha']*100:.1f}%", help="Excess return generated over Benchmark")
                
                k5, k6, k7, k8 = st.columns(4)
                k5.metric("Beta", f"{m['Beta']:.2f}", help="Volatility vs Market (1.0 = Market)")
                k6.metric("Volatility", f"{m['Vol']*100:.1f}%", help="Standard Deviation", delta_color="inverse")
                k7.metric("Sortino", f"{m['Sortino']:.2f}", help="Sharpe but only for downside risk")
                k8.metric("Liquidity", "High", help="ETF based (T+1)")

                # 4. CHARTS
                st.subheader("📈 Performance Trajectory")
                equity_curve = capital * (1 + port_ret).cumprod()
                bench_curve = capital * (1 + bench_ret).cumprod()
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=equity_curve.index, y=equity_curve, name="Your Portfolio", line=dict(color='#27ae60', width=2)))
                fig.add_trace(go.Scatter(x=bench_curve.index, y=bench_curve, name="Nifty 50", line=dict(color='#bdc3c7', dash='dot')))
                fig.update_layout(height=400, hovermode="x unified", margin=dict(l=0,r=0,t=0,b=0))
                st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Please check allocation sum is 100%.")
