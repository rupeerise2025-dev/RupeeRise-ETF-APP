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
    .expert-box {background-color: #e8f4f8; border-left: 5px solid #1f77b4; padding: 20px; border-radius: 5px; margin-top: 20px;}
    .alert-box {background-color: #fdf0d5; border-left: 5px solid #ffa500; padding: 15px; border-radius: 5px; margin-top: 10px;}
</style>
""", unsafe_allow_html=True)

# --- MASTER NSE ETF LIST (Updated) ---
TICKERS = {
    # 1. EQUITY: MARKET CAP
    "Nifty 50 (Nippon)": "NIFTYBEES.NS",
    "Nifty Next 50 (JuniorBees)": "JUNIORBEES.NS",
    "Nifty Midcap 150 (Nippon)": "MID150BEES.NS",
    "Nifty Smallcap 250 (Motilal)": "MOLOTUS.NS",
    "Nifty Total Market (Nippon)": "NIFTYTOTAL.NS",
    
    # 2. SECTORAL
    "Bank Nifty (Nippon)": "BANKBEES.NS",
    "Private Bank (SBI)": "SETFPRIVBK.NS",
    "PSU Bank (Nippon)": "PSUBNKBEES.NS",
    "IT Tech (Nippon)": "ITBEES.NS",
    "Pharma (Nippon)": "PHARMABEES.NS",
    "Healthcare (ICICI)": "ICICIPHARM.NS",
    "Auto (Nippon)": "AUTOBEES.NS",
    "FMCG (Nippon)": "FMCGIETF.NS",
    "Metal (ICICI)": "ICICIMETAL.NS",
    
    # 3. THEMATIC / SMART BETA
    "India Consumption (Nippon)": "CONSUMBEES.NS",
    "India Digital (Tata)": "TATADIGITL.NS",
    "Momentum 30 (Nippon)": "MOMENTUM30.NS",
    "Alpha 50 (Kotak)": "ALPHA.NS",
    "Low Volatility 30 (ICICI)": "LOWVOL1.NS",
    "Quality 50 (SBI)": "SETFQUALITY.NS",
    "CPSE (Govt PSUs)": "CPSEETF.NS",
    
    # 4. GLOBAL
    "Nasdaq 100 (Motilal)": "MON100.NS",
    "NYSE FANG+ (Mirae)": "MAFANG.NS",
    "Hang Seng Tech (Mirae)": "MAHKTECH.NS",
    
    # 5. COMMODITIES / DEBT
    "Gold (Nippon)": "GOLDBEES.NS",
    "Silver (Nippon)": "SILVERBEES.NS",
    "Liquid Cash (Nippon)": "LIQUIDBEES.NS",
    "G-Sec 10 Year (Nippon)": "GSEC10YEAR.NS",
}

# --- AI EXPERT LOGIC MODULE ---
def generate_ai_feedback(cagr, vol, sharpe, drawdown, allocation_names):
    """
    Analyzes portfolio metrics and generates professional commentary.
    """
    feedback = []
    modifications = []
    score = 10
    
    # 1. Analyze Returns (CAGR)
    if cagr < 0.10:
        feedback.append(f"⚠️ **Low Growth Potential:** Your CAGR is only {cagr*100:.1f}%. This barely beats inflation + taxation.")
        modifications.append("Consider adding 'Nifty Midcap 150' or 'Momentum 30' to boost growth.")
        score -= 2
    elif cagr > 0.20:
        feedback.append(f"🚀 **High Growth Engine:** Excellent annualized returns of {cagr*100:.1f}%.")
    
    # 2. Analyze Risk (Drawdown)
    if abs(drawdown) > 0.25:
        feedback.append(f"🛑 **High Crash Risk:** This portfolio fell by {drawdown*100:.1f}% in the past. This is too volatile for conservative investors.")
        modifications.append("Urgent: Add 'Gold (Nippon)' or 'Liquid Cash' (at least 20%) to cushion the falls.")
        score -= 3
    
    # 3. Analyze Efficiency (Sharpe Ratio)
    if sharpe < 0.7:
        feedback.append("📉 **Inefficient Risk/Reward:** You are taking too much risk for too little return (Sharpe < 0.7).")
        score -= 2
    elif sharpe > 1.0:
        feedback.append("✅ **Efficient Portfolio:** You are generating excellent returns per unit of risk.")
    
    # 4. Diversification Check (The "Gold" Rule)
    has_gold = any("Gold" in name or "Silver" in name for name in allocation_names)
    has_debt = any("Liquid" in name or "G-Sec" in name for name in allocation_names)
    
    if not has_gold and abs(drawdown) > 0.15:
        feedback.append("🛡️ **Missing Hedge:** You have no Precious Metals.")
        modifications.append("Adding 10-15% 'Gold (Nippon)' typically reduces max drawdown without killing returns.")
        score -= 1
        
    if not has_debt and abs(drawdown) > 0.20:
        modifications.append("Consider parking 10% in 'Liquid Cash' or 'G-Sec' to buy dips during crashes.")

    return feedback, modifications, score

# --- HELPER FUNCTIONS ---
def fetch_data(tickers, period_years):
    start_date = (datetime.now() - timedelta(days=period_years*365)).strftime('%Y-%m-%d')
    # Validating if tickers exist to prevent download errors
    valid_tickers = [t for t in tickers if t]
    data = yf.download(valid_tickers, start=start_date, progress=False)['Close']
    return data

def calculate_metrics(daily_returns):
    total_return = (1 + daily_returns).prod() - 1
    days = len(daily_returns)
    cagr = (1 + total_return) ** (252 / days) - 1
    volatility = daily_returns.std() * np.sqrt(252)
    rf = 0.06
    sharpe = (cagr - rf) / volatility if volatility != 0 else 0
    cumulative_returns = (1 + daily_returns).cumprod()
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    max_drawdown = drawdown.min()
    return cagr, volatility, sharpe, max_drawdown

# --- MAIN APP ---
st.markdown('<div class="main-header">🚀 RupeeRise Backtesting Tool</div>', unsafe_allow_html=True)
st.markdown("Design your ETF portfolio and get **AI Expert Analysis** instantly.")

# --- SIDEBAR ---
st.sidebar.header("🛠 Build Your Portfolio")
selected_assets = st.sidebar.multiselect(
    "Select ETFs",
    options=list(TICKERS.keys()),
    default=["Nifty 50 (Nippon)", "Gold (Nippon)"]
)

weights = {}
st.sidebar.subheader("Assign Allocations (%)")
total_weight = 0

for asset in selected_assets:
    w = st.sidebar.number_input(f"{asset} %", min_value=0, max_value=100, value=50, step=5)
    weights[TICKERS[asset]] = w / 100.0
    total_weight += w

if total_weight != 100:
    st.sidebar.error(f"Total: {total_weight}%. Must be 100%.")
else:
    st.sidebar.success("Allocation: 100%")

period = st.sidebar.radio("Backtest Period", [3, 5], format_func=lambda x: f"{x} Years")
initial_capital = st.sidebar.number_input("Initial Investment (₹)", value=100000, step=10000)

# --- RUN BUTTON ---
if st.sidebar.button("Run Analysis ⚡", type="primary"):
    if total_weight == 100 and selected_assets:
        with st.spinner("Running AI Analysis..."):
            selected_tickers = [TICKERS[a] for a in selected_assets]
            all_tickers = selected_tickers + ["NIFTYBEES.NS"]
            
            df = fetch_data(all_tickers, period)
            df.dropna(inplace=True)
            
            if df.empty:
                st.error("Not enough data. Try a shorter period (3 Years).")
            else:
                # Math Logic
                normalized = df / df.iloc[0] * 100
                pct_change = df.pct_change().dropna()
                portfolio_returns = pct_change[selected_tickers].dot(pd.Series(weights))
                benchmark_returns = pct_change["NIFTYBEES.NS"]
                
                portfolio_equity = initial_capital * (1 + portfolio_returns).cumprod()
                benchmark_equity = initial_capital * (1 + benchmark_returns).cumprod()
                
                p_cagr, p_vol, p_sharpe, p_dd = calculate_metrics(portfolio_returns)
                b_cagr, b_vol, b_sharpe, b_dd = calculate_metrics(benchmark_returns)
                
                # --- AI FEEDBACK GENERATION ---
                feedback, mods, score = generate_ai_feedback(p_cagr, p_vol, p_sharpe, p_dd, selected_assets)
                
                # --- RESULTS DISPLAY ---
                
                # 1. AI Expert View Section (The New Feature)
                st.subheader("🤖 RupeeRise AI Expert View")
                
                with st.container():
                    col_ai1, col_ai2 = st.columns([2, 1])
                    
                    with col_ai1:
                        st.markdown(f"**Portfolio Score:** {score}/10")
                        # Visual Progress Bar for Score
                        st.progress(score/10)
                        
                        st.markdown("#### 📝 Analysis")
                        for item in feedback:
                            st.write(f"- {item}")
                            
                        if mods:
                            st.markdown('<div class="alert-box"><strong>💡 Suggested Modifications:</strong><br>' + "<br>".join([f"• {m}" for m in mods]) + '</div>', unsafe_allow_html=True)
                        else:
                            st.success("🌟 This portfolio looks robust! No major modifications needed.")

                    with col_ai2:
                        st.markdown("#### 📊 Key Stats")
                        st.metric("CAGR", f"{p_cagr*100:.1f}%")
                        st.metric("Max Drawdown", f"{p_dd*100:.1f}%", delta_color="inverse")
                        st.metric("Sharpe Ratio", f"{p_sharpe:.2f}")

                st.divider()

                # 2. Charts
                st.subheader("📈 Visual Performance")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=portfolio_equity.index, y=portfolio_equity, mode='lines', name='Your Portfolio', line=dict(color='green', width=2)))
                fig.add_trace(go.Scatter(x=benchmark_equity.index, y=benchmark_equity, mode='lines', name='Nifty 50 Benchmark', line=dict(color='gray', dash='dot')))
                fig.update_layout(height=450, hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Please ensure Total Allocation is 100%.")
