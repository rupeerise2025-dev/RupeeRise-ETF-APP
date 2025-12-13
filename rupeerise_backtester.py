import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import io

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

# --- MASTER DATA ---
ETF_DB = {
    "Nifty 50 (Nippon)": {"Ticker": "NIFTYBEES.NS", "TER": 0.04},
    "Nifty Next 50 (JuniorBees)": {"Ticker": "JUNIORBEES.NS", "TER": 0.15},
    "Nifty Midcap 150 (Nippon)": {"Ticker": "MID150BEES.NS", "TER": 0.20},
    "Nifty Smallcap 250 (Motilal)": {"Ticker": "MOLOTUS.NS", "TER": 0.25},
    "Bank Nifty (Nippon)": {"Ticker": "BANKBEES.NS", "TER": 0.18},
    "IT Tech (Nippon)": {"Ticker": "ITBEES.NS", "TER": 0.20},
    "Pharma (Nippon)": {"Ticker": "PHARMABEES.NS", "TER": 0.22},
    "Healthcare (ICICI)": {"Ticker": "ICICIPHARM.NS", "TER": 0.30},
    "Auto (Nippon)": {"Ticker": "AUTOBEES.NS", "TER": 0.22},
    "FMCG (Nippon)": {"Ticker": "FMCGIETF.NS", "TER": 0.25},
    "Private Bank (SBI)": {"Ticker": "SETFPRIVBK.NS", "TER": 0.20},
    "PSU Bank (Nippon)": {"Ticker": "PSUBNKBEES.NS", "TER": 0.40},
    "Momentum 30 (Nippon)": {"Ticker": "MOMENTUM30.NS", "TER": 0.35},
    "Alpha 50 (Kotak)": {"Ticker": "ALPHA.NS", "TER": 0.40},
    "Low Volatility 30 (ICICI)": {"Ticker": "LOWVOL1.NS", "TER": 0.35},
    "Value 20 (Nippon)": {"Ticker": "NV20BEES.NS", "TER": 0.30},
    "Nasdaq 100 (Motilal)": {"Ticker": "MON100.NS", "TER": 0.58},
    "NYSE FANG+ (Mirae)": {"Ticker": "MAFANG.NS", "TER": 0.65},
    "Gold (Nippon)": {"Ticker": "GOLDBEES.NS", "TER": 0.50},
    "Silver (Nippon)": {"Ticker": "SILVERBEES.NS", "TER": 0.55},
    "Liquid Cash (Nippon)": {"Ticker": "LIQUIDBEES.NS", "TER": 0.60}
}

TICKERS = {k: v["Ticker"] for k, v in ETF_DB.items()}

# --- FUNCTIONS ---
def calculate_metrics(port_ret, bench_ret, weights):
    days = len(port_ret)
    years = days / 252
    
    total_ret = (1 + port_ret).prod() - 1
    cagr = (1 + total_ret) ** (1 / years) - 1
    vol = port_ret.std() * np.sqrt(252)
    
    # TER Calculation
    w_ter = 0
    for name, w in weights.items():
        for db_name, data in ETF_DB.items():
            if data["Ticker"] == name:
                w_ter += (w * data["TER"])
                break
    
    # Tracking
    bench_tot = (1 + bench_ret).prod() - 1
    bench_cagr = (1 + bench_tot) ** (1/years) - 1
    td = cagr - bench_cagr
    te = (port_ret - bench_ret).std() * np.sqrt(252)
    ir = td / te if te != 0 else 0
    
    # Drawdown
    cum = (1 + port_ret).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    
    # Sharpe
    rf = 0.065
    sharpe = (cagr - rf) / vol if vol != 0 else 0
    
    # Beta / Alpha
    cov = np.cov(port_ret, bench_ret)[0][1]
    beta = cov / np.var(bench_ret)
    alpha = cagr - (rf + beta * (bench_cagr - rf))
    
    return {
        "CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": max_dd,
        "Alpha": alpha, "Beta": beta, "TER": w_ter, "TD": td, "TE": te, "IR": ir
    }

def get_risk_cat(vol):
    vp = vol * 100
    if vp < 8: return "Conservative", "cat-conservative"
    elif vp < 15: return "Moderate", "cat-moderate"
    elif vp < 22: return "Aggressive", "cat-aggressive"
    else: return "Super Aggressive", "cat-super"

def get_scores(m):
    g = min(10, max(0, (m['CAGR'] - 0.06) * 70))
    r = min(10, max(0, 10 - (abs(m['MaxDD']) * 20)))
    e = min(10, max(0, m['Sharpe'] * 5))
    a = min(10, max(0, 5 + (m['Alpha'] * 100)))
    ov = (g*0.3) + (r*0.3) + (e*0.2) + (a*0.2)
    return {"Ov": round(ov,1), "Gr": round(g,1), "Ri": round(r,1), "Ef": round(e,1), "Al": round(a,1)}

# --- MAIN APP ---
st.title("🚀 RupeeRise Pro Analytics")

# SIDEBAR
with st.sidebar:
    st.header("1. Settings")
    
    # SAVE / LOAD
    up_file = st.file_uploader("Load Portfolio (CSV)", type="csv")
    def_sel = ["Nifty 50 (Nippon)", "Gold (Nippon)"]
    def_w = [50.0, 50.0]
    
    if up_file:
        try:
            ldf = pd.read_csv(up_file)
            def_sel = ldf['Asset'].tolist()
            def_w = ldf['Weight'].tolist()
            st.success("Loaded!")
        except: st.error("File Error")
        
    sel = st.multiselect("Select Assets", list(TICKERS.keys()), default=def_sel)
    
    w_map = {}
    tot_w = 0
    st.subheader("Weights (%)")
    
    for i, a in enumerate(sel):
        # Handle index errors if defaults mismatch
        dw = def_w[i] if i < len(def_w) else 0.0
        val = st.number_input(f"{a}", 0.0, 100.0, float(dw), 5.0)
        w_map[TICKERS[a]] = val/100
        tot_w += val
        
    if tot_w != 100: st.error(f"Total: {tot_w}%")
    
    y = st.selectbox("Years", [1, 3, 5])
    cap = st.number_input("Capital", value=100000)
    
    if tot_w == 100 and sel:
        df_save = pd.DataFrame({"Asset": sel, "Weight": [w_map[TICKERS[a]]*100 for a in sel]})
        st.download_button("Save Portfolio", df_save.to_csv(index=False), "port.csv", "text/csv")

# BODY
if st.button("Run Analysis", type="primary"):
    if tot_w == 100 and sel:
        with st.spinner("Analyzing..."):
            sd = (datetime.now() - timedelta(days=y*365+30)).strftime('%Y-%m-%d')
            at = [TICKERS[a] for a in sel]
            all_t = at + ["NIFTYBEES.NS"]
            
            raw = yf.download(all_t, start=sd, progress=False)['Close']
            df = raw.dropna()
            
            if df.empty:
                st.error("No overlapping data. Try removing recent ETFs.")
            else:
                pc = df.pct_change().dropna()
                pr = pc[at].dot(pd.Series(w_map))
                br = pc["NIFTYBEES.NS"]
                
                m = calculate_metrics(pr, br, w_map)
                sc = get_scores(m)
                rc, rcss = get_risk_cat(m['Vol'])
                
                st.markdown(f"<h3 style='text-align:center'>Risk: <span class='cat-badge {rcss}'>{rc}</span></h3>", unsafe_allow_html=True)
                
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Score", f"{sc['Ov']}/10")
                c2.metric("Growth", f"{sc['Gr']}/10")
                c3.metric("Safety", f"{sc['Ri']}/10")
                c4.metric("Alpha", f"{sc['Al']}/10")
                
                st.divider()
                k1,k2,k3,k4 = st.columns(4)
                k1.metric("Expense (TER)", f"{m['TER']:.2f}%")
                k2.metric("Tracking Err", f"{m['TE']*100:.2f}%")
                k3.metric("Track Diff", f"{m['TD']*100:.2f}%")
                k4.metric("Info Ratio", f"{m['IR']:.2f}")
                
                st.divider()
                p1,p2,p3,p4 = st.columns(4)
                p1.metric("CAGR", f"{m['CAGR']*100:.2f}%")
                p2.metric("Drawdown", f"{m['MaxDD']*100:.2f}%")
                p3.metric("Sharpe", f"{m['Sharpe']:.2f}")
                p4.metric("Beta", f"{m['Beta']:.2f}")
                
                eq = cap * (1 + pr).cumprod()
                bq = cap * (1 + br).cumprod()
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Portfolio", line=dict(color='green')))
                fig.add_trace(go.Scatter(x=bq.index, y=bq, name="Nifty 50", line=dict(color='gray', dash='dot')))
                st.plotly_chart(fig, use_container_width=True)
