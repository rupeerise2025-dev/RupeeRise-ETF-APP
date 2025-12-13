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
    .save-box {
        border: 1px dashed #1f77b4; padding: 10px; border-radius: 5px; background-color: #f0f8ff; margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- MASTER DATA: TICKERS & EXPENSE RATIOS ---
# NOTE: Expense Ratios (TER) are approx. averages as of late 2024.
ETF_DB = {
    # EQUITY - BROAD
    "Nifty 50 (Nippon)": {"Ticker": "NIFTYBEES.NS", "TER": 0.04},
    "Nifty Next 50 (JuniorBees)": {"Ticker": "JUNIORBEES.NS", "TER": 0.15},
    "Nifty Midcap 150 (Nippon)": {"Ticker": "MID150BEES.NS", "TER": 0.20},
    "Nifty Smallcap 250 (Motilal)": {"Ticker": "MOLOTUS.NS", "TER": 0.25},
    # SECTOR
    "Bank Nifty (Nippon)": {"Ticker": "BANKBEES.NS", "TER": 0.18},
    "IT Tech (Nippon)": {"Ticker": "ITBEES.NS", "TER": 0.20},
    "Pharma (Nippon)": {"Ticker": "PHARMABEES.NS", "TER": 0.22},
    "Healthcare (ICICI)": {"Ticker": "ICICIPHARM.NS", "TER": 0.30},
    "Auto (Nippon)": {"Ticker": "AUTOBEES.NS", "TER": 0.22},
    "FMCG (Nippon)": {"Ticker": "FMCGIETF.NS", "TER": 0.25},
    "Private Bank (SBI)": {"Ticker": "SETFPRIVBK.NS", "TER": 0.20},
    "PSU Bank (Nippon)": {"Ticker": "PSUBNKBEES.NS", "TER": 0.40},
    # SMART BETA
    "Momentum 30 (Nippon)": {"Ticker": "MOMENTUM30.NS", "TER": 0.35},
    "Alpha 50 (Kotak)": {"Ticker": "ALPHA.NS", "TER": 0.40},
    "Low Volatility 30 (ICICI)": {"Ticker": "LOWVOL1.NS", "TER": 0.35},
    "Value 20 (Nippon)": {"Ticker": "NV20BEES.NS", "TER": 0.30},
    # GLOBAL
    "Nasdaq 100 (Motilal)": {"Ticker": "MON100.NS", "TER": 0.58},
    "NYSE FANG+ (Mirae)": {"Ticker": "MAFANG.NS", "TER": 0.65},
    # HEDGES & DEBT
    "Gold (Nippon)": {"Ticker": "GOLDBEES.NS", "TER": 0.50},
    "Silver (Nippon)": {"Ticker": "SILVERBEES.NS", "TER": 0.55},
    "Liquid Cash (Nippon)": {"Ticker": "LIQUIDBEES.NS", "TER": 0.60}, # Higher due to daily dividend structure overhead
}

# Helper to reverse lookups
TICKERS = {k: v["Ticker"] for k, v in ETF_DB.items()}

# --- ANALYTICS ENGINE ---
def calculate_advanced_metrics(portfolio_returns, benchmark_returns, weights):
    # 1. Standard Metrics
    days = len(portfolio_returns)
    years = days / 252
    total_return = (1 + portfolio_returns).prod() - 1
    cagr = (1 + total_return) ** (1 / years) - 1
    volatility = portfolio_returns.std() * np.sqrt(252)
    
    # 2. Expense Ratio (Weighted Average)
    # Sum of (
