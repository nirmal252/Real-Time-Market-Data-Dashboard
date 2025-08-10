"""Real time market Dashboard"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

st.set_page_config(page_title="Real-Time Market Dashboard", layout="wide")

sns.set_style("whitegrid")

def get_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(tickers=ticker, period=period, interval=interval, progress=False, threads=False)
    if df.empty:
        return pd.DataFrame()
    return df.dropna()

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

st.sidebar.header("Controls")
prebuilt_tickers = {
    "Nifty 50 (NSE: NIFTY)": "^NSEI",
    "Apple": "AAPL",
    "Tesla": "TSLA",
    "Gold Futures": "GC=F",
    "Crude Oil Futures": "CL=F",
    "EUR/USD": "EURUSD=X",
    "BTC-USD": "BTC-USD",
}

ticker_choice = st.sidebar.selectbox("Ticker", list(prebuilt_tickers.keys()) + ["Custom"])
if ticker_choice == "Custom":
    ticker_symbol = st.sidebar.text_input("Enter ticker symbol", value="AAPL")
else:
    ticker_symbol = prebuilt_tickers[ticker_choice]

period = st.sidebar.selectbox("Period", ["1d", "5d", "1mo", "3mo", "6mo", "1y"], index=0)
interval = st.sidebar.selectbox("Interval", ["1m", "5m", "15m", "30m", "60m", "1d"], index=0)

show_sma = st.sidebar.checkbox("Show SMA", value=True)
sma_window = st.sidebar.slider("SMA window", 5, 200, 20)

show_rsi = st.sidebar.checkbox("Show RSI", value=True)
rsi_period = st.sidebar.slider("RSI period", 7, 30, 14)


alert_above = st.sidebar.number_input("Alert above", value=0.0)
alert_below = st.sidebar.number_input("Alert below", value=0.0)

st.title("📈 Real-Time Market Data Dashboard")
df = get_data(ticker_symbol, period, interval)

if df.empty:
    st.error("No data available.")
else:
    last_price = float(df['Close'].iloc[-1])  
    st.metric(label="Last Price", value=round(last_price, 6))

    if show_sma:
        df[f'SMA_{sma_window}'] = sma(df['Close'], sma_window)
    if show_rsi:
        df[f'RSI_{rsi_period}'] = rsi(df['Close'], rsi_period)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df.index, df['Close'], label='Close Price', color='blue')
    if show_sma:
        ax.plot(df.index, df[f'SMA_{sma_window}'], label=f'SMA {sma_window}', color='orange')
    ax.set_title(f'{ticker_symbol} Price Chart')
    ax.legend()
    st.pyplot(fig)

    if show_rsi:
        fig2, ax2 = plt.subplots(figsize=(10, 3))
        ax2.plot(df.index, df[f'RSI_{rsi_period}'], label='RSI', color='purple')
        ax2.axhline(70, linestyle='--', color='red')
        ax2.axhline(30, linestyle='--', color='green')
        ax2.set_title('RSI Indicator')
        ax2.legend()
        st.pyplot(fig2)

    if alert_above and last_price > alert_above:
        st.sidebar.success(f"ALERT: Price above {alert_above}")
    if alert_below and last_price < alert_below:
        st.sidebar.warning(f"ALERT: Price below {alert_below}")

    csv = df.to_csv().encode('utf-8')
    st.download_button("Download CSV", data=csv, file_name=f"{ticker_symbol}.csv", mime='text/csv')
