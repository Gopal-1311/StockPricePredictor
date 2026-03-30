import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(page_title="📈 Stock Market Analysis Dashboard", layout="wide")

# ======================================
# AUTO REFRESH (every 30 seconds)
# ======================================
st_autorefresh(interval=30 * 1000, key="live_refresh")

# ======================================
# HEADER
# ======================================
st.title("📊 Stock Price Prediction & Analysis")
st.write("A professional dashboard to visualize, track, and predict stock prices in real-time using Machine Learning (LSTM Model).")

# ======================================
# SIDEBAR INPUTS
# ======================================
st.sidebar.header("⚙️ Input Parameters")

popular_stocks = {
    "— Select a Stock —": "",
    "📈 Apple (AAPL)": "AAPL",
    "🚗 Tesla (TSLA)": "TSLA",
    "💻 Microsoft (MSFT)": "MSFT",
    "🛍️ Amazon (AMZN)": "AMZN",
    "🎮 NVIDIA (NVDA)": "NVDA",
    "🏦 Reliance (RELIANCE.NS)": "RELIANCE.NS",
    "💼 TCS (TCS.NS)": "TCS.NS",
    "🏢 Infosys (INFY.NS)": "INFY.NS",
    "🏦 HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    "📊 NIFTY 50 (^NSEI)": "^NSEI",
    "🇺🇸 S&P 500 (^GSPC)": "^GSPC",
    "💰 Bitcoin (BTC-USD)": "BTC-USD",
    "🪙 Ethereum (ETH-USD)": "ETH-USD"
}

selected_label = st.sidebar.selectbox("Choose a Stock or Asset:", list(popular_stocks.keys()))
selected_ticker = popular_stocks[selected_label]
custom_ticker = st.sidebar.text_input("Or Enter Custom Symbol:")
ticker = selected_ticker if selected_ticker else custom_ticker.strip()

if not ticker:
    st.sidebar.warning("Please select or enter a valid symbol to continue.")
    st.stop()

# ======================================
# SMART DATE RANGE (Defaults to last 2 years)
# ======================================
today = datetime.today().date()
default_start = today - timedelta(days=2*365)  # roughly 2 years

start = st.sidebar.date_input("Start Date", default_start)
end = st.sidebar.date_input("End Date", today, max_value=today)

st.sidebar.caption("🧩 Default range: Last 2 years (you can change manually)")
st.sidebar.success(f"✅ Selected: {ticker}")

# ======================================
# COMPANY INFO
# ======================================
st.sidebar.markdown("---")
st.sidebar.subheader("🏢 Company / Asset Info")

try:
    info = yf.Ticker(ticker).info
    st.sidebar.markdown(f"""
    **Name:** {info.get('shortName', ticker.upper())}  
    **Sector:** {info.get('sector', '—')}  
    **Industry:** {info.get('industry', '—')}  
    **Market Cap:** {info.get('marketCap', '—'):,}  
    **P/E Ratio:** {info.get('trailingPE', '—')}  
    **Dividend Yield:** {info.get('dividendYield', '—')}  
    **52W High / Low:** {info.get('fiftyTwoWeekHigh', '—')} / {info.get('fiftyTwoWeekLow', '—')}
    """)
except Exception:
    st.sidebar.warning("⚠️ Company information not available.")

# ======================================
# LIVE STOCK PRICE TRACKER
# ======================================
st.markdown("### 💹 Live Stock Price Tracker")

try:
    live = yf.Ticker(ticker).history(period="1d", interval="1m")
    if not live.empty:
        current_price = live["Close"].iloc[-1]
        open_price = live["Open"].iloc[0]
        high_price = live["High"].max()
        low_price = live["Low"].min()
        volume = live["Volume"].iloc[-1]
        change = ((current_price - open_price) / open_price) * 100
        color = "green" if change >= 0 else "red"

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("📊 Current Price", f"${current_price:.2f}", f"{change:+.2f}%")
        col2.metric("📈 Open", f"${open_price:.2f}")
        col3.metric("📉 Low", f"${low_price:.2f}")
        col4.metric("📈 High", f"${high_price:.2f}")
        col5.metric("📦 Volume", f"{int(volume):,}")
        col6.metric("⏰ Last Updated", datetime.now().strftime("%H:%M:%S"))

        st.caption("🔄 Auto-refreshes every 30 seconds ⏱️")

        # ======================================
        # 🕯️ CANDLESTICK CHART
        # ======================================
        st.markdown("### 🕯️ Intraday Candlestick Chart")

        fig = go.Figure(data=[go.Candlestick(
            x=live.index,
            open=live["Open"],
            high=live["High"],
            low=live["Low"],
            close=live["Close"],
            name="Candlestick",
            increasing_line_color="green",
            decreasing_line_color="red"
        )])

        fig.update_layout(
            title=f"{ticker} Intraday Candlestick",
            xaxis_title="Time",
            yaxis_title="Price (USD)",
            template="plotly_white",
            xaxis_rangeslider_visible=False,
            height=500,
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ No intraday data available for candlestick chart.")
except Exception as e:
    st.error(f"❌ Unable to fetch live data: {e}")

st.divider()

# ======================================
# 📰 LIVE NEWS FEED (Fixed + Collapsible)
# ======================================
st.subheader("📰 Latest News Headlines")

with st.expander("Click to View Recent Financial News"):
    try:
        ticker_data = yf.Ticker(ticker)
        news_data = getattr(ticker_data, "news", None)

        if news_data and isinstance(news_data, list):
            for article in news_data[:5]:  # Top 5 news
                if isinstance(article, dict):
                    title = article.get("title", "No Title")
                    link = article.get("link", "#")
                    provider = article.get("publisher", "Yahoo Finance")
                    published_time = article.get("providerPublishTime", None)
                    time_fmt = pd.to_datetime(published_time, unit='s') if published_time else "N/A"

                    st.markdown(f"🗞️ **[{title}]({link})**  \n*{provider} — {time_fmt}*")
                    st.markdown("---")
        else:
            st.info("ℹ️ No recent news articles found.")
    except Exception as e:
        st.error(f"❌ Unable to fetch news: {e}")
