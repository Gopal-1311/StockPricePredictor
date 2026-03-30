import yfinance as yf
import pandas as pd
import os

def fetch_stock(ticker: str, start: str, end: str, save_path: str = "data") -> pd.DataFrame:
    """
    Fetch historical stock data using yfinance and save it as CSV.
    """

    print(f"📥 Fetching data for {ticker} from {start} to {end}...")

    # 🔴 IMPORTANT FIX: auto_adjust=False
    df = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        raise ValueError(f"⚠️ No data found for {ticker}. Check symbol or date range.")

    # ✅ Standard OHLCV columns (now guaranteed)
    base_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    if 'Adj Close' in df.columns:
        base_cols.insert(4, 'Adj Close')

    df = df[base_cols].copy()
    df.dropna(inplace=True)

    # Ensure save directory exists
    os.makedirs(save_path, exist_ok=True)

    # Save CSV
    file_path = os.path.join(save_path, f"{ticker.upper()}.csv")
    df.to_csv(file_path)

    print(f"✅ Data saved successfully: {file_path}")
    print(f"📊 Rows fetched: {len(df)}")

    return df


if __name__ == "__main__":
    df = fetch_stock("AAPL", "2015-01-01", "2024-12-31")
    print(df.head())
