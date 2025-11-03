import yfinance as yf
import pandas as pd

def download_in_chunks(ticker, start, end, chunk_years=3):
    """
    Download historical data for `ticker` in smaller chunks to avoid rate limits.
    Returns a full DataFrame of OHLCV data.
    """
    start_date = pd.to_datetime(start)
    end_date = pd.to_datetime(end)

    all_data = []
    chunk_start = start_date

    while chunk_start < end_date:
        # End of this chunk
        chunk_end = min(chunk_start + pd.DateOffset(years=chunk_years), end_date)

        print(f"Downloading {ticker} from {chunk_start.date()} to {chunk_end.date()}...")
        data = yf.download(
            ticker,
            start=chunk_start.strftime("%Y-%m-%d"),
            end=chunk_end.strftime("%Y-%m-%d"),
            progress=False,
            threads=False
        )

        if not data.empty:
            all_data.append(data)

        # Move forward
        chunk_start = chunk_end

    # Combine all chunks
    full_data = pd.concat(all_data)
    return full_data

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    ticker = "SPY"
    start = "2015-01-01"
    end = "2025-09-30"

    # Download in 3-year chunks
    data = download_in_chunks(ticker, start, end, chunk_years=3)

    # Save once to CSV
    data.to_csv("SPY_data.csv")
    print("✅ Data saved to SPY_data.csv")

    # Show first 10 rows to confirm
    print(data.head(10))
