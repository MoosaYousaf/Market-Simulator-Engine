import pandas as pd
import os


def load_ticker_data(symbols, dates, data_dir=None):
    """
    Custom Data Loader for Confluence Strategy.
    1. Auto-detects 'data' directory.
    2. Always loads SPY first to establish valid trading days (removes weekends/holidays).
    3. Returns the dataframe for the specific symbol requested.
    """
    # --- 1. Auto-detect Data Directory ---
    if data_dir is None:
        base_path = os.path.dirname(os.path.abspath(__file__))
        # Check sibling folder (standard project structure)
        parent_data = os.path.join(base_path, '..', 'data')
        # Check current folder (if running from root)
        current_data = os.path.join(base_path, 'data')

        if os.path.exists(parent_data):
            data_dir = parent_data
        elif os.path.exists(current_data):
            data_dir = current_data
        else:
            data_dir = 'data'  # Fallback

    # --- 2. Load SPY Master Index (The Calendar) ---
    spy_path = os.path.join(data_dir, "SPY.csv")
    if not os.path.exists(spy_path):
        raise FileNotFoundError(
            f"CRITICAL: SPY.csv not found in {os.path.abspath(data_dir)}. It is required for date alignment.")

    # Read SPY to get the valid trading days index
    df_spy = pd.read_csv(spy_path, index_col='Date', parse_dates=True,
                         usecols=['Date', 'Adj Close', 'High', 'Low'])

    # Filter SPY to the requested date range
    df_spy = df_spy.reindex(dates).dropna()
    valid_dates = df_spy.index

    # --- 3. Load Requested Symbols ---
    # We are designed to return the DataFrame of the *first* symbol requested
    target_symbol = symbols[0]

    # CASE A: User wants SPY (Benchmark)
    if target_symbol == 'SPY':
        df_spy = df_spy.rename(columns={'Adj Close': 'Close'})
        return df_spy

    # CASE B: User wants another symbol (e.g., AAPL)
    file_path = os.path.join(data_dir, f"{target_symbol}.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find data file: {file_path}")

    df_temp = pd.read_csv(file_path, index_col='Date', parse_dates=True,
                          usecols=['Date', 'Adj Close', 'High', 'Low'])

    # Rename for strategy logic
    df_temp = df_temp.rename(columns={'Adj Close': 'Close'})

    # Align to SPY's valid dates (this drops weekends/holidays automatically)
    df_temp = df_temp.reindex(valid_dates)

    # Handle missing data (e.g., if AAPL didn't trade on a day SPY did)
    df_temp = df_temp.dropna()

    return df_temp