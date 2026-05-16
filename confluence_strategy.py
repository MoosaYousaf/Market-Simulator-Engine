import pandas as pd
import numpy as np
from scipy.signal import argrelextrema


def add_market_structure(df, order=5):
    """
    Identifies Swing Highs/Lows and determines Market Trend (1=Bullish, -1=Bearish).
    """
    df = df.copy()
    # Find local peaks/valleys
    df['swing_high'] = df.iloc[argrelextrema(df['High'].values, np.greater_equal, order=order)[0]]['High']
    df['swing_low'] = df.iloc[argrelextrema(df['Low'].values, np.less_equal, order=order)[0]]['Low']

    # Determine Trend based on Break of Structure (BOS)
    trend = np.zeros(len(df))
    last_high = float('inf')
    last_low = float('-inf')
    current_trend = 0

    for i in range(len(df)):
        close = df['Close'].iloc[i]
        # Update swings if present
        if not np.isnan(df['swing_high'].iloc[i]): last_high = df['swing_high'].iloc[i]
        if not np.isnan(df['swing_low'].iloc[i]): last_low = df['swing_low'].iloc[i]

        # Check BOS
        if current_trend != 1 and close > last_high:
            current_trend = 1
        elif current_trend != -1 and close < last_low:
            current_trend = -1
        trend[i] = current_trend

    df['market_trend'] = trend
    return df


def get_strategy_signals(df):
    """
    Applies Indicators + FVG + Market Structure to generate signals.
    """
    # 1. Market Structure
    df = add_market_structure(df, order=5)

    # 2. Bollinger Bands
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['std_dev'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['SMA_20'] + (2 * df['std_dev'])
    df['BB_Lower'] = df['SMA_20'] - (2 * df['std_dev'])

    # 3. RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # 4. FVG (Fair Value Gaps) - Bullish Only Logic
    df['prev_high'] = df['High'].shift(2)
    df['next_low'] = df['Low'].shift(0)
    # Check if Gap exists between Candle 1 High and Candle 3 Low
    df['is_bullish_fvg'] = (df['Low'] > df['High'].shift(2))

    # --- SIGNAL GENERATION ---
    # CONFLUENCE: Trend is UP + Price near Lower BB + RSI not overbought
    # Note: You can add 'is_bullish_fvg' to this logic if you want strict FVG entries

    conditions = (
            (df['market_trend'] == 1) &  # Bullish Structure
            (df['Close'] <= df['BB_Lower'] * 1.02) &  # Cheap relative to BB
            (df['RSI'] < 60)  # Not overbought yet
    )

    df['entry_signal'] = np.where(conditions, 1, 0)

    # Exit Signal: Price hits Upper BB
    df['exit_signal'] = np.where(df['Close'] >= df['BB_Upper'], 1, 0)

    return df


def generate_orders_file(df, symbol, filename="../data/orders.csv"):
    """
    Converts signals to P01-compatible orders.csv
    """
    orders = []
    position = 0
    shares = 1000

    for date, row in df.iterrows():
        if position == 0 and row['entry_signal'] == 1:
            orders.append({'Date': date, 'Symbol': symbol, 'Order': 'BUY', 'Shares': shares})
            position = 1
        elif position == 1 and row['exit_signal'] == 1:
            orders.append({'Date': date, 'Symbol': symbol, 'Order': 'SELL', 'Shares': shares})
            position = 0

    orders_df = pd.DataFrame(orders)
    orders_df.to_csv(filename, index=False)
    print(f"Generated {len(orders_df)} orders to {filename}")
    return orders_df