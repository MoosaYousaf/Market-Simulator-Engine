import pandas as pd
import numpy as np
from scipy.signal import argrelextrema


class TechnicalIndicators:
    """
    A library of technical indicators and price action patterns.
    """

    @staticmethod
    def simple_moving_average(df, window=200):
        """Calculates Simple Moving Average (The Institutional Trend)."""
        df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
        return df

    @staticmethod
    def bollinger_bands(df, window=20, num_std=2):
        """Calculates Bollinger Bands."""
        sma = df['Close'].rolling(window=window).mean()
        std = df['Close'].rolling(window=window).std()
        df['BB_Upper'] = sma + (num_std * std)
        df['BB_Lower'] = sma - (num_std * std)
        df['BB_Mid'] = sma
        return df

    @staticmethod
    def keltner_channels(df, ema_window=20, atr_window=10, multiplier=1.5):
        """Calculates Keltner Channels."""
        ema = df['Close'].ewm(span=ema_window, adjust=False).mean()

        # ATR Calculation
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        atr = true_range.rolling(window=atr_window).mean()

        df['KC_Upper'] = ema + (multiplier * atr)
        df['KC_Lower'] = ema - (multiplier * atr)
        df['KC_Mid'] = ema
        return df

    @staticmethod
    def rsi(df, window=14):
        """Calculates RSI."""
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        return df

    @staticmethod
    def macd(df, slow=26, fast=12, signal=9):
        """Calculates MACD."""
        exp1 = df['Close'].ewm(span=fast, adjust=False).mean()
        exp2 = df['Close'].ewm(span=slow, adjust=False).mean()
        df['MACD_Line'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD_Line'].ewm(span=signal, adjust=False).mean()
        df['MACD_Hist'] = df['MACD_Line'] - df['MACD_Signal']
        return df

    @staticmethod
    def stochastic_oscillator(df, k_window=14, d_window=3):
        """Calculates Slow Stochastic."""
        low_min = df['Low'].rolling(window=k_window).min()
        high_max = df['High'].rolling(window=k_window).max()
        stoch_k_fast = 100 * ((df['Close'] - low_min) / (high_max - low_min))
        df['Stoch_K'] = stoch_k_fast.rolling(window=3).mean()
        df['Stoch_D'] = df['Stoch_K'].rolling(window=d_window).mean()
        return df

    @staticmethod
    def market_structure(df, order=3):
        """
        Identifies Swing Highs/Lows and Trend.
        """
        df['swing_high'] = df.iloc[argrelextrema(df['High'].values, np.greater_equal, order=order)[0]]['High']
        df['swing_low'] = df.iloc[argrelextrema(df['Low'].values, np.less_equal, order=order)[0]]['Low']

        trend = np.zeros(len(df))
        last_high = float('inf')
        last_low = float('-inf')
        current_trend = 0

        for i in range(len(df)):
            close = df['Close'].iloc[i]
            if not np.isnan(df['swing_high'].iloc[i]): last_high = df['swing_high'].iloc[i]
            if not np.isnan(df['swing_low'].iloc[i]): last_low = df['swing_low'].iloc[i]

            if current_trend != 1 and close > last_high:
                current_trend = 1
            elif current_trend != -1 and close < last_low:
                current_trend = -1
            trend[i] = current_trend

        df['market_trend'] = trend
        return df

    @staticmethod
    def fair_value_gaps(df):
        """Identifies Bullish and Bearish FVG Creation."""
        # Bullish: Low > High[i-2]
        df['fvg_bullish'] = np.where(df['Low'] > df['High'].shift(2), 1, 0)
        # Bearish: High < Low[i-2]
        df['fvg_bearish'] = np.where(df['High'] < df['Low'].shift(2), 1, 0)
        return df