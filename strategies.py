import pandas as pd
import numpy as np
from indicators import TechnicalIndicators as TI


class BaseStrategy:
    """Parent class for all strategies to ensure consistent API."""

    def __init__(self, name):
        self.name = name

    def prepare_data(self, df):
        raise NotImplementedError

    def generate_signals(self, df):
        raise NotImplementedError

    def get_orders(self, df, symbol):
        orders = []
        position = 0  # 0=Flat, 1=Long, -1=Short
        shares = 1000

        # Ensure signal columns exist
        for col in ['entry_long', 'exit_long', 'entry_short', 'exit_short']:
            if col not in df.columns: df[col] = 0

        for date, row in df.iterrows():
            # --- LONG SIDE ---
            if position == 0 and row['entry_long'] == 1:
                orders.append({'Date': date, 'Symbol': symbol, 'Order': 'BUY', 'Shares': shares})
                position = 1
            elif position == 1 and row['exit_long'] == 1:
                orders.append({'Date': date, 'Symbol': symbol, 'Order': 'SELL', 'Shares': shares})
                position = 0
            # --- SHORT SIDE ---
            elif position == 0 and row['entry_short'] == 1:
                orders.append({'Date': date, 'Symbol': symbol, 'Order': 'SELL', 'Shares': shares})
                position = -1
            elif position == -1 and row['exit_short'] == 1:
                orders.append({'Date': date, 'Symbol': symbol, 'Order': 'BUY', 'Shares': shares})
                position = 0

        return pd.DataFrame(orders)


class BollingerBandsStrategy(BaseStrategy):
    """
    Pure BB: Naive Mean Reversion (Long & Short).
    Shorts blindly at Upper Band (risky in uptrends).
    """

    def prepare_data(self, df):
        return TI.bollinger_bands(df.copy(), window=20, num_std=2.0)

    def generate_signals(self, df):
        # Long
        df['entry_long'] = np.where(df['Close'] < df['BB_Lower'], 1, 0)
        df['exit_long'] = np.where(df['Close'] >= df['BB_Mid'], 1, 0)

        # Short
        df['entry_short'] = np.where(df['Close'] > df['BB_Upper'], 1, 0)
        df['exit_short'] = np.where(df['Close'] <= df['BB_Mid'], 1, 0)
        return df


class KeltnerChannelsStrategy(BaseStrategy):
    """
    Pure KC: Naive Trend Pullback (Long & Short).
    """

    def prepare_data(self, df):
        return TI.keltner_channels(df.copy(), multiplier=1.5)

    def generate_signals(self, df):
        # Long
        df['entry_long'] = np.where(df['Close'] < df['KC_Lower'], 1, 0)
        df['exit_long'] = np.where(df['Close'] >= df['KC_Mid'], 1, 0)

        # Short
        df['entry_short'] = np.where(df['Close'] > df['KC_Upper'], 1, 0)
        df['exit_short'] = np.where(df['Close'] <= df['KC_Mid'], 1, 0)
        return df


class BBConfluenceStrategy(BaseStrategy):
    """
    Spicy Strategy 1: Smart BB Reversion (Long & Short).
    Protects against trend fighting using 200 SMA.
    """

    def prepare_data(self, df):
        df = df.copy()
        df = TI.bollinger_bands(df, num_std=2.0)
        df = TI.simple_moving_average(df, window=200)  # Regime Filter
        df = TI.rsi(df)
        df = TI.stochastic_oscillator(df)
        df = TI.fair_value_gaps(df)
        return df

    def generate_signals(self, df):
        # --- LONG SIDE ---
        # 1. Regime: Bull Market (Price > 200 SMA)
        bull_regime = (df['Close'] > df['SMA_200'])
        base_long = (df['Close'] < df['BB_Lower'])

        # Confirmation: RSI Oversold OR Stoch Oversold OR Recent Bullish FVG
        fvg_bull = (df['fvg_bullish'].rolling(window=3).max() > 0)
        conf_long = (df['RSI'] < 50) | (df['Stoch_K'] < 30) | fvg_bull

        df['entry_long'] = np.where(base_long & bull_regime & conf_long, 1, 0)
        # Greedy Exit: Hold for Upper Band
        df['exit_long'] = np.where(df['Close'] >= df['BB_Upper'], 1, 0)

        # --- SHORT SIDE ---
        # 1. Regime: Bear Market (Price < 200 SMA) -> CRITICAL FILTER
        bear_regime = (df['Close'] < df['SMA_200'])
        base_short = (df['Close'] > df['BB_Upper'])

        # Confirmation: RSI Overbought OR Stoch Overbought OR Recent Bearish FVG
        fvg_bear = (df['fvg_bearish'].rolling(window=3).max() > 0)
        conf_short = (df['RSI'] > 50) | (df['Stoch_K'] > 70) | fvg_bear

        df['entry_short'] = np.where(base_short & bear_regime & conf_short, 1, 0)
        # Greedy Exit: Hold for Lower Band
        df['exit_short'] = np.where(df['Close'] <= df['BB_Lower'], 1, 0)

        return df


class KCConfluenceStrategy(BaseStrategy):
    """
    Spicy Strategy 2: Smart KC Pullback (Long & Short).
    """

    def prepare_data(self, df):
        df = df.copy()
        df = TI.keltner_channels(df, multiplier=1.4)
        df = TI.simple_moving_average(df, window=200)
        df = TI.macd(df)
        df = TI.fair_value_gaps(df)
        df = TI.rsi(df)
        return df

    def generate_signals(self, df):
        # --- LONG SIDE ---
        bull_regime = (df['Close'] > df['SMA_200'])
        base_long = (df['Close'] < df['KC_Lower'])

        mom_up = (df['MACD_Hist'] > df['MACD_Hist'].shift(1))
        fvg_bull = (df['fvg_bullish'].rolling(window=3).max() > 0)
        conf_long = (df['RSI'] < 55) | mom_up | fvg_bull

        df['entry_long'] = np.where(base_long & bull_regime & conf_long, 1, 0)
        df['exit_long'] = np.where(df['Close'] >= df['KC_Upper'], 1, 0)

        # --- SHORT SIDE ---
        bear_regime = (df['Close'] < df['SMA_200'])
        base_short = (df['Close'] > df['KC_Upper'])

        mom_down = (df['MACD_Hist'] < df['MACD_Hist'].shift(1))
        fvg_bear = (df['fvg_bearish'].rolling(window=3).max() > 0)
        conf_short = (df['RSI'] > 45) | mom_down | fvg_bear

        df['entry_short'] = np.where(base_short & bear_regime & conf_short, 1, 0)
        df['exit_short'] = np.where(df['Close'] <= df['KC_Lower'], 1, 0)

        return df