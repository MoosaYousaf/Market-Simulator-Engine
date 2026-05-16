import pandas as pd

class BacktestEngine:
    """
    Event-Driven Backtesting Engine for Confluence Strategy.
    Simulates execution with realistic friction (commissions & slippage).
    """

    def __init__(self, start_val=100000, commission=9.95, impact=0.005):
        self.start_val = start_val
        self.commission = commission
        self.impact = impact
        self.trade_log = []

    def run(self, orders_file, price_data):
        """
        Executes orders against price data.
        """
        self.trade_log = []
        orders_df = pd.read_csv(orders_file, index_col='Date', parse_dates=True).sort_index()

        # --- ROBUST DATA HANDLING ---
        # Ensure we have a DataFrame, not a Series
        prices = price_data.copy()
        if isinstance(prices, pd.Series):
            prices = prices.to_frame()

        # SAFETY CHECK: If the symbol in orders (e.g. 'AAPL') isn't a column in prices,
        # but prices only has 1 column (e.g. 'Close'), assume that column is the correct data.
        unique_order_syms = orders_df['Symbol'].unique()
        if len(unique_order_syms) == 1:
            target_sym = unique_order_syms[0]
            if target_sym not in prices.columns and len(prices.columns) == 1:
                # Rename the single column to match the symbol
                prices.columns = [target_sym]

        prices['Cash'] = 1.0

        # Initialize holdings
        trades = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

        for date, row in orders_df.iterrows():
            if date not in prices.index: continue

            sym = row['Symbol']
            if sym not in prices.columns: continue  # Skip if no data for this symbol

            shares = row['Shares']
            order_type = row['Order']
            price = prices.at[date, sym]

            # Calculate Friction
            value = price * shares
            impact_cost = self.impact * value
            total_friction = impact_cost + self.commission

            # Log Trade
            self.trade_log.append({
                'Date': date, 'Symbol': sym, 'Action': order_type,
                'Price': price, 'Shares': shares, 'Friction': total_friction
            })

            if order_type == 'BUY':
                trades.at[date, sym] += shares
                trades.at[date, 'Cash'] -= (value + total_friction)
            elif order_type == 'SELL':
                trades.at[date, sym] -= shares
                trades.at[date, 'Cash'] += (value - total_friction)

        # Compute Portfolio
        holdings = trades.cumsum()
        holdings['Cash'] += self.start_val
        portvals = (holdings * prices).sum(axis=1)
        return portvals

    def get_trade_log(self):
        if not self.trade_log: return pd.DataFrame()
        return pd.DataFrame(self.trade_log)