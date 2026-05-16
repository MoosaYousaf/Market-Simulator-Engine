import numpy as np
from scipy import stats


class PerformanceMetrics:
    """
    A comprehensive library of Quant risk metrics.
    Divided into Portfolio-Level (Curve) and Trade-Level (Log) analysis.
    """

    @staticmethod
    def calculate_sharpe(daily_rets, risk_free_rate=0.0):
        """Annualized Sharpe Ratio."""
        if daily_rets.std() == 0: return 0
        # Simple Sharpe: Mean / Std * sqrt(252)
        return np.sqrt(252) * (daily_rets.mean() / daily_rets.std())

    @staticmethod
    def calculate_sortino(daily_rets, target_return=0):
        """Annualized Sortino Ratio (Downside volatility only)."""
        downside_rets = daily_rets[daily_rets < target_return]
        expected_return = daily_rets.mean() * 252
        downside_std = downside_rets.std() * np.sqrt(252)

        if downside_std == 0: return 0
        return expected_return / downside_std

    @staticmethod
    def calculate_calmar(cum_return, max_drawdown):
        """Calmar Ratio: Annualized Return / Max Drawdown."""
        if max_drawdown == 0: return 0
        return abs(cum_return / max_drawdown)

    @staticmethod
    def calculate_beta_alpha(p_daily_rets, b_daily_rets):
        """Calculates Beta (Systematic Risk) and Alpha (Excess Return)."""
        # Align series
        common_idx = p_daily_rets.index.intersection(b_daily_rets.index)
        p = p_daily_rets.loc[common_idx]
        b = b_daily_rets.loc[common_idx]

        if len(p) < 2: return 0.0, 0.0

        beta, alpha, r_value, p_value, std_err = stats.linregress(b, p)
        return beta, alpha

    @staticmethod
    def calculate_treynor(p_daily_rets, beta, risk_free_rate=0.0):
        """Treynor Ratio: Excess Return / Beta."""
        if beta == 0: return 0
        annualized_return = p_daily_rets.mean() * 252
        return (annualized_return - risk_free_rate) / beta

    @staticmethod
    def calculate_information_ratio(p_daily_rets, b_daily_rets):
        """Information Ratio: Active Return / Tracking Error."""
        common_idx = p_daily_rets.index.intersection(b_daily_rets.index)
        active_return = p_daily_rets.loc[common_idx] - b_daily_rets.loc[common_idx]
        tracking_error = active_return.std() * np.sqrt(252)

        if tracking_error == 0: return 0
        return (active_return.mean() * 252) / tracking_error

    @staticmethod
    def calculate_max_drawdown(port_vals):
        """Calculates Maximum Drawdown from peak."""
        cum_max = port_vals.cummax()
        drawdown = (port_vals / cum_max) - 1
        return drawdown.min()


class TradeMetrics:
    """
    Analyzes the 'quality' of individual trades from the trade log.
    """

    @staticmethod
    def analyze_trades(trade_log_df):
        if trade_log_df is None or trade_log_df.empty:
            return {
                "Total Trades": 0, "Win Rate": 0, "Profit Factor": 0,
                "Avg Win": 0, "Avg Loss": 0, "SQN": 0
            }

        # Calculate PnL for each round trip
        # This assumes a sequential strategy (Buy -> Sell -> Buy)
        # We simulate the PnL by pairing entries and exits
        pnl_record = []
        open_positions = []

        for _, row in trade_log_df.iterrows():
            if row['Action'] == 'BUY':
                # Track entry price + cost basis
                cost_basis = row['Price'] + (row['Friction'] / row['Shares'])
                open_positions.append(cost_basis)
            elif row['Action'] == 'SELL' and len(open_positions) > 0:
                buy_price = open_positions.pop(0)
                sell_price = row['Price'] - (row['Friction'] / row['Shares'])

                # Percent Return on this trade
                trade_pnl = (sell_price - buy_price) / buy_price
                pnl_record.append(trade_pnl)

        trades = np.array(pnl_record)

        if len(trades) == 0:
            return {
                "Total Trades": 0, "Win Rate": 0, "Profit Factor": 0,
                "Avg Win": 0, "Avg Loss": 0, "SQN": 0
            }

        # 1. Win Rate
        wins = trades[trades > 0]
        losses = trades[trades <= 0]
        win_rate = len(wins) / len(trades)

        # 2. Profit Factor (Gross Win / Gross Loss)
        gross_win = wins.sum()
        gross_loss = abs(losses.sum())
        profit_factor = gross_win / gross_loss if gross_loss != 0 else 10.0  # Cap if no losses

        # 3. Avg Win / Avg Loss
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = losses.mean() if len(losses) > 0 else 0

        # 4. SQN (System Quality Number)
        # Formula: SquareRoot(N) * Average(PnL) / StdDev(PnL)
        sqn = 0
        if trades.std() != 0:
            sqn = np.sqrt(len(trades)) * (trades.mean() / trades.std())

        return {
            "Total Trades": len(trades),
            "Win Rate": win_rate,
            "Profit Factor": profit_factor,
            "Avg Win": avg_win,
            "Avg Loss": avg_loss,
            "SQN": sqn
        }


def get_strategy_metrics(port_val, benchmark_val, trade_log=None):
    """
    Main entry point to generate the full report.
    """
    # 1. Curve Metrics
    p_rets = port_val.pct_change().dropna()
    b_rets = benchmark_val.pct_change().dropna()

    # Align dates
    common_idx = p_rets.index.intersection(b_rets.index)
    p_rets = p_rets.loc[common_idx]
    b_rets = b_rets.loc[common_idx]

    # Check for empty data
    if len(p_rets) == 0:
        return {"Cumulative Return": 0.0}

    cum_ret = (port_val.iloc[-1] / port_val.iloc[0]) - 1
    max_dd = PerformanceMetrics.calculate_max_drawdown(port_val)

    beta, alpha = PerformanceMetrics.calculate_beta_alpha(p_rets, b_rets)

    metrics = {
        "Cumulative Return": cum_ret,
        "Annual Volatility": p_rets.std() * np.sqrt(252),
        "Sharpe Ratio": PerformanceMetrics.calculate_sharpe(p_rets),
        "Sortino Ratio": PerformanceMetrics.calculate_sortino(p_rets),
        "Calmar Ratio": PerformanceMetrics.calculate_calmar(cum_ret, max_dd),
        "Max Drawdown": max_dd,
        "Beta": beta,
        "Alpha": alpha,
        "Treynor Ratio": PerformanceMetrics.calculate_treynor(p_rets, beta),
        "Information Ratio": PerformanceMetrics.calculate_information_ratio(p_rets, b_rets)
    }

    # 2. Trade Metrics (If log provided)
    if trade_log is not None:
        t_metrics = TradeMetrics.analyze_trades(trade_log)
        metrics.update(t_metrics)

    return metrics