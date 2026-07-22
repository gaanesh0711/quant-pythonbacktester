"""
Quantitative Finance Backtester: SMA Crossover Strategy

This script downloads 1 year of historical data for AAPL using yfinance,
implements a 20-day vs 50-day Simple Moving Average (SMA) crossover trading strategy,
calculates key performance metrics (Total Return, Sharpe Ratio, Max Drawdown),
and compares performance against a Buy & Hold benchmark.
"""

import sys
import datetime
import numpy as np
import pandas as pd
import yfinance as yf


def download_data(ticker: str = "AAPL", period: str = "1y") -> pd.DataFrame:
    """Download historical price data for the specified ticker."""
    print(f"[INFO] Fetching {period} of historical data for ticker '{ticker}'...")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    if df.empty:
        raise ValueError(f"No data retrieved for ticker '{ticker}'. Please check your network connection or ticker symbol.")
    
    # Standardize column names
    df = df[['Close']].copy()
    print(f"[INFO] Successfully fetched {len(df)} trading days of data (from {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}).")
    return df


def run_sma_crossover_strategy(
    df: pd.DataFrame, fast_window: int = 20, slow_window: int = 50
) -> pd.DataFrame:
    """
    Computes SMA indicators, generates trading signals, and calculates strategy returns.
    
    Strategy Rules:
    - Long (1) when Fast SMA > Slow SMA
    - Cash (0) when Fast SMA <= Slow SMA
    - Position is shifted by 1 period to prevent lookahead bias.
    """
    df = df.copy()

    # Calculate Moving Averages
    df['SMA_Fast'] = df['Close'].rolling(window=fast_window).mean()
    df['SMA_Slow'] = df['Close'].rolling(window=slow_window).mean()

    # Signal Generation: 1 = Long, 0 = Cash
    df['Signal'] = np.where(df['SMA_Fast'] > df['SMA_Slow'], 1, 0)

    # Shift position by 1 day to execute trades on the next bar (avoid lookahead bias)
    df['Position'] = df['Signal'].shift(1).fillna(0)

    # Daily Asset Returns
    df['Market_Return'] = df['Close'].pct_change().fillna(0)

    # Strategy Daily Returns
    df['Strategy_Return'] = df['Position'] * df['Market_Return']

    # Cumulative Returns
    df['Market_Cum_Return'] = (1 + df['Market_Return']).cumprod()
    df['Strategy_Cum_Return'] = (1 + df['Strategy_Return']).cumprod()

    # Drawdowns
    df['Strategy_Peak'] = df['Strategy_Cum_Return'].cummax()
    df['Strategy_Drawdown'] = (df['Strategy_Cum_Return'] - df['Strategy_Peak']) / df['Strategy_Peak']

    df['Market_Peak'] = df['Market_Cum_Return'].cummax()
    df['Market_Drawdown'] = (df['Market_Cum_Return'] - df['Market_Peak']) / df['Market_Peak']

    return df


def calculate_metrics(returns: pd.Series, drawdown: pd.Series, risk_free_rate: float = 0.0) -> dict:
    """
    Calculates quantitative performance metrics:
    - Total Return (%)
    - Annualized Sharpe Ratio
    - Maximum Drawdown (%)
    """
    valid_returns = returns.dropna()
    if len(valid_returns) == 0:
        return {"Total Return": 0.0, "Sharpe Ratio": 0.0, "Max Drawdown": 0.0}

    # Total Cumulative Return
    total_return = (1 + valid_returns).prod() - 1.0

    # Annualized Sharpe Ratio (assuming 252 trading days)
    trading_days = 252
    daily_rf = risk_free_rate / trading_days
    excess_returns = valid_returns - daily_rf
    std_dev = excess_returns.std()

    if std_dev > 0:
        sharpe_ratio = (excess_returns.mean() / std_dev) * np.sqrt(trading_days)
    else:
        sharpe_ratio = 0.0

    # Max Drawdown
    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return * 100,      # as percentage
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown": max_drawdown * 100       # as percentage
    }


def generate_plot(df: pd.DataFrame, ticker: str = "AAPL", filename: str = "backtest_results.png"):
    """Generates and saves a performance chart showing price, SMAs, trades, and equity curve."""
    try:
        import matplotlib.pyplot as plt

        plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

        # Price and SMAs Plot
        ax1.plot(df.index, df['Close'], label=f'{ticker} Close Price', color='black', alpha=0.6, linewidth=1.5)
        ax1.plot(df.index, df['SMA_Fast'], label='20-Day SMA (Fast)', color='blue', linewidth=1.2)
        ax1.plot(df.index, df['SMA_Slow'], label='50-Day SMA (Slow)', color='orange', linewidth=1.2)

        # Highlight buy/sell signals
        df['Signal_Change'] = df['Signal'].diff()
        buys = df[df['Signal_Change'] == 1]
        sells = df[df['Signal_Change'] == -1]

        ax1.scatter(buys.index, buys['Close'], marker='^', color='green', s=100, label='Buy Signal', zorder=5)
        ax1.scatter(sells.index, sells['Close'], marker='v', color='red', s=100, label='Sell Signal', zorder=5)

        ax1.set_title(f'{ticker} 20/50 SMA Crossover Strategy Backtest', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price (USD)', fontsize=11)
        ax1.legend(loc='upper left')

        # Equity Curve Plot
        ax2.plot(df.index, df['Strategy_Cum_Return'], label='SMA Strategy', color='green', linewidth=1.5)
        ax2.plot(df.index, df['Market_Cum_Return'], label='Buy & Hold AAPL', color='gray', linestyle='--', alpha=0.7)
        ax2.set_title('Equity Growth (Cumulative Return)', fontsize=12)
        ax2.set_ylabel('Growth (Base = 1.0)', fontsize=11)
        ax2.set_xlabel('Date', fontsize=11)
        ax2.legend(loc='upper left')

        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"[INFO] Performance chart successfully saved to '{filename}'.")
    except Exception as e:
        print(f"[WARNING] Could not save performance plot: {e}")


def main():
    ticker = "AAPL"
    period = "1y"

    print("==================================================================")
    print("      QUANTITATIVE FINANCE BACKTESTER - SMA CROSSOVER STRATEGY    ")
    print("==================================================================")

    # 1. Download Data
    try:
        data = download_data(ticker=ticker, period=period)
    except Exception as e:
        print(f"[ERROR] Failed to download data: {e}")
        sys.exit(1)

    # 2. Run Strategy
    results_df = run_sma_crossover_strategy(data, fast_window=20, slow_window=50)

    # Filter out initial warm-up period where slow SMA is NaN for strategy stats evaluation
    strategy_df = results_df.dropna(subset=['SMA_Slow']).copy()

    # 3. Calculate Performance Metrics
    strategy_metrics = calculate_metrics(
        strategy_df['Strategy_Return'], strategy_df['Strategy_Drawdown']
    )
    benchmark_metrics = calculate_metrics(
        strategy_df['Market_Return'], strategy_df['Market_Drawdown']
    )

    # Count Signals / Trades
    trades_count = int((strategy_df['Signal'].diff().abs() == 1).sum())

    # 4. Display Summary Table
    print("\n------------------------------------------------------------------")
    print("                      PERFORMANCE SUMMARY                         ")
    print("------------------------------------------------------------------")
    print(f"Ticker:               {ticker}")
    print(f"Backtest Window:      {strategy_df.index[0].strftime('%Y-%m-%d')} to {strategy_df.index[-1].strftime('%Y-%m-%d')} ({len(strategy_df)} days)")
    print(f"Strategy:             20-Day SMA vs 50-Day SMA Crossover (Long/Cash)")
    print(f"Total Trade Signals:  {trades_count}")
    print("------------------------------------------------------------------")
    print(f"{'Metric':<25} | {'SMA Strategy':<15} | {'Buy & Hold (AAPL)':<15}")
    print("------------------------------------------------------------------")
    print(f"{'Total Return (%)':<25} | {strategy_metrics['Total Return']:>14.2f}% | {benchmark_metrics['Total Return']:>14.2f}%")
    print(f"{'Sharpe Ratio (Annualized)':<25} | {strategy_metrics['Sharpe Ratio']:>15.2f} | {benchmark_metrics['Sharpe Ratio']:>15.2f}")
    print(f"{'Max Drawdown (%)':<25} | {strategy_metrics['Max Drawdown']:>14.2f}% | {benchmark_metrics['Max Drawdown']:>14.2f}%")
    print("------------------------------------------------------------------\n")

    # 5. Generate Chart
    generate_plot(results_df, ticker=ticker, filename="backtest_results.png")

    print("[SUCCESS] Backtest execution completed successfully.")


if __name__ == "__main__":
    main()
