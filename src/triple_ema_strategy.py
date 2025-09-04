import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import matplotlib.dates as mdates
import seaborn as sns

plt.style.use('fivethirtyeight')
sns.set_palette("pastel")

def load_and_prepare_data():
    raw_data = pd.read_pickle('src/sp500.pkl')
    return raw_data.dropna(axis=1)[["Close", "Volume"]]

def calculate_positions(signals, close_prices, stop_pct=0.05):
    positions = signals.copy()
    
    for column in positions.columns:
        # Initialize position tracking
        current_position = 0
        entry_price = 0
        trailing_high = 0
        trailing_low = float('inf')
        
        for i in range(len(positions)):
            price = close_prices[column].iloc[i]
            signal = signals[column].iloc[i]
            
            # Update trailing prices
            if current_position > 0:
                trailing_high = max(trailing_high, price)
                if price <= trailing_high * (1 - stop_pct):  # Stop loss hit
                    current_position = 0
            elif current_position < 0:
                trailing_low = min(trailing_low, price)
                if price >= trailing_low * (1 + stop_pct):  # Stop loss hit
                    current_position = 0
            
            # Process new signals
            if signal != 0:
                current_position = signal
                entry_price = price
                trailing_high = price if signal > 0 else float('inf')
                trailing_low = price if signal < 0 else float('inf')
            
            positions[column].iloc[i] = current_position
    
    return positions

def calculate_returns(close_prices, positions):
    daily_returns = close_prices.pct_change()
    return daily_returns, (positions.shift(1) * daily_returns).fillna(0)

def calculate_performance_metrics(strategy_returns, benchmark_returns=None):
    # Calculate cumulative growth of $1
    cumulative_returns = (1 + strategy_returns).cumprod()
    years = len(strategy_returns) / 252 
    metrics = {}
    
    for column in strategy_returns.columns:
        col_returns = strategy_returns[column].dropna()
        if len(col_returns) == 0:
            continue
    
        total_return = cumulative_returns[column].iloc[-1] - 1
        annualized_return = (1 + total_return) ** (1 / years) - 1
        volatility = col_returns.std() * np.sqrt(252)
        cum_returns = (1 + col_returns).cumprod()
        
        metrics[column] = {
            'Total Return': total_return,
            'Annualized Return': annualized_return,
            'Annualized Volatility': volatility,
            'Sharpe Ratio': annualized_return / volatility if volatility != 0 else 0,
            'Maximum Drawdown': ((cum_returns / cum_returns.cummax()) - 1).min()  # Worst peak-to-trough decline
        }
    
    return metrics, cumulative_returns

def plot_strategy(ticker, close_prices, short_ema, mid_ema, long_ema, signals, cumulative_returns, save_plot=False):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    ax1.plot(close_prices[ticker], label='Close Price', alpha=0.5)
    ax1.plot(short_ema[ticker], label=f'Short EMA ({short_ema.name})', linestyle='--')
    ax1.plot(mid_ema[ticker], label=f'Mid EMA ({mid_ema.name})', linestyle='-.')
    ax1.plot(long_ema[ticker], label=f'Long EMA ({long_ema.name})', linestyle=':')
    
    buy_signals = signals[ticker][signals[ticker] == 1].index
    sell_signals = signals[ticker][signals[ticker] == -1].index
    
    ax1.scatter(buy_signals, close_prices.loc[buy_signals, ticker], marker='^', color='green', s=100, label='Buy Signal')
    ax1.scatter(sell_signals, close_prices.loc[sell_signals, ticker], marker='v', color='red', s=100, label='Sell Signal')
    
    ax1.set_title(f'Triple EMA Strategy - {ticker}')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax1.get_xticklabels(), rotation=45)
    
    ax2.plot(cumulative_returns[ticker], label='Strategy Returns', color='blue')
    ax2.set_title(f'Cumulative Returns - {ticker}')
    ax2.set_ylabel('Return')
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax2.get_xticklabels(), rotation=45)
    
    plt.tight_layout()
    if save_plot:
        plt.savefig(f'triple_ema_strategy_{ticker}.png')
    plt.close()

def calculate_emas(close_prices, short_window, mid_window, long_window):
    short_ema = close_prices.ewm(span=short_window, adjust=False).mean()
    mid_ema = close_prices.ewm(span=mid_window, adjust=False).mean()
    long_ema = close_prices.ewm(span=long_window, adjust=False).mean()
    return short_ema, mid_ema, long_ema

def calculate_rsi(data, periods=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_volume_surge(volume, lookback=20):
    vol_ma = volume.rolling(window=lookback).mean()
    return volume > (2 * vol_ma)

def generate_signals(close_prices, short_ema, mid_ema, long_ema, volume):
    signals = pd.DataFrame(index=close_prices.index, columns=close_prices.columns, data=0)
    
    for column in close_prices.columns:
        # Calculate RSI and volume surge
        rsi = calculate_rsi(close_prices[column])
        vol_surge = calculate_volume_surge(volume[column])
        
        # Buy conditions:
        # 1. Short EMA crosses above mid EMA
        # 2. All EMAs aligned bullishly
        # 3. RSI < 70 (not overbought)
        # 4. Volume surge confirmation
        buy_signal = (
            (short_ema[column] > mid_ema[column]) & 
            (short_ema[column].shift(1) <= mid_ema[column].shift(1)) &
            (short_ema[column] > mid_ema[column]) &
            (mid_ema[column] > long_ema[column]) &
            (rsi < 70) &
            vol_surge
        )
        
        # Sell conditions:
        # 1. Short EMA crosses below mid EMA
        # 2. RSI > 30 (not oversold)
        # 3. Volume surge confirmation
        sell_signal = (
            (short_ema[column] < mid_ema[column]) & 
            (short_ema[column].shift(1) >= mid_ema[column].shift(1)) &
            (rsi > 30) &
            vol_surge
        )
        
        signals.loc[buy_signal, column] = 1
        signals.loc[sell_signal, column] = -1
    
    return signals

def run_triple_ema_strategy(ticker=None, short_window=3, mid_window=8, long_window=13, stop_pct=0.05):
    clean_data = load_and_prepare_data()
    close_prices = clean_data["Close"]
    if ticker and ticker in close_prices.columns:
        close_prices = close_prices[[ticker]]
    
    short_ema, mid_ema, long_ema = calculate_emas(close_prices, short_window, mid_window, long_window)
    short_ema.name, mid_ema.name, long_ema.name = short_window, mid_window, long_window
    
    signals = generate_signals(close_prices, short_ema, mid_ema, long_ema, clean_data['Volume'])
    positions = calculate_positions(signals, close_prices, stop_pct=stop_pct)
    daily_returns, strategy_returns = calculate_returns(close_prices, positions)
    metrics, cumulative_returns = calculate_performance_metrics(strategy_returns)
    
    print("\nTop 5 Most Profitable Stocks:")
    # Sort stocks by total return
    sorted_stocks = sorted(metrics.items(), key=lambda x: x[1]['Total Return'], reverse=True)[:5]
    
    for ticker, ticker_metrics in sorted_stocks:
        print(f"\n{ticker}:")
        for metric_name, metric_value in ticker_metrics.items():
            if metric_name == 'Maximum Drawdown':
                print(f"  {metric_name}: {metric_value:.2%}")
            else:
                print(f"  {metric_name}: {metric_value:.4f}")
    

    for ticker in close_prices.columns:
        plot_strategy(ticker, close_prices, short_ema, mid_ema, long_ema, signals, cumulative_returns, save_plot=False)
    
    return {
        'close_prices': close_prices,
        'short_ema': short_ema,
        'mid_ema': mid_ema,
        'long_ema': long_ema,
        'signals': signals,
        'positions': positions,
        'daily_returns': daily_returns,
        'strategy_returns': strategy_returns,
        'metrics': metrics,
        'cumulative_returns': cumulative_returns
    }

if __name__ == "__main__":
    # Run strategy on all S&P 500 stocks
    results = run_triple_ema_strategy()
