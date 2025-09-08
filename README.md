# SPY Trading Strategy

A machine learning-based trading strategy for SPY (S&P 500 ETF) using Random Forest regression with dynamic position sizing and risk management.

## Features

- **Random Forest Model**: Predicts future returns using technical indicators
- **Dynamic Position Sizing**: Adjusts position size based on prediction confidence
- **Risk Management**: Trailing stop losses and portfolio limits
- **Technical Indicators**: Moving averages, RSI, MACD, Bollinger Bands, volatility measures

## Performance

- **Annualized Return**: 10.61%
- **Sharpe Ratio**: 0.77
- **Max Drawdown**: -8.18%
- **Win Rate**: 50.91%

## Usage

```python
from spy_trading_strategy import SPYTradingStrategy

strategy = SPYTradingStrategy()
results = strategy.backtest()
metrics = strategy.calculate_metrics()
strategy.plot_performance()
```

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
yfinance
```

## Data

The strategy uses historical SPY data from 2023-2025, 
either from the included pickle file or downloaded via yfinance.
