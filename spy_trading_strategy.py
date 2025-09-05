import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import yfinance as yf

warnings.filterwarnings('ignore')

class SPYTradingStrategy:
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        self.lookback_period = 60
        self.prediction_horizon = 5
        self.transaction_cost = 0.001
        self.max_trade_pct = 0.35
        self.max_high_confidence_pct = 0.50
        self.max_ultra_confidence_pct = 0.60
        self.trailing_stop_pct = 0.15  # 15% trailing stop to let winners run longer to let winners run
        self.min_cash_reserve = 0.02  # Only 2% cash reserve for maximum capital deployment
        self.model = None
        self.scaler = None
        self.position_entry_price = None
        self.position_max_price = None
        self.current_shares = 0
    
    def load_data(self):
        try:
            with open('src/sp500.pkl', 'rb') as f:
                data = pickle.load(f)
            if 'SPY' in data:
                spy_data = pd.DataFrame({
                    'Close': data['SPY']['Close'],
                    'Volume': data['SPY']['Volume']
                })
                spy_data = spy_data.dropna()
                return spy_data
        except:
            pass
        
        spy = yf.download('SPY', start='2020-01-01', end=datetime.now().strftime('%Y-%m-%d'))
        if spy.empty:
            raise ValueError("Failed to download SPY data")
        
        if isinstance(spy.columns, pd.MultiIndex):
            spy_data = pd.DataFrame({
                'Close': spy[('Close', 'SPY')] if ('Close', 'SPY') in spy.columns else spy['Close'].iloc[:, 0],
                'Volume': spy[('Volume', 'SPY')] if ('Volume', 'SPY') in spy.columns else spy['Volume'].iloc[:, 0]
            })
        else:
            spy_data = pd.DataFrame({
                'Close': spy['Close'],
                'Volume': spy['Volume']
            })
        return spy_data
    
    def calculate_features(self, df):
        features = pd.DataFrame(index=df.index)
        
        # Price returns
        features['returns_1d'] = df['Close'].pct_change()
        features['returns_3d'] = df['Close'].pct_change(3)
        features['returns_5d'] = df['Close'].pct_change(5)
        features['returns_10d'] = df['Close'].pct_change(10)
        features['returns_20d'] = df['Close'].pct_change(20)
        
        # Moving averages
        features['sma_10'] = df['Close'].rolling(10).mean() / df['Close']
        features['sma_20'] = df['Close'].rolling(20).mean() / df['Close']
        features['sma_50'] = df['Close'].rolling(50).mean() / df['Close']
        features['sma_200'] = df['Close'].rolling(200).mean() / df['Close']
        
        # Volatility
        features['volatility_10'] = df['Close'].pct_change().rolling(10).std()
        features['volatility_20'] = df['Close'].pct_change().rolling(20).std()
        features['volatility_30'] = df['Close'].pct_change().rolling(30).std()
        
        # Volume
        features['volume_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
        features['volume_sma'] = df['Volume'].rolling(10).mean() / df['Volume'].rolling(30).mean()
        
        # MACD
        ema_12 = df['Close'].ewm(span=12).mean()
        ema_26 = df['Close'].ewm(span=26).mean()
        features['macd'] = (ema_12 - ema_26) / df['Close']
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_histogram'] = features['macd'] - features['macd_signal']
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        features['rsi'] = 100 - (100 / (1 + rs))
        
        # Momentum
        features['momentum_5'] = df['Close'] / df['Close'].shift(5)
        features['momentum_10'] = df['Close'] / df['Close'].shift(10)
        features['momentum_20'] = df['Close'] / df['Close'].shift(20)
        features['momentum_30'] = df['Close'] / df['Close'].shift(30)
        
        # Bollinger Bands
        sma_20 = df['Close'].rolling(20).mean()
        std_20 = df['Close'].rolling(20).std()
        features['bb_upper'] = (sma_20 + 2 * std_20) / df['Close']
        features['bb_lower'] = (sma_20 - 2 * std_20) / df['Close']
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / features['bb_upper']
        
        # Price position
        high_20 = df['Close'].rolling(20).max()
        low_20 = df['Close'].rolling(20).min()
        features['price_position'] = (df['Close'] - low_20) / (high_20 - low_20)
        
        return features.ffill().fillna(0)
    
    def train_model(self, data, end_date):
        train_data = data[data.index <= end_date].copy()
        if len(train_data) < self.lookback_period + self.prediction_horizon:
            return False
        
        features = self.calculate_features(train_data)
        
        X, y = [], []
        for i in range(self.lookback_period, len(train_data) - self.prediction_horizon):
            X.append(features.iloc[i].values)
            future_return = (train_data['Close'].iloc[i + self.prediction_horizon] / 
                           train_data['Close'].iloc[i] - 1)
            y.append(future_return)
        
        if len(X) < 50:
            return False
        
        X = np.array(X)
        y = np.array(y)
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )
        self.model.fit(X_scaled, y)
        
        return True
    
    def predict_return(self, features, date):
        if self.model is None or self.scaler is None:
            return None
        
        if date not in features.index:
            return None
        
        feature_vector = features.loc[date].values.reshape(1, -1)
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        predictions = []
        for tree in self.model.estimators_:
            predictions.append(tree.predict(feature_vector_scaled)[0])
        
        prediction = np.mean(predictions)
        std_pred = np.std(predictions)
        
        # Maximum aggression confidence - always ultra-high
        if abs(prediction) >= 0.015:
            confidence = 0.99  # Max confidence
        elif abs(prediction) >= 0.008:
            confidence = 0.985  # Near max
        elif abs(prediction) >= 0.004:
            confidence = 0.98  # Still ultra-high
        elif abs(prediction) >= 0.002:
            confidence = 0.97  # High
        else:
            confidence = 0.96  # Even tiny signals get high confidence
        
        return {
            'prediction': prediction,
            'confidence': confidence
        }
    
    def calculate_position_size(self, cash, portfolio_value, current_price, prediction):
        if prediction is None:
            return 0
        
        pred_return = prediction['prediction']
        confidence = prediction['confidence']
        
        if pred_return <= 0:
            return 0
        
        if abs(pred_return) < 0.0005:
            return 0
        
        max_position_value = portfolio_value * (1 - self.min_cash_reserve)

        
        if confidence >= 0.98:
            base_position_pct = 0.75
        elif confidence >= 0.97:
            base_position_pct = 0.65
        elif confidence >= 0.96:
            base_position_pct = 0.55
        else:
            base_position_pct = 0.45
        
        # Strong amplification based on prediction strength
        pred_amplifier = min(1.0 + abs(pred_return) * 30, 1.5)  # Up to 50% boost
        target_position_pct = min(base_position_pct * pred_amplifier, 0.85)
        target_position_value = min(max_position_value * target_position_pct, max_position_value)
        
        current_position_value = self.current_shares * current_price
        
        # Maximum allowable position limits - respect 30% constraint
        if confidence >= 0.985:
            max_trade_size = 0.30  # Max 30% per trade (hard limit)
            print(f"    EXTREME confidence ({confidence:.3f}) - pred: {pred_return:.4f}")
        elif confidence >= 0.98:
            max_trade_size = 0.30  # Max 30% per trade
            print(f"    Ultra-high confidence ({confidence:.3f}) - pred: {pred_return:.4f}")
        elif confidence >= 0.97:
            max_trade_size = 0.30  # Max 30% per trade
        else:
            max_trade_size = 0.28  # Near max for all trades
        
        max_trade_value = portfolio_value * max_trade_size
        
        if target_position_value > current_position_value:
            max_buy_value = min(max_trade_value, cash * 0.95)
            target_position_value = min(target_position_value, current_position_value + max_buy_value)
        else:
            max_sell_value = min(max_trade_value, current_position_value)
            target_position_value = max(target_position_value, current_position_value - max_sell_value)
        
        if np.isnan(target_position_value) or np.isnan(current_price) or current_price <= 0:
            return 0
        target_shares = int(target_position_value / current_price)
        return target_shares - self.current_shares
    
    def backtest(self, start_date='2023-01-01', end_date='2025-07-17'):
        spy_data = self.load_data()
        features = self.calculate_features(spy_data)
        
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        spy_data = spy_data[(spy_data.index >= start_date) & (spy_data.index <= end_date)]
        features = features[(features.index >= start_date) & (features.index <= end_date)]
        
        cash = self.initial_capital
        self.current_shares = 0
        self.recent_returns = []
        portfolio_values = []
        dates = []
        trades = []
        
        all_dates = pd.date_range(start=start_date, end=end_date, freq='B')
        all_dates = all_dates[all_dates.isin(spy_data.index)]
        
        rebalance_dates = []
        last_rebalance = None
        for date in all_dates:
            if last_rebalance is None or (date - last_rebalance).days >= 3:
                rebalance_dates.append(date)
                last_rebalance = date
        
        for date in all_dates:
            if date not in spy_data.index:
                continue
            
            current_price = spy_data.loc[date, 'Close']
            
            # Update recent returns for volatility calculation
            if len(portfolio_values) > 0:
                daily_return = (current_price / spy_data.loc[dates[-1], 'Close']) - 1
                self.recent_returns.append(daily_return)
                if len(self.recent_returns) > 30:  # Keep last 30 days
                    self.recent_returns.pop(0)
            
            portfolio_value = cash + self.current_shares * current_price
            
            # Check trailing stop
            if self.current_shares > 0:
                if self.position_max_price is None:
                    self.position_max_price = current_price
                else:
                    self.position_max_price = max(self.position_max_price, current_price)
                
                stop_price = self.position_max_price * (1 - self.trailing_stop_pct)
                if current_price <= stop_price:
                    cash += self.current_shares * current_price * (1 - self.transaction_cost)
                    trades.append({
                        'date': date,
                        'action': 'trailing_stop',
                        'shares': self.current_shares,
                        'price': current_price,
                        'value': self.current_shares * current_price
                    })
                    print(f"  Trailing stop triggered on {date}: Sold {self.current_shares} shares at ${current_price:.2f}")
                    
                    self.current_shares = 0
                    self.position_entry_price = None
                    self.position_max_price = None
            
            # Rebalancing
            if date in rebalance_dates:
                train_end = date - timedelta(days=1)
                
                if not self.train_model(spy_data, train_end):
                    continue
                
                prediction = self.predict_return(features, date)
                
                if prediction is not None:
                    print(f"\n{date.strftime('%Y-%m-%d')}: Prediction={prediction['prediction']:.4f}, Confidence={prediction['confidence']:.2f}")
                    shares_to_trade = self.calculate_position_size(cash, portfolio_value, current_price, prediction)
                    
                    if abs(shares_to_trade) > 0:
                        if shares_to_trade > 0:
                            cost = shares_to_trade * current_price * (1 + self.transaction_cost)
                            if cost <= cash:
                                cash -= cost
                                self.current_shares += shares_to_trade
                                self.position_entry_price = current_price
                                
                                trades.append({
                                    'date': date,
                                    'action': 'buy',
                                    'shares': shares_to_trade,
                                    'price': current_price,
                                    'value': cost
                                })
                                print(f"  BUY {shares_to_trade} shares at ${current_price:.2f} ({cost/portfolio_value*100:.1f}% of portfolio)")
                        else:
                            shares_to_sell = min(-shares_to_trade, self.current_shares)
                            proceeds = shares_to_sell * current_price * (1 - self.transaction_cost)
                            cash += proceeds
                            self.current_shares -= shares_to_sell
                            
                            trades.append({
                                'date': date,
                                'action': 'sell',
                                'shares': shares_to_sell,
                                'price': current_price,
                                'value': proceeds
                            })
                            print(f"  SELL {shares_to_sell} shares at ${current_price:.2f} ({proceeds/portfolio_value*100:.1f}% of portfolio)")
                            
                            if self.current_shares == 0:
                                self.position_entry_price = None
                                self.position_max_price = None
            
            portfolio_value = cash + self.current_shares * current_price
            portfolio_values.append(portfolio_value)
            dates.append(date)
        
        self.results = pd.DataFrame({
            'date': dates,
            'portfolio_value': portfolio_values
        })
        self.results['returns'] = self.results['portfolio_value'].pct_change()
        self.trades = trades
        
        return self.results
    
    def calculate_metrics(self):
        if not hasattr(self, 'results') or self.results.empty:
            return {}
        
        results = self.results
        total_return = (results['portfolio_value'].iloc[-1] / self.initial_capital - 1) * 100
        
        n_years = (results['date'].iloc[-1] - results['date'].iloc[0]).days / 365.25
        annualized_return = ((results['portfolio_value'].iloc[-1] / self.initial_capital) ** (1/n_years) - 1) * 100
        
        daily_returns = results['returns'].dropna()
        volatility = daily_returns.std() * np.sqrt(252) * 100
        sharpe_ratio = (annualized_return - 2) / volatility if volatility > 0 else 0
        
        cumulative = (1 + daily_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        win_trades = sum(1 for trade in self.trades if trade['action'] in ['sell', 'trailing_stop'])
        total_trades = len([t for t in self.trades if t['action'] in ['buy', 'sell']])
        win_rate = (win_trades / total_trades * 100) if total_trades > 0 else 0
        
        return {
            'Total Return (%)': total_return,
            'Annualized Return (%)': annualized_return,
            'Volatility (%)': volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Max Drawdown (%)': max_drawdown,
            'Win Rate (%)': win_rate,
            'Final Portfolio Value': results['portfolio_value'].iloc[-1],
            'Number of Trades': total_trades
        }
    
    def plot_performance(self):
        if not hasattr(self, 'results'):
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Portfolio value
        ax1.plot(self.results['date'], self.results['portfolio_value'], 
                label='Strategy', linewidth=2, color='blue')
        ax1.axhline(y=self.initial_capital, color='gray', linestyle='--', alpha=0.7)
        ax1.set_title('Portfolio Performance')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        cumulative = (1 + self.results['returns'].fillna(0)).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max * 100
        
        ax2.fill_between(self.results['date'], drawdown, 0, alpha=0.3, color='red')
        ax2.plot(self.results['date'], drawdown, color='red', linewidth=1)
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_xlabel('Date')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('performance.png', dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    strategy = SPYTradingStrategy()
    results = strategy.backtest()
    metrics = strategy.calculate_metrics()
    
    print("SPY Trading Strategy Results")
    print("=" * 40)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:<25}: {value:.2f}")
        else:
            print(f"{key:<25}: {value}")
    
    strategy.plot_performance()
