#!/usr/bin/env python3
"""
Live Trading Signal Bot
Connects to live market data and predicts 1-minute candle direction using XGBoost
"""

import asyncio
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Market Data
import yfinance as yf

# Technical Analysis
import ta
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator

# Machine Learning
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Configuration
import config

# Global data storage
pair_data = {}
pair_models = {}
pair_scalers = {}
pair_last_candle_time = {}  # Track last processed candle timestamp per symbol
pair_last_predictions = {}  # Track predictions to verify accuracy
signal_stats = {
    'total_signals': 0,
    'correct_predictions': 0,
    'verified_predictions': 0,  # Count of predictions that were verified
    'confidences': [],
    'predictions': []
}

# Symbol mapping for yfinance
SYMBOL_MAP = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "XAUUSD": "GC=F",  # Gold futures
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD"
}


class TradingSignalBot:
    """Main trading signal bot class"""
    
    def __init__(self):
        self.pairs = config.TRADING_PAIRS
        self.running = False
        self.reconnect_attempts = 0
        
    def connect_to_tradingview(self):
        """Initialize connection (yfinance doesn't need explicit connection)"""
        try:
            print("🔌 Initializing market data connection...")
            print("✅ Connection ready!")
            self.reconnect_attempts = 0
            return True
        except Exception as e:
            print(f"❌ Error initializing connection: {e}")
            return False
    
    def auto_reconnect(self):
        """Automatically reconnect if connection drops"""
        while self.reconnect_attempts < config.MAX_RECONNECT_ATTEMPTS:
            self.reconnect_attempts += 1
            print(f"🔄 Reconnection attempt {self.reconnect_attempts}/{config.MAX_RECONNECT_ATTEMPTS}...")
            time.sleep(config.RECONNECT_DELAY)
            
            if self.connect_to_tradingview():
                return True
        
        print(f"❌ Failed to reconnect after {config.MAX_RECONNECT_ATTEMPTS} attempts")
        return False
    
    def get_yfinance_symbol(self, symbol):
        """Convert trading pair to yfinance symbol"""
        return SYMBOL_MAP.get(symbol, symbol)
    
    def fetch_candle_data(self, symbol, num_candles=500):
        """Fetch historical candle data for a symbol"""
        try:
            yf_symbol = self.get_yfinance_symbol(symbol)
            
            # Calculate period needed for N candles (1-minute data)
            # Get a bit more to ensure we have enough after cleaning
            period_days = max(2, (num_candles * 2) // (60 * 24))  # Convert minutes to days
            
            # Fetch 1-minute data
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(period=f"{period_days}d", interval="1m")
            
            if df is None or len(df) == 0:
                print(f"⚠️  No data received for {symbol} ({yf_symbol})")
                return None
            
            # Standardize column names
            df = df.rename(columns=str.lower)
            df.columns = df.columns.str.replace(' ', '_')
            
            # Keep only the last N candles
            if len(df) > num_candles:
                df = df.iloc[-num_candles:]
            
            return df
            
        except Exception as e:
            print(f"❌ Error fetching data for {symbol}: {e}")
            return None
    
    def calculate_indicators(self, df):
        """Calculate all technical indicators"""
        if df is None or len(df) < 50:
            return None
        
        try:
            # Make a copy to avoid warnings
            df = df.copy()
            
            # RSI
            rsi_indicator = RSIIndicator(close=df['close'], window=config.RSI_PERIOD)
            df['rsi'] = rsi_indicator.rsi()
            
            # MACD
            macd = MACD(
                close=df['close'],
                window_slow=config.MACD_SLOW,
                window_fast=config.MACD_FAST,
                window_sign=config.MACD_SIGNAL
            )
            df['macd'] = macd.macd()
            df['macd_signal'] = macd.macd_signal()
            df['macd_diff'] = macd.macd_diff()
            
            # EMAs
            ema_fast = EMAIndicator(close=df['close'], window=config.EMA_FAST)
            ema_slow = EMAIndicator(close=df['close'], window=config.EMA_SLOW)
            df['ema_fast'] = ema_fast.ema_indicator()
            df['ema_slow'] = ema_slow.ema_indicator()
            df['ema_cross'] = (df['ema_fast'] > df['ema_slow']).astype(int)
            
            # SMAs
            for period in config.SMA_PERIODS:
                sma = SMAIndicator(close=df['close'], window=period)
                df[f'sma_{period}'] = sma.sma_indicator()
            
            # Bollinger Bands
            bb = BollingerBands(
                close=df['close'],
                window=config.BB_PERIOD,
                window_dev=config.BB_STD
            )
            df['bb_high'] = bb.bollinger_hband()
            df['bb_mid'] = bb.bollinger_mavg()
            df['bb_low'] = bb.bollinger_lband()
            df['bb_width'] = df['bb_high'] - df['bb_low']
            
            # ATR
            atr = AverageTrueRange(
                high=df['high'],
                low=df['low'],
                close=df['close'],
                window=config.ATR_PERIOD
            )
            df['atr'] = atr.average_true_range()
            
            # OBV
            obv = OnBalanceVolumeIndicator(close=df['close'], volume=df['volume'])
            df['obv'] = obv.on_balance_volume()
            
            # Stochastic Oscillator
            stoch = StochasticOscillator(
                high=df['high'],
                low=df['low'],
                close=df['close'],
                window=config.STOCH_PERIOD
            )
            df['stoch_k'] = stoch.stoch()
            df['stoch_d'] = stoch.stoch_signal()
            
            # RSM (Relative Strength Momentum)
            # Normalized average of RSI + MACD histogram + Stochastic %K
            max_macd = df['macd_diff'].abs().max()
            if max_macd > 0:
                normalized_macd = df['macd_diff'] / max_macd
            else:
                normalized_macd = 0
                
            df['rsm'] = (
                (df['rsi'] / 100) +
                normalized_macd +
                (df['stoch_k'] / 100)
            ) / 3
            
            # Price change (target variable)
            df['price_change'] = df['close'].pct_change()
            df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
            
            # Drop NaN values
            df = df.dropna()
            
            return df
            
        except Exception as e:
            print(f"❌ Error calculating indicators: {e}")
            return None
    
    def prepare_features(self, df):
        """Prepare feature matrix for ML model"""
        if df is None or len(df) == 0:
            return None, None
        
        # Feature columns
        feature_cols = [
            'rsi', 'macd', 'macd_signal', 'macd_diff',
            'ema_fast', 'ema_slow', 'ema_cross',
            'sma_5', 'sma_20', 'sma_50',
            'bb_high', 'bb_mid', 'bb_low', 'bb_width',
            'atr', 'obv', 'stoch_k', 'stoch_d', 'rsm',
            'price_change'
        ]
        
        # Check if all features exist
        available_cols = [col for col in feature_cols if col in df.columns]
        
        if len(available_cols) < len(feature_cols):
            missing = set(feature_cols) - set(available_cols)
            print(f"⚠️  Missing features: {missing}")
        
        X = df[available_cols].copy()
        y = df['target'].copy() if 'target' in df.columns else None
        
        return X, y
    
    def train_model(self, symbol, X, y):
        """Train XGBoost model for a symbol"""
        if X is None or y is None or len(X) < config.MIN_CANDLES_FOR_TRAINING:
            return None
        
        try:
            # Use rolling window
            if len(X) > config.ROLLING_WINDOW_SIZE:
                X = X.iloc[-config.ROLLING_WINDOW_SIZE:]
                y = y.iloc[-config.ROLLING_WINDOW_SIZE:]
            
            # Scale features
            if symbol not in pair_scalers:
                pair_scalers[symbol] = StandardScaler()
            
            X_scaled = pair_scalers[symbol].fit_transform(X)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, shuffle=False
            )
            
            # Train XGBoost model
            model = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
            model.fit(X_train, y_train)
            
            # Evaluate
            train_score = model.score(X_train, y_train)
            test_score = model.score(X_test, y_test)
            
            print(f"📊 {symbol} - Model trained | Train: {train_score:.2%} | Test: {test_score:.2%}")
            
            return model
            
        except Exception as e:
            print(f"❌ Error training model for {symbol}: {e}")
            return None
    
    def predict_next_candle(self, symbol):
        """Generate prediction for next candle"""
        if symbol not in pair_data or symbol not in pair_models:
            return None
        
        try:
            df = pair_data[symbol]
            model = pair_models[symbol]
            
            # Get latest candle features
            X, _ = self.prepare_features(df)
            if X is None or len(X) == 0:
                return None
            
            # Scale features
            latest_features = X.iloc[-1:].copy()
            if symbol in pair_scalers:
                latest_features_scaled = pair_scalers[symbol].transform(latest_features)
            else:
                latest_features_scaled = latest_features
            
            # Predict
            prediction = model.predict(latest_features_scaled)[0]
            confidence = model.predict_proba(latest_features_scaled)[0]
            confidence_pct = max(confidence) * 100
            
            # Get current indicator values
            latest = df.iloc[-1]
            
            result = {
                'symbol': symbol,
                'prediction': 'UP 🔼' if prediction == 1 else 'DOWN 🔽',
                'confidence': confidence_pct,
                'rsi': latest['rsi'],
                'macd': latest['macd'],
                'ema_cross': latest['ema_fast'] > latest['ema_slow'],
                'stoch_k': latest['stoch_k'],
                'atr': latest['atr'],
                'rsm': latest['rsm'],
                'close': latest['close'],
                'timestamp': datetime.now()
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Error predicting for {symbol}: {e}")
            return None
    
    def send_signal(self, signal):
        """Print and log the signal"""
        if signal is None:
            return
        
        # Format output
        print("\n" + "=" * 50)
        print(f"Pair: {signal['symbol']}")
        print(f"Timeframe: 1-Minute")
        print(f"Next Candle: {signal['prediction']}")
        print(f"Confidence: {signal['confidence']:.1f}%")
        print(f"RSI: {signal['rsi']:.2f} | MACD: {signal['macd']:.6f} | EMA8>EMA21: {signal['ema_cross']}")
        print(f"Stoch: {signal['stoch_k']:.2f} | ATR: {signal['atr']:.6f} | RSM: {signal['rsm']:.4f}")
        print(f"Current Price: {signal['close']:.5f}")
        print(f"Time: {signal['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 50)
        
        # Log to CSV
        self.log_signal_to_csv(signal)
        
        # Update statistics
        signal_stats['total_signals'] += 1
        signal_stats['confidences'].append(signal['confidence'])
        
        # Show stats every N signals
        if signal_stats['total_signals'] % config.STATS_INTERVAL == 0:
            self.show_statistics()
    
    def log_signal_to_csv(self, signal):
        """Save signal to CSV file"""
        try:
            # Prepare log entry
            log_entry = {
                'timestamp': signal['timestamp'],
                'symbol': signal['symbol'],
                'prediction': signal['prediction'],
                'confidence': signal['confidence'],
                'rsi': signal['rsi'],
                'macd': signal['macd'],
                'ema_cross': signal['ema_cross'],
                'stoch_k': signal['stoch_k'],
                'atr': signal['atr'],
                'rsm': signal['rsm'],
                'price': signal['close']
            }
            
            # Append to CSV
            log_df = pd.DataFrame([log_entry])
            
            try:
                existing_df = pd.read_csv(config.LOG_FILE)
                log_df = pd.concat([existing_df, log_df], ignore_index=True)
            except FileNotFoundError:
                pass
            
            log_df.to_csv(config.LOG_FILE, index=False)
            
        except Exception as e:
            print(f"⚠️  Error logging signal: {e}")
    
    def show_statistics(self):
        """Display summary statistics"""
        print("\n" + "📈" * 25)
        print(f"STATISTICS (Last {config.STATS_INTERVAL} signals)")
        print(f"Total Signals Generated: {signal_stats['total_signals']}")
        
        # Calculate accuracy (only from verified predictions)
        verified = signal_stats['verified_predictions']
        if verified > 0:
            accuracy = (signal_stats['correct_predictions'] / verified) * 100
            print(f"Prediction Accuracy: {accuracy:.2f}% ({signal_stats['correct_predictions']}/{verified})")
        
        if signal_stats['confidences']:
            avg_confidence = np.mean(signal_stats['confidences'][-config.STATS_INTERVAL:])
            print(f"Average Confidence: {avg_confidence:.2f}%")
            print(f"Min Confidence: {min(signal_stats['confidences'][-config.STATS_INTERVAL:]):.2f}%")
            print(f"Max Confidence: {max(signal_stats['confidences'][-config.STATS_INTERVAL:]):.2f}%")
        
        print("📈" * 25 + "\n")
    
    def verify_previous_prediction(self, symbol, current_close):
        """Verify accuracy of previous prediction (one-time check)"""
        if symbol in pair_last_predictions:
            prev = pair_last_predictions[symbol]
            prev_close = prev['close']
            prev_prediction = prev['prediction']
            
            # Check if prediction was correct
            actual_direction = 'UP 🔼' if current_close > prev_close else 'DOWN 🔽'
            if prev_prediction == actual_direction:
                signal_stats['correct_predictions'] += 1
            
            # Increment verified count and remove prediction (to avoid double-counting)
            signal_stats['verified_predictions'] += 1
            del pair_last_predictions[symbol]
    
    def process_new_candle(self, symbol):
        """Process a new candle for a symbol (only if it's a new candle)"""
        try:
            # Fetch latest data
            df = self.fetch_candle_data(symbol)
            
            if df is None or len(df) < 50:
                if symbol not in pair_data:  # Only print on first failure
                    print(f"⚠️  Insufficient data for {symbol}")
                return
            
            # Get the latest candle timestamp
            latest_candle_time = df.index[-1]
            
            # Check if this is a new candle
            if symbol in pair_last_candle_time:
                if latest_candle_time <= pair_last_candle_time[symbol]:
                    # Same candle, skip processing
                    return
            
            # Update last candle time
            pair_last_candle_time[symbol] = latest_candle_time
            
            # Verify previous prediction accuracy if we have one
            if symbol in pair_data and len(pair_data[symbol]) > 0:
                self.verify_previous_prediction(symbol, df['close'].iloc[-1])
            
            # Calculate indicators
            df_with_indicators = self.calculate_indicators(df)
            
            if df_with_indicators is None:
                print(f"⚠️  Failed to calculate indicators for {symbol}")
                return
            
            # Store data
            pair_data[symbol] = df_with_indicators
            
            # Train/update model
            X, y = self.prepare_features(df_with_indicators)
            
            if X is not None and y is not None:
                # Train model if not exists or retrain periodically
                candle_count = len(df_with_indicators)
                if symbol not in pair_models or candle_count % config.RETRAIN_INTERVAL == 0:
                    model = self.train_model(symbol, X, y)
                    if model is not None:
                        pair_models[symbol] = model
            
            # Generate prediction if model exists
            if symbol in pair_models:
                signal = self.predict_next_candle(symbol)
                
                if signal and signal['confidence'] >= config.CONFIDENCE_THRESHOLD:
                    # Store prediction for accuracy tracking
                    pair_last_predictions[symbol] = {
                        'prediction': signal['prediction'],
                        'close': signal['close'],
                        'timestamp': latest_candle_time
                    }
                    self.send_signal(signal)
            else:
                print(f"⏳ {symbol} - Collecting data for model training...")
        
        except Exception as e:
            print(f"❌ Error processing {symbol}: {e}")
            # On error, try to reconnect
            if "fetch" in str(e).lower() or "connection" in str(e).lower():
                self.auto_reconnect()
    
    async def monitor_pair(self, symbol):
        """Monitor a single trading pair"""
        print(f"👁️  Started monitoring {symbol}")
        
        while self.running:
            try:
                # Process candle
                self.process_new_candle(symbol)
                
                # Wait before next check
                await asyncio.sleep(config.UPDATE_INTERVAL)
                
            except Exception as e:
                print(f"❌ Error in monitor loop for {symbol}: {e}")
                await asyncio.sleep(config.UPDATE_INTERVAL)
    
    async def run_async(self):
        """Run bot with async monitoring of multiple pairs"""
        self.running = True
        
        # Create tasks for all pairs
        tasks = [self.monitor_pair(symbol) for symbol in self.pairs]
        
        try:
            await asyncio.gather(*tasks)
        except KeyboardInterrupt:
            print("\n⏹️  Stopping bot...")
            self.running = False
    
    def run(self):
        """Main entry point to run the bot"""
        print("\n" + "🤖" * 25)
        print("  LIVE TRADING SIGNAL BOT")
        print("🤖" * 25 + "\n")
        
        print(f"📊 Monitoring pairs: {', '.join(self.pairs)}")
        print(f"⏱️  Timeframe: 1-Minute")
        print(f"🔄 Update interval: {config.UPDATE_INTERVAL} seconds")
        print(f"📁 Signals will be logged to: {config.LOG_FILE}\n")
        
        # Connect to market data
        if not self.connect_to_tradingview():
            if not self.auto_reconnect():
                print("❌ Failed to establish connection. Exiting.")
                return
        
        # Run async event loop
        try:
            asyncio.run(self.run_async())
        except KeyboardInterrupt:
            print("\n👋 Bot stopped by user")
        except Exception as e:
            print(f"\n❌ Fatal error: {e}")
            # Try to reconnect
            if self.auto_reconnect():
                print("✅ Reconnected! Restarting bot...")
                self.run()


def main():
    """Main function"""
    bot = TradingSignalBot()
    bot.run()


if __name__ == "__main__":
    main()
