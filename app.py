#!/usr/bin/env python3
"""
Trading Signal Web App
Click a button to predict the next 1-minute candle direction
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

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

# Symbol mapping
SYMBOL_MAP = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "Gold (XAU/USD)": "GC=F",
    "Bitcoin (BTC/USD)": "BTC-USD"
}

# Store models in session state
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'scalers' not in st.session_state:
    st.session_state.scalers = {}
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []


def fetch_data(symbol, num_candles=500):
    """Fetch historical candle data"""
    try:
        yf_symbol = SYMBOL_MAP.get(symbol, symbol)
        period_days = max(2, (num_candles * 2) // (60 * 24))
        
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(period=f"{period_days}d", interval="1m")
        
        if df is None or len(df) == 0:
            return None
        
        df = df.rename(columns=str.lower)
        df.columns = df.columns.str.replace(' ', '_')
        
        if len(df) > num_candles:
            df = df.iloc[-num_candles:]
        
        return df
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None


def calculate_indicators(df):
    """Calculate all technical indicators"""
    if df is None or len(df) < 50:
        return None
    
    try:
        df = df.copy()
        
        # RSI
        rsi_indicator = RSIIndicator(close=df['close'], window=14)
        df['rsi'] = rsi_indicator.rsi()
        
        # MACD
        macd = MACD(close=df['close'], window_slow=26, window_fast=12, window_sign=9)
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
        
        # EMAs
        ema_fast = EMAIndicator(close=df['close'], window=8)
        ema_slow = EMAIndicator(close=df['close'], window=21)
        df['ema_fast'] = ema_fast.ema_indicator()
        df['ema_slow'] = ema_slow.ema_indicator()
        df['ema_cross'] = (df['ema_fast'] > df['ema_slow']).astype(int)
        
        # SMAs
        for period in [5, 20, 50]:
            sma = SMAIndicator(close=df['close'], window=period)
            df[f'sma_{period}'] = sma.sma_indicator()
        
        # Bollinger Bands
        bb = BollingerBands(close=df['close'], window=20, window_dev=2)
        df['bb_high'] = bb.bollinger_hband()
        df['bb_mid'] = bb.bollinger_mavg()
        df['bb_low'] = bb.bollinger_lband()
        df['bb_width'] = df['bb_high'] - df['bb_low']
        
        # ATR
        atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14)
        df['atr'] = atr.average_true_range()
        
        # OBV
        obv = OnBalanceVolumeIndicator(close=df['close'], volume=df['volume'])
        df['obv'] = obv.on_balance_volume()
        
        # Stochastic
        stoch = StochasticOscillator(high=df['high'], low=df['low'], close=df['close'], window=14)
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # RSM (custom)
        max_macd = df['macd_diff'].abs().max()
        normalized_macd = df['macd_diff'] / max_macd if max_macd > 0 else 0
        df['rsm'] = ((df['rsi'] / 100) + normalized_macd + (df['stoch_k'] / 100)) / 3
        
        # Target
        df['price_change'] = df['close'].pct_change()
        df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
        
        df = df.dropna()
        return df
        
    except Exception as e:
        st.error(f"Error calculating indicators: {e}")
        return None


def prepare_features(df):
    """Prepare feature matrix"""
    if df is None or len(df) == 0:
        return None, None
    
    feature_cols = [
        'rsi', 'macd', 'macd_signal', 'macd_diff',
        'ema_fast', 'ema_slow', 'ema_cross',
        'sma_5', 'sma_20', 'sma_50',
        'bb_high', 'bb_mid', 'bb_low', 'bb_width',
        'atr', 'obv', 'stoch_k', 'stoch_d', 'rsm',
        'price_change'
    ]
    
    available_cols = [col for col in feature_cols if col in df.columns]
    X = df[available_cols].copy()
    y = df['target'].copy() if 'target' in df.columns else None
    
    return X, y


def train_model(symbol, X, y):
    """Train XGBoost model"""
    if X is None or y is None or len(X) < 100:
        return None
    
    try:
        # Use last 300 candles
        if len(X) > 300:
            X = X.iloc[-300:]
            y = y.iloc[-300:]
        
        # Scale features
        if symbol not in st.session_state.scalers:
            st.session_state.scalers[symbol] = StandardScaler()
        
        X_scaled = st.session_state.scalers[symbol].fit_transform(X)
        
        # Train model
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        model = xgb.XGBClassifier(
            max_depth=5,
            learning_rate=0.1,
            n_estimators=100,
            objective='binary:logistic',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        return model, train_score, test_score
        
    except Exception as e:
        st.error(f"Error training model: {e}")
        return None


def predict_next_candle(symbol):
    """Generate prediction for next candle"""
    with st.spinner(f"🔄 Fetching data for {symbol}..."):
        df = fetch_data(symbol)
        
        if df is None or len(df) < 50:
            st.error(f"❌ Insufficient data for {symbol}")
            return None
    
    with st.spinner("📊 Calculating technical indicators..."):
        df_indicators = calculate_indicators(df)
        
        if df_indicators is None:
            st.error("❌ Failed to calculate indicators")
            return None
    
    with st.spinner("🤖 Training prediction model..."):
        X, y = prepare_features(df_indicators)
        
        if X is None or y is None:
            st.error("❌ Failed to prepare features")
            return None
        
        # Train model
        result = train_model(symbol, X, y)
        if result is None:
            st.error("❌ Failed to train model")
            return None
        
        model, train_score, test_score = result
        st.session_state.models[symbol] = model
    
    with st.spinner("🎯 Making prediction..."):
        # Get latest features
        latest_features = X.iloc[-1:].copy()
        latest_features_scaled = st.session_state.scalers[symbol].transform(latest_features)
        
        # Predict
        prediction = model.predict(latest_features_scaled)[0]
        confidence = model.predict_proba(latest_features_scaled)[0]
        confidence_pct = max(confidence) * 100
        
        # Get indicator values
        latest = df_indicators.iloc[-1]
        
        result = {
            'symbol': symbol,
            'prediction': 'UP 🔼' if prediction == 1 else 'DOWN 🔽',
            'prediction_class': 'UP' if prediction == 1 else 'DOWN',
            'confidence': confidence_pct,
            'rsi': latest['rsi'],
            'macd': latest['macd'],
            'ema_cross': latest['ema_fast'] > latest['ema_slow'],
            'stoch_k': latest['stoch_k'],
            'atr': latest['atr'],
            'rsm': latest['rsm'],
            'close': latest['close'],
            'timestamp': datetime.now(),
            'train_score': train_score,
            'test_score': test_score
        }
        
        # Save to history
        st.session_state.predictions_history.insert(0, result)
        if len(st.session_state.predictions_history) > 50:
            st.session_state.predictions_history = st.session_state.predictions_history[:50]
        
        return result


# Streamlit UI
st.set_page_config(page_title="Trading Signal Bot", page_icon="📈", layout="wide")

st.title("🤖 Live Trading Signal Bot")
st.markdown("### Click the button to predict the next 1-minute candle direction!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    selected_pair = st.selectbox(
        "Select Trading Pair:",
        list(SYMBOL_MAP.keys()),
        index=0
    )
    
    st.markdown("---")
    st.markdown("**📊 How it works:**")
    st.markdown("""
    1. Select a trading pair
    2. Click 'Predict Next Candle'
    3. Bot fetches live data
    4. Calculates 20+ indicators
    5. Trains XGBoost model
    6. Predicts UP or DOWN
    """)
    
    st.markdown("---")
    st.markdown("⚠️ **Disclaimer:** Educational use only")

# Main content
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    if st.button("🎯 Predict Next Candle", type="primary", use_container_width=True):
        prediction = predict_next_candle(selected_pair)
        
        if prediction:
            st.success("✅ Prediction Complete!")
            
            # Display result
            if prediction['prediction_class'] == 'UP':
                st.markdown(f"## 🟢 Next Candle: **{prediction['prediction']}**")
                st.markdown(f"### Confidence: **{prediction['confidence']:.1f}%**")
            else:
                st.markdown(f"## 🔴 Next Candle: **{prediction['prediction']}**")
                st.markdown(f"### Confidence: **{prediction['confidence']:.1f}%**")
            
            # Metrics
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Current Price", f"{prediction['close']:.5f}")
            with col_b:
                st.metric("RSI", f"{prediction['rsi']:.2f}")
            with col_c:
                st.metric("MACD", f"{prediction['macd']:.6f}")
            
            # More indicators
            st.markdown("#### 📊 Technical Indicators")
            col_x, col_y, col_z = st.columns(3)
            with col_x:
                st.write(f"**Stochastic K:** {prediction['stoch_k']:.2f}")
                st.write(f"**ATR:** {prediction['atr']:.6f}")
            with col_y:
                st.write(f"**RSM:** {prediction['rsm']:.4f}")
                st.write(f"**EMA Cross:** {'✅ Bullish' if prediction['ema_cross'] else '❌ Bearish'}")
            with col_z:
                st.write(f"**Train Score:** {prediction['train_score']:.2%}")
                st.write(f"**Test Score:** {prediction['test_score']:.2%}")
            
            st.markdown(f"*Timestamp: {prediction['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}*")

# Prediction history
if st.session_state.predictions_history:
    st.markdown("---")
    st.markdown("### 📜 Recent Predictions")
    
    history_df = pd.DataFrame(st.session_state.predictions_history)
    display_cols = ['timestamp', 'symbol', 'prediction', 'confidence', 'close', 'rsi', 'macd']
    
    if not history_df.empty:
        st.dataframe(
            history_df[display_cols].head(10),
            use_container_width=True,
            hide_index=True
        )
