# 🤖 Live Trading Signal Bot

A beautiful web app that predicts the next 1-minute candle direction (UP 🔼 or DOWN 🔽) for forex and crypto pairs using XGBoost machine learning. Just click a button to get instant predictions!

## ✨ Features

- **Real-time Data Streaming**: Connects to TradingView for live 1-minute OHLC candles
- **Multi-Pair Support**: Monitor multiple trading pairs simultaneously (EURUSD, GBPUSD, USDJPY, XAUUSD, BTCUSD, etc.)
- **Advanced Technical Indicators**:
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - EMA (Exponential Moving Averages - 8, 21)
  - SMA (Simple Moving Averages - 5, 20, 50)
  - Bollinger Bands
  - ATR (Average True Range)
  - OBV (On-Balance Volume)
  - Stochastic Oscillator
  - RSM (Relative Strength Momentum - custom indicator)
- **Machine Learning**: XGBoost classifier with rolling window training
- **Auto-Reconnection**: Automatically reconnects if connection drops
- **Signal Logging**: All signals saved to CSV for analysis
- **Performance Stats**: Summary statistics every 50 signals
- **Confidence Scoring**: Each prediction includes confidence percentage

## 📋 Requirements

- Python 3.11+
- TradingView account (free account works)
- Internet connection for live data streaming

## 🚀 Quick Start

### 1. Open the Web App

Click the **Preview** tab in Replit to open the web interface.

### 2. Select a Trading Pair

Choose from the dropdown:
- EUR/USD
- GBP/USD
- USD/JPY
- AUD/USD
- Gold (XAU/USD)
- Bitcoin (BTC/USD)

### 3. Click "Predict Next Candle"

The bot will:
1. Fetch live 1-minute candle data
2. Calculate 20+ technical indicators
3. Train XGBoost model on latest data
4. Show prediction (UP or DOWN) with confidence score
5. Display all technical indicator values
6. Save to prediction history

## 📊 Understanding the Output

```
==================================================
Pair: EUR/USD
Timeframe: 1-Minute
Next Candle: UP 🔼
Confidence: 78.5%
RSI: 54.23 | MACD: 0.002100 | EMA8>EMA21: True
Stoch: 65.45 | ATR: 0.000120 | RSM: 0.6234
Current Price: 1.08450
Time: 2025-10-28 14:32:15
==================================================
```

**Fields Explained**:
- **Next Candle**: Prediction for the next 1-minute candle direction
- **Confidence**: Model's confidence level (0-100%)
- **RSI**: Current RSI value (overbought >70, oversold <30)
- **MACD**: MACD line value
- **EMA8>EMA21**: Whether fast EMA is above slow EMA (bullish signal)
- **Stoch**: Stochastic oscillator value
- **ATR**: Average True Range (volatility measure)
- **RSM**: Custom Relative Strength Momentum indicator

## ⚙️ Configuration Options

Edit `config.py` to customize:

### Trading Pairs
```python
TRADING_PAIRS = ["EURUSD", "GBPUSD", ...]
```

### Model Parameters
```python
ROLLING_WINDOW_SIZE = 300  # Candles for training
MIN_CANDLES_FOR_TRAINING = 100
RETRAIN_INTERVAL = 10  # Retrain every N candles
```

### XGBoost Settings
```python
XGBOOST_PARAMS = {
    'max_depth': 5,
    'learning_rate': 0.1,
    'n_estimators': 100,
    ...
}
```

### Update Frequency
```python
UPDATE_INTERVAL = 5  # Check for new candles every 5 seconds
```

## 📈 How It Works

1. **Data Collection**: Fetches live 1-minute candles from TradingView using `tvdatafeed`
2. **Indicator Calculation**: Computes 20+ technical indicators for each candle
3. **Model Training**: Trains XGBoost on rolling window of last 300 candles
4. **Prediction**: Uses trained model to predict next candle direction
5. **Signal Generation**: Outputs prediction with confidence and key metrics
6. **Logging**: Saves all signals to CSV for analysis

## 📁 Signal Log

All signals are saved to `signals_log.csv` with columns:
- timestamp
- symbol
- prediction
- confidence
- rsi, macd, ema_cross, stoch_k, atr, rsm
- price

You can analyze this file to:
- Track prediction accuracy
- Identify best-performing pairs
- Optimize confidence thresholds
- Backtest strategies

## 🔧 Troubleshooting

### "No data received" Error
- Check internet connection
- Verify symbol name is correct
- Some symbols may need different exchange (configured in code)

### Connection Drops
- Bot automatically attempts reconnection up to 5 times
- Reconnect delay: 10 seconds (configurable)

### Low Accuracy
- Increase `ROLLING_WINDOW_SIZE` for more training data
- Adjust `MIN_CANDLES_FOR_TRAINING` threshold
- Tune `XGBOOST_PARAMS` for better performance
- Use higher confidence threshold to filter weak signals

## 🎯 Trading Disclaimer

⚠️ **IMPORTANT**: This bot is for educational and research purposes only. 

- Past performance does not guarantee future results
- Trading forex, commodities, and cryptocurrencies carries substantial risk
- Never trade with money you cannot afford to lose
- Always test strategies thoroughly before using real money
- The developers are not responsible for any trading losses

## 🛠️ Future Enhancements

- [ ] Streamlit dashboard with live charts
- [ ] Telegram/Discord notifications
- [ ] Backtesting module with historical data
- [ ] Feature importance visualization
- [ ] Adaptive model retraining based on accuracy
- [ ] Multiple timeframe analysis
- [ ] Risk management integration

## 📝 Technical Details

**Libraries Used**:
- `tvdatafeed`: TradingView data access
- `pandas`: Data manipulation
- `numpy`: Numerical computing
- `ta`: Technical analysis indicators
- `xgboost`: Gradient boosting ML model
- `scikit-learn`: ML utilities and preprocessing
- `asyncio`: Asynchronous multi-pair monitoring

**Model Architecture**:
- Algorithm: XGBoost Classifier
- Features: 20+ technical indicators
- Target: Binary (UP/DOWN)
- Training: Rolling window (last 300 candles)
- Update: Retrains every 10 new candles

## 📞 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review `config.py` settings
3. Check `signals_log.csv` for patterns
4. Ensure all dependencies are installed

## 📜 License

This project is provided as-is for educational purposes.

---

**Happy Trading! 📈🚀**

*Remember: Trade responsibly and never risk more than you can afford to lose.*
