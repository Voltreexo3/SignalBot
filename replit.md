# Live Trading Signal Bot

## Project Overview
A beautiful web application with a button-based interface that predicts 1-minute candle direction (UP 🔼 or DOWN 🔽) for forex and crypto pairs using XGBoost machine learning.

## Current State
**Status**: ✅ Fully functional web app running

**Web Interface Features:**
- Click-to-predict button interface
- Real-time data fetching on demand
- 6 trading pairs available (EUR/USD, GBP/USD, USD/JPY, AUD/USD, Gold, Bitcoin)
- Visual prediction display with confidence scores
- Technical indicators dashboard
- Prediction history tracking

## Recent Changes
**October 28, 2025** - Created button-based web interface
- Built Streamlit web app with intuitive UI
- On-demand predictions with single button click
- Real-time data fetching when user requests
- Interactive pair selection dropdown
- Visual prediction display (green for UP, red for DOWN)
- Technical indicators dashboard
- Prediction history tracking
- Model performance metrics display
- Deployed on port 5000 for easy access

**Previous Console Bot (moved to src/):**
- Original async multi-pair monitoring bot
- Available in `src/trading_bot.py` for advanced users
- Continuous monitoring with auto-reconnection
- CSV signal logging

## Architecture

### Core Components

1. **trading_bot.py** - Main bot application
   - `TradingSignalBot` class handles all bot operations
   - Async monitoring for concurrent multi-pair processing
   - Real-time data fetching from yfinance
   - Technical indicator calculation engine
   - XGBoost model training and prediction
   - Signal generation and logging

2. **config.py** - Configuration file
   - Trading pairs selection
   - Model parameters (rolling window, retrain interval)
   - XGBoost hyperparameters
   - Technical indicator settings
   - Update intervals and thresholds

3. **requirements.txt** - Python dependencies
   - yfinance (market data)
   - pandas, numpy (data processing)
   - ta (technical analysis)
   - xgboost, scikit-learn (machine learning)

### Data Flow
1. Fetch 1-minute OHLCV candles from yfinance
2. Calculate 20+ technical indicators
3. Prepare feature matrix for ML model
4. Train/update XGBoost model on rolling window (last 300 candles)
5. Predict next candle direction with confidence score
6. Display and log signals

### Technical Indicators
- **Trend**: MACD, EMA (8, 21), SMA (5, 20, 50)
- **Momentum**: RSI (14), Stochastic Oscillator, RSM (custom)
- **Volatility**: Bollinger Bands (20, 2), ATR (14)
- **Volume**: OBV (On-Balance Volume)

## Features Implemented
✅ Real-time data streaming for multiple pairs
✅ Automatic new candle detection
✅ 20+ technical indicators
✅ XGBoost machine learning predictions
✅ Multi-pair concurrent processing (asyncio)
✅ Auto-reconnection on failure
✅ Signal logging to CSV
✅ Performance statistics every 50 signals
✅ Confidence scoring for predictions
✅ Rolling window model retraining

## How to Use

### Running the Bot
The bot is already running via the workflow. You can:
1. View live signals in the console output
2. Check `signals_log.csv` for historical predictions
3. Modify `config.py` to customize settings

### Customization

**Change Trading Pairs** - Edit `config.py`:
```python
TRADING_PAIRS = ["EURUSD", "BTCUSD", ...]
```

**Adjust Model Settings** - Edit `config.py`:
```python
ROLLING_WINDOW_SIZE = 300  # Training data size
RETRAIN_INTERVAL = 10      # Retrain every N candles
UPDATE_INTERVAL = 5         # Check for new candles every N seconds
```

**Tune XGBoost Parameters** - Edit `config.py`:
```python
XGBOOST_PARAMS = {
    'max_depth': 5,
    'learning_rate': 0.1,
    'n_estimators': 100,
    ...
}
```

### Signal Format
```
==================================================
Pair: EURUSD
Timeframe: 1-Minute
Next Candle: UP 🔼
Confidence: 78.5%
RSI: 54.23 | MACD: 0.002100 | EMA8>EMA21: True
Stoch: 65.45 | ATR: 0.000120 | RSM: 0.6234
Current Price: 1.08450
Time: 2025-10-28 14:32:15
==================================================
```

## Signal Log
All predictions are saved to `signals_log.csv` with:
- Timestamp
- Symbol
- Prediction (UP/DOWN)
- Confidence percentage
- All indicator values
- Current price

Use this for:
- Backtesting analysis
- Accuracy tracking
- Strategy optimization
- Performance evaluation

## Future Enhancements
- [ ] Streamlit dashboard with live charts
- [ ] Telegram/Discord notifications
- [ ] Backtesting module
- [ ] Feature importance visualization
- [ ] Adaptive retraining based on accuracy
- [ ] Risk management integration
- [ ] Multiple timeframe analysis

## Technical Stack
- **Language**: Python 3.11
- **Data Source**: yfinance (Yahoo Finance API)
- **ML Framework**: XGBoost
- **TA Library**: ta-lib (Python wrapper)
- **Async**: asyncio for concurrent monitoring
- **Data Processing**: pandas, numpy

## Project Structure
```
.
├── trading_bot.py       # Main bot application
├── config.py            # Configuration settings
├── requirements.txt     # Python dependencies
├── README.md            # Setup and usage guide
├── signals_log.csv      # Signal history (generated at runtime)
└── .gitignore          # Git ignore rules
```

## Important Notes
⚠️ **Trading Disclaimer**: This bot is for educational purposes only. Past performance does not guarantee future results. Never trade with money you cannot afford to lose.

## Performance
- Processes 6 pairs concurrently
- Updates every 5 seconds
- Model training: ~100-300 candles
- Prediction latency: <1 second per pair
- Memory efficient with rolling windows

## Maintenance
- Models automatically retrain every 10 candles
- Connection auto-recovers on failure (up to 5 attempts)
- No manual intervention required for normal operation
