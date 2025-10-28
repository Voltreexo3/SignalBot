# Trading Bot Configuration File

# Trading Pairs to Monitor
TRADING_PAIRS = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "AUDUSD",
    "XAUUSD",
    "BTCUSD"
]

# TradingView Settings
EXCHANGE = "FX_IDC"  # Default exchange for forex pairs
TIMEFRAME = "1"  # 1-minute candles

# Model Settings
ROLLING_WINDOW_SIZE = 300  # Number of candles for model training
MIN_CANDLES_FOR_TRAINING = 100  # Minimum candles before making predictions
RETRAIN_INTERVAL = 10  # Retrain model every N new candles

# XGBoost Model Parameters
XGBOOST_PARAMS = {
    'max_depth': 5,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'objective': 'binary:logistic',
    'random_state': 42,
    'n_jobs': -1
}

# Technical Indicator Parameters
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
EMA_FAST = 8
EMA_SLOW = 21
SMA_PERIODS = [5, 20, 50]
BB_PERIOD = 20
BB_STD = 2
ATR_PERIOD = 14
STOCH_PERIOD = 14

# Signal Settings
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence to show signal
LOG_FILE = "signals_log.csv"
UPDATE_INTERVAL = 5  # Check for new candles every N seconds

# Optional: Telegram/Discord Settings (for future use)
TELEGRAM_ENABLED = False
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

DISCORD_ENABLED = False
DISCORD_WEBHOOK_URL = ""

# Auto-reconnect Settings
MAX_RECONNECT_ATTEMPTS = 5
RECONNECT_DELAY = 10  # seconds

# Statistics Settings
STATS_INTERVAL = 50  # Show summary stats every N signals
