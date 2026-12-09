import numpy as np
import pandas as pd

REQUIRED = ["timestamp", "open", "high", "low", "close", "volume"]

def prepare_indicators(frame: pd.DataFrame, adx_min: float = 20.0, volume_mult: float = 1.2) -> pd.DataFrame:
    """Calculate indicators and closed-candle CE/PE signals from 5-minute OHLCV data."""
    df = frame.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    # Session VWAP: reset at each calendar date.
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]
    session = df["timestamp"].dt.date
    df["vwap"] = pv.groupby(session).cumsum() / df["volume"].groupby(session).cumsum().replace(0, np.nan)

    # Wilder-style RSI approximation using exponentially smoothed gains/losses.
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100

    # ADX using directional movement and true range.
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    df["previous_3_high"] = df["high"].shift(1).rolling(3).max()
    df["previous_3_low"] = df["low"].shift(1).rolling(3).min()
    df["avg_volume20"] = df["volume"].shift(1).rolling(20).mean()

    volume_ok = df["volume"] > volume_mult * df["avg_volume20"]
    common = df["adx"] >= adx_min

    bullish = (
        common
        & (df["close"] > df["vwap"])
        & (df["ema20"] > df["ema50"])
        & df["rsi"].between(55, 70)
        & (df["close"] > df["previous_3_high"])
        & volume_ok
    )
    bearish = (
        common
        & (df["close"] < df["vwap"])
        & (df["ema20"] < df["ema50"])
        & df["rsi"].between(30, 45)
        & (df["close"] < df["previous_3_low"])
        & volume_ok
    )

    df["signal"] = "NO TRADE"
    df.loc[bullish, "signal"] = "BUY CE"
    df.loc[bearish, "signal"] = "BUY PE"
    df["reason"] = "Conditions not aligned"
    df.loc[bullish, "reason"] = "Above VWAP; EMA20>EMA50; RSI 55–70; ADX confirmed; 3-candle breakout; volume confirmed"
    df.loc[bearish, "reason"] = "Below VWAP; EMA20<EMA50; RSI 30–45; ADX confirmed; 3-candle breakdown; volume confirmed"

    # Suppress repeated consecutive same-direction signals.
    prior = df["signal"].shift(1)
    repeated = (df["signal"] == prior) & df["signal"].isin(["BUY CE", "BUY PE"])
    df.loc[repeated, "signal"] = "NO TRADE"
    df.loc[repeated, "reason"] = "Repeated signal suppressed; wait for a fresh setup"
    return df

def latest_signal(df: pd.DataFrame) -> dict:
    row = df.iloc[-1]
    return {
        "timestamp": str(row["timestamp"]),
        "signal": str(row["signal"]),
        "close": float(row["close"]),
        "rsi": float(row["rsi"]) if pd.notna(row["rsi"]) else float("nan"),
        "adx": float(row["adx"]) if pd.notna(row["adx"]) else float("nan"),
        "reason": str(row["reason"])
    }

def signal_history(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["signal"].isin(["BUY CE", "BUY PE"])].copy()
