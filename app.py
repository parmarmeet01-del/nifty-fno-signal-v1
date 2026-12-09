import os
import streamlit as st
import pandas as pd
from strategy import prepare_indicators, latest_signal, signal_history
from notifications import send_telegram

st.set_page_config(page_title="Nifty F&O Signal Desk", page_icon="📈", layout="wide")
st.title("Nifty F&O Signal Desk — Version 1.0")
st.caption("5-minute Nifty spot signal engine • Signal-only • Not connected to a broker")

st.warning(
    "This version analyses Nifty underlying candles and produces directional CE/PE signals. "
    "It does NOT fetch live prices, select an option contract, calculate an executable option premium, "
    "or place orders. Use sample/uploaded data for testing until a broker/data feed is configured."
)

with st.sidebar:
    st.header("Settings")
    st.write("Strategy parameters (initial test values)")
    adx_min = st.number_input("Minimum ADX", min_value=5.0, max_value=50.0, value=20.0, step=1.0)
    volume_mult = st.number_input("Volume multiplier", min_value=0.5, max_value=5.0, value=1.2, step=0.1)
    st.divider()
    st.subheader("Telegram alerts")
    tg_token = st.text_input("Bot token", type="password", help="Create a bot with Telegram's BotFather. Do not share this token.")
    tg_chat = st.text_input("Chat ID")
    send_alert = st.button("Send latest signal to Telegram", use_container_width=True)

st.subheader("1. Load 5-minute Nifty candles")
uploaded = st.file_uploader("Upload CSV", type=["csv"])
use_demo = st.checkbox("Use illustrative demo data", value=uploaded is None)

def demo_data():
    # Synthetic data for UI/logic testing only. Not historical or live market data.
    rng = np.random.default_rng(19)
    n = 240
    timestamps = pd.date_range("2026-01-05 09:15", periods=n, freq="5min")
    returns = rng.normal(0.00015, 0.0012, n)
    close = 26000 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    spread = rng.uniform(5, 22, n)
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.integers(5000, 18000, n)
    return pd.DataFrame({"timestamp": timestamps, "open": open_, "high": high, "low": low, "close": close, "volume": volume})

raw = None
source_label = ""
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        source_label = f"Uploaded file: {uploaded.name}"
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
elif use_demo:
    raw = demo_data()
    source_label = "Synthetic demo data — not live or historical market data"

if raw is not None:
    raw.columns = [c.strip().lower() for c in raw.columns]
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(raw.columns)
    if missing:
        st.error("CSV is missing required columns: " + ", ".join(sorted(missing)))
        st.stop()

    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=list(required)).sort_values("timestamp").drop_duplicates("timestamp")
    if len(raw) < 60:
        st.error("Upload at least 60 valid 5-minute candles to calculate indicators reliably.")
        st.stop()

    data = prepare_indicators(raw, adx_min=adx_min, volume_mult=volume_mult)
    latest = latest_signal(data)
    st.caption(source_label)

    a, b, c, d = st.columns(4)
    a.metric("Nifty close", f"{data.iloc[-1]['close']:,.2f}")
    b.metric("RSI (14)", f"{data.iloc[-1]['rsi']:.1f}" if pd.notna(data.iloc[-1]["rsi"]) else "—")
    c.metric("ADX (14)", f"{data.iloc[-1]['adx']:.1f}" if pd.notna(data.iloc[-1]["adx"]) else "—")
    d.metric("VWAP", f"{data.iloc[-1]['vwap']:,.2f}" if pd.notna(data.iloc[-1]["vwap"]) else "—")

    st.subheader("2. Latest signal")
    signal = latest["signal"]
    if signal == "BUY CE":
        st.success("BUY CE — bullish underlying setup")
    elif signal == "BUY PE":
        st.error("BUY PE — bearish underlying setup")
    else:
        st.info("NO TRADE — conditions are not aligned")

    st.write(f"**Candle time:** {latest['timestamp']}")
    st.write(f"**Reason:** {latest['reason']}")
    st.write("**Important:** This is a directional signal on Nifty spot, not an option buy price or order instruction.")

    if send_alert:
        if not tg_token or not tg_chat:
            st.error("Enter both Telegram bot token and chat ID.")
        else:
            message = (
                f"NIFTY SIGNAL: {signal}\n"
                f"Time: {latest['timestamp']}\n"
                f"Nifty close: {latest['close']:.2f}\n"
                f"RSI: {latest['rsi']:.1f} | ADX: {latest['adx']:.1f}\n"
                f"Reason: {latest['reason']}\n"
                "Signal-only; verify market data and option contract before any trade."
            )
            ok, detail = send_telegram(tg_token, tg_chat, message)
            if ok:
                st.success("Telegram message sent.")
            else:
                st.error(f"Telegram error: {detail}")

    st.subheader("3. Recent signals")
    history = signal_history(data).tail(20).copy()
    if history.empty:
        st.write("No CE/PE signals in the displayed history.")
    else:
        st.dataframe(history[["timestamp", "signal", "close", "rsi", "adx", "reason"]], use_container_width=True)

    st.subheader("4. Price and indicators")
    chart = data.set_index("timestamp")[["close", "ema20", "ema50", "vwap"]].tail(150)
    st.line_chart(chart)

    st.subheader("5. CSV format")
    st.code("timestamp,open,high,low,close,volume\n2026-12-09 09:15:00,26000,26020,25990,26010,12000")
else:
    st.info("Upload a CSV file containing 5-minute Nifty candles, or select illustrative demo data.")
