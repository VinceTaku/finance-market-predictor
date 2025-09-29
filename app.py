import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Financial Market Prediction", page_icon="📈", layout="wide")

# -----------------------------
# Helpers: feature engineering
# -----------------------------
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.clip(lower=0)).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / (loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series]:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Return_1d"] = out["Close"].pct_change()
    out["SMA_5"] = out["Close"].rolling(5).mean()
    out["SMA_20"] = out["Close"].rolling(20).mean()
    out["SMA_ratio_5_20"] = out["SMA_5"] / out["SMA_20"]
    out["Vol_SMA_10"] = out["Volume"].rolling(10).mean()
    out["RSI_14"] = compute_rsi(out["Close"], 14)
    macd, macd_sig = compute_macd(out["Close"])
    out["MACD"] = macd
    out["MACD_Signal"] = macd_sig
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    # Target: next-day up(1)/down(0)
    out["Target"] = (out["Close"].shift(-1) > out["Close"]).astype(int)
    out = out.dropna()
    return out

# -----------------------------
# Data loader
# -----------------------------
@st.cache_data(show_spinner=False)
def load_prices(ticker: str, period_years: int) -> pd.DataFrame:
    end = datetime.utcnow().date()
    start = end - timedelta(days=365 * period_years + 30)

    data = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        progress=False
    )
    if data.empty:
        raise ValueError("No data returned. Check the ticker symbol.")

    # 🔹 FIX: handle MultiIndex (e.g. ('Close','AAPL'))
    if isinstance(data.columns, pd.MultiIndex):
        data = data.xs(ticker, axis=1, level=1)

    data = data[["Open", "High", "Low", "Close", "Volume"]]
    data.index = pd.to_datetime(data.index)
    return data
# -----------------------------
# Model builder
# -----------------------------
def build_model(model_name: str) -> Pipeline:
    if model_name == "LogisticRegression":
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200, n_jobs=None))
        ])
    elif model_name == "RandomForest":
        pipe = Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42))
        ])
    else:
        raise ValueError("Unsupported model")
    return pipe

def split_train_test(df: pd.DataFrame, test_size: float = 0.2):
    n = len(df)
    n_test = max(50, int(n * test_size))  # ensure reasonable test window
    train = df.iloc[:-n_test]
    test = df.iloc[-n_test:]
    return train, test

# -----------------------------
# UI
# -----------------------------
st.title("📈 Financial Market Prediction (Demo)")
st.caption("Prototype — not financial advice.")

with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.text_input("Ticker (e.g., AAPL, TSLA, MSFT, META, GOOGL, AMZN)", "AAPL").strip().upper()
    years = st.slider("Years of history", 2, 10, 5)
    model_name = st.selectbox("Model", ["LogisticRegression", "RandomForest"], index=1)
    predict_horizon = st.radio("Predict:", ["Next day direction (Up/Down)"], index=0)
    run_btn = st.button("Train & Predict")

# Price chart
col_price, col_stats = st.columns([2,1], vertical_alignment="top")

try:
    prices = load_prices(ticker, years)
    col_price.subheader(f"Price ({ticker})")
    col_price.line_chart(prices[["Close"]], height=350, use_container_width=True)
    col_stats.metric(label="Latest Close", value=f"${prices['Close'].iloc[-1]:.2f}")
    col_stats.metric(label="Records", value=f"{len(prices):,}")
except Exception as e:
    st.error(f"Failed to load data for {ticker}: {e}")
    st.stop()

features_df = make_features(prices)

if run_btn:
    if len(features_df) < 200:
        st.warning("Not enough data after feature engineering. Try increasing the years of history.")
        st.stop()

    train_df, test_df = split_train_test(features_df, test_size=0.2)
    X_train = train_df.drop(columns=["Target"])
    y_train = train_df["Target"].astype(int)
    X_test = test_df.drop(columns=["Target"])
    y_test = test_df["Target"].astype(int)

    model = build_model(model_name)
    model.fit(X_train, y_train)

    # Backtest on test set
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    up_rate = y_pred.mean()

    # Next-day prediction (using last available row of features)
    last_features = features_df.drop(columns=["Target"]).iloc[[-1]]
    next_pred = model.predict(last_features)[0]
    next_proba = None
    if hasattr(model.named_steps.get("clf", model), "predict_proba"):
        clf = model.named_steps.get("clf", model)
        try:
            next_proba = clf.predict_proba(
                model[:-1].transform(last_features) if isinstance(model, Pipeline) and "scaler" in model.named_steps else last_features
            )[0, int(next_pred)]
        except Exception:
            next_proba = None

    st.success(f"Model trained on **{len(train_df):,}** samples; tested on **{len(test_df):,}** samples.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Test Accuracy", f"{acc*100:.1f}%")
    col2.metric("Predicted 'Up' Ratio (test)", f"{up_rate*100:.1f}%")
    col3.metric("Next-Day Prediction", "📈 UP" if next_pred==1 else "📉 DOWN")

    if next_proba is not None:
        st.caption(f"Confidence (class probability): {next_proba:.2f}")

    st.subheader("Confusion Matrix (Test)")
    st.write(pd.DataFrame(cm, index=["Actual Down(0)", "Actual Up(1)"], columns=["Pred Down(0)", "Pred Up(1)"]))

    st.subheader("Recent Predictions vs Actual (last 60 days of test)")
    tail = min(60, len(test_df))
    show = test_df.iloc[-tail:].copy()
    show["Pred_Up"] = y_pred[-tail:]
    show["Actual_Up"] = y_test.iloc[-tail:]
    show_display = show[["Close", "Pred_Up", "Actual_Up"]].copy()
    st.line_chart(show_display[["Close"]], height=250, use_container_width=True)
    st.area_chart(show_display[["Pred_Up", "Actual_Up"]], height=250, use_container_width=True)

st.markdown("""
---
**Disclaimer:** This app is for testing only and does not constitute financial advice. Markets are volatile and inherently unpredictable.
""")
