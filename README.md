# 📈 Financial Market Prediction (Streamlit Demo)

An prototype testing, end-to-end app that fetches stock prices, engineers technical features (SMA, RSI, MACD), trains a simple ML model (Logistic Regression or Random Forest) to predict the **next-day direction (Up/Down)**, and visualizes results — all in a Streamlit UI.

> **Not financial advice.** For learning and showcasing only.

## 🚀 Quickstart (VS Code)

### 1) Clone or download
If you downloaded the ZIP, extract it. Or clone from your repo:
```bash
git clone https://github.com/yourname/finance-predictor-streamlit.git
cd finance-predictor-streamlit
```

### 2) Create & activate a virtual env
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) Install deps
```bash
pip install -r requirements.txt
```

### 4) Run locally
```bash
streamlit run app.py
```
Open the local URL that appears, e.g. http://localhost:8501

---

## 🌍 Free Deployment (Streamlit Cloud)

1. Push this folder to a **public GitHub repo**.
2. Go to https://share.streamlit.io/ (Streamlit Cloud), sign in with GitHub.
3. **New app** → pick your repo → main file: `app.py` → Deploy.
4. You’ll get a **public URL** you can put on your CV/LinkedIn.

*Alternative:* Use **Hugging Face Spaces** → create Space → select **Streamlit** → upload these files → it gives you a public URL.

---

## 🧠 How it works

- **Data**: `yfinance` downloads adjusted OHLCV data for a chosen ticker.
- **Features**: Moving averages (5/20), RSI(14), MACD, volume average, daily returns.
- **Target**: Next day close > today close → Up (1) else Down (0).
- **Model**: Logistic Regression (scaled) or Random Forest — trained on the fly per ticker.
- **Split**: Chronological 80/20 split with a minimum 50-day test window.
- **UI**: Streamlit dashboard showing price chart, accuracy, confusion matrix, and recent predictions.

---

## ⚠️ Notes & Limits
- This is a simple prototype model. Real markets require far more features and risk controls.
- Not all tickers have ample history; increase the "years" slider if needed.
- No API keys needed. `yfinance` scrapes Yahoo Finance data.
