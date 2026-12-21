# 🏭 Paper Trader — Multi-Agent Trading Desk

> **Fictional paper trading platform** with an intelligent agent factory architecture. Scans stocks, crypto, commodities & ETFs worldwide — no real money involved.

<p align="center">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Plotly-239120?style=for-the-badge&logo=plotly&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<p align="center">
  <strong>🔍 Scan → 🧠 Analyze → ⚖️ Risk-Check → 🤖 Execute → 📈 Track</strong>
</p>

<p align="center">
  <a href="https://paper-trader-nbfcgv6ehswpfjhbzhejuq.streamlit.app/"><img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Streamlit_Cloud-FF4B4B?style=for-the-badge" /></a>
</p>

---

## 🤖 Auto-Pilot — Fully Autonomous Paper Trading

The **Auto-Pilot** tab lets the agents run the whole desk by themselves:

```
📡 Scan universe → 🔎 Score charts & patterns → ⚖️ Risk Manager validates
      → 🟢 Trader opens LONG/SHORT paper trades (with SL + TP)
      → 🔴 Trader auto-closes on STOP LOSS / TAKE PROFIT
      → 📈 Portfolio Manager logs equity, daily & monthly returns
```

- **Auto-run**: runs automatically when due (configurable interval: 15 min → 24 h)
- **Risk-based sizing**: risk % of equity per trade, max % per position, max open positions
- **Automatic exits**: every cycle checks open positions against stop-loss & take-profit and closes them with a logged reason
- **Short selling**: optional SHORT trades on strong SELL signals
- **Full audit trail**: `closed_trades.csv` (entry, exit, reason, P&L) + `equity_history.csv` snapshots
- **Performance tracking**: equity curve, daily P&L, monthly returns, win rate, profit factor, best/worst trade, performance by asset class

> ⚠️ Streamlit Cloud has an ephemeral filesystem — data may reset when the app sleeps/redeploys.

---

## 🏗️ Agent Architecture

```
  ┌─────────────┐     ┌──────────────┐     ┌──────────────┐
  │  📡 Market   │────▶│  🔎 Technical │────▶│  📊 Fundamental│
  │  Scanner     │     │  Analyst     │     │  Analyst      │
  └─────────────┘     └──────────────┘     └──────────────┘
                                          │
                                  ┌───────▼───────┐
                                  │ ⚖️ Risk       │
                                  │ Manager       │
                                  └───────┬───────┘
                                          │
                              ┌───────────▼───────┐     ┌──────────────┐
                              │ 🤖 Trader         │────▶│ 📈 Portfolio  │
                              │ Agent             │     │ Manager       │
                              └───────────────────┘     └──────────────┘
```

| Agent | Emoji | What It Does |
|---|:---:|---|
| **MarketScanner** | 📡 | Scans stocks, crypto, commodities & ETFs across all global markets |
| **TechnicalAnalyst** | 🔎 | RSI, MACD, Moving Averages, Bollinger Bands, candlestick patterns, volume spikes |
| **Fundamental Analyst** | 📊 | Trend detection — uptrend / downtrend / consolidation classification |
| **RiskManager** | ⚖️ | Validates every trade: SL/TP via ATR, 1.5R+ reward ratio, position sizing, confidence scoring |
| **TraderAgent** | 🤖 | Executes paper LONG/SHORT trades with entry/exit rules & fictional capital |
| **PortfolioManager** | 📈 | Tracks daily P&L, equity curves, monthly returns, win rate, profit factor, max drawdown |

---

## 🎯 Key Features

### Pattern Detection 🧠
- RSI overbought/oversold zones
- MACD bullish/bearish crossovers
- Golden Cross & Death Cross (MA20/MA50)
- Bollinger Band squeezes & touches
- Bullish / Bearish Engulfing patterns
- Doji candlestick detection
- Volume spike alerts

### Risk Management 🛡️
| Rule | Detail |
|---|---|
| Stop-Loss | Auto-calculated via ATR (2× ATR) |
| Take-Profit | 3× ATR → minimum **1.5R** reward-to-risk |
| Position Size | Confidence-weighted, max 50% of portfolio per trade |
| Score System | −1.0 (STRONG SELL) ← → +1.0 (STRONG BUY) |

### Performance Tracking 📊
- **Daily**: P&L per trade, equity curve, SL/TP tracking
- **Monthly**: Return summary, peak equity
- **Aggregate**: Win rate, profit factor, maximum drawdown

---

## 🚀 Quick Start

### Local Development
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy to Streamlit Cloud (FREE — 1 click)

1. Push this repo to GitHub
2. Go to → [**share.streamlit.io**](https://share.streamlit.io) → **New App**
3. Select your repo + branch `main`
4. Main file path: `app.py`
5. Click **Deploy** 🎉

---

## 📈 Asset Classes Supported

| Category | Examples |
|---|---|
| 📊 Stocks | AAPL · MSFT · GOOGL · TSLA · NVDA · META · JPM · NFLX · BA · AMD |
| ₿ Crypto | BTC-USD · ETH-USD · SOL-USD · XRP-USD · ADA-USD · DOGE-USD · AVAX-USD · DOT-USD |
| 🥇 Commodities | Gold (GC=F) · Silver (SI=F) · Crude Oil (CL=F) · Copper (HG=F) · Platinum (PL=F) |
| 💼 ETFs | SPY · QQQ · IWM · DIA · GLD · TLT · XLF · XLK · XLE |

---

## 📊 App Dashboard — 4 Main Tabs

| Tab | Description |
|---|---|
| 🔍 **Scanner** | Scan all assets or select specific symbols across every market |
| 📊 **Analysis & Trade** | Interactive candlestick chart + indicators → Risk Manager evaluation → Execute paper trade |
| 📈 **Performance** | Equity curve, monthly returns, win rate, live position tracker |
| 📋 **History** | Complete trade log with P&L for every entry & exit |

---

## 💡 Example Flow

```
1. 📡 Scanner picks up: BTC-USD at a bullish engulfing pattern (RSI 32 — oversold)
2. 🔎 Technical Analyst flags: MACD bullish cross + price above MA50 → Score: +0.65
3. ⚖️ Risk Manager approves: SL=$95,800 | TP=$104,200 | RR=1.75R ✓
4. 🤖 Trader executes: LONG 0.05 BTC @ $98,000 (fictional)
5. 📈 Portfolio tracks: +$420 P&L after 3 days → win rate ticks up
```

---

## ⚙️ How It Works Under the Hood

```python
# Simplified agent pipeline
signal = Scanner.scan(symbols)          # Pull market data via yfinance
patterns = TechnicalAnalyst.analyze(signal)   # Detect candlestick patterns + indicators
score  = FundementalAnalyst.score(patterns)   # Aggregate into -1.0 → +1.0 score
risk   = RiskManager.validate(proposal, score)  # SL/TP, RR ratio, position size
trade  = TraderAgent.execute(risk.approved)    # Paper execution with fictional $10k
perf   = PortfolioManager.track(trades)         # P&L, equity curve, win rate
```

---

## 🗃️ Data Storage

All data persists locally in `data/` (CSV files):

| File | Contents |
|---|---|
| `portfolio.csv` | Daily portfolio snapshots (equity, capital, position count) |
| `positions.csv` | Open positions (symbol, side, SL, TP, entry date, reason) |
| `trades.csv` | Complete trade history with P&L per trade |

---

## ⚠️ Disclaimer

> This is a **fictional paper trading tool**. No real money is involved.  
> All trades use simulated $10,000 starting capital. Use for **learning & strategy testing only**.

---

<p align="center">
  Built with ❤️ using <strong>Streamlit</strong> · <strong>yfinance</strong> · <strong>Plotly</strong>
</p>
