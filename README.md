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

---

## ⚡ Real-Time Monitoring & 24/7 Stop-Loss

Streamlit only runs code while a page is connected (Community Cloud sleeps idle apps), so real-time
execution is split into **two layers** that share the same engine and `data/` folder:

### 1. In-app live monitor (while the page is open)
- **⚡ Live price refresh** selector in the Auto-Pilot tab: `every 10s / 15s / 30s / 60s` (or Off)
- Uses `st.fragment(run_every=…)` — the page **auto-refreshes prices itself**, no manual refresh needed
- Every tick: fetches 1-minute intraday prices → marks open positions to market → **executes STOP LOSS / TAKE PROFIT immediately**
- Live table shows Entry, Live Price, P&L $/%, Stop Loss, Take Profit, **distance to SL / TP**, and a `⚠️ NEAR SL` flag
- When a position is auto-closed, the whole app reruns so sidebar, Performance & History update at once

### 2. Always-on worker — `worker.py` (24/7, even when Streamlit sleeps)
```bash
python worker.py                # loop forever: live SL/TP check every 20s + due Auto-Pilot cycles
python worker.py --tick 15      # price check every 15 seconds
python worker.py --once         # one monitor tick, then exit
python worker.py --cycle        # one full agent cycle now, then exit
python worker.py --no-scan      # only manage exits, never open new trades
```
- Runs independently of Streamlit in a terminal / always-on PC / free worker host
- Writes a heartbeat (`data/worker_heartbeat.json`); the app shows **🤖 worker ONLINE** with its last heartbeat
- Cross-process file lock (`data/engine.lock`) guarantees the app and worker never double-close a trade
- Logs every action to `data/worker.log`; auto-runs full scan cycles when `interval_min` is due
- **Streamlit Cloud has an ephemeral filesystem** (data resets when the app sleeps/redeploys). For persistent
  paper trading with the worker, run both locally on the same machine:
  ```bash
  streamlit run app.py     # terminal 1 — dashboard (http://localhost:8501)
  python worker.py         # terminal 2 — always-on execution
  ```
- Yahoo Finance free quotes can be delayed ~15 min for stocks; crypto is near real-time. For true
  broker-side execution you'd need a broker API (e.g. Alpaca paper account) — this app is fictional paper trading.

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
- **Historical validation**: Strategy Backtest tab replays signals on past data with long/short breakdown, drawdown and trade-by-trade log
- **Persistence**: CSV/JSON in `data/` + backup/restore in the History tab (Cloud filesystem is ephemeral)

---

## 🚀 Quick Start

### Local Development
```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard
python worker.py         # optional: always-on 24/7 execution (separate terminal)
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
| 📊 **US Stocks** (~1,500) | Full **S&P 500 + S&P 400 + S&P 600** — refreshed live from Wikipedia every 24h (built-in fallback ~290 names) |
| 🌍 **Global Stocks** (~1,200) | UK (.L) · Germany (.DE) · France (.PA) · Netherlands · Iberia · Italy · Switzerland · Nordics · Poland · Greece · Japan (.T) · Hong Kong (.HK) · China A-shares (.SS/.SZ) · Taiwan (.TW) · Korea (.KS) · India (.NS) · Canada (.TO) · Australia (.AX) · NZ · Brazil (.SA) · Mexico (.MX) · South Africa (.JO) · Singapore · Indonesia · Malaysia · Thailand · Philippines · Israel · Saudi · UAE · Qatar · Turkey · Argentina · Chile |
| ₿ **Crypto** (~320) | Top-250 by market cap from **CoinGecko** (stablecoins filtered) + ~170 built-in: BTC, ETH, SOL, XRP, BNB, DOGE, ADA, AVAX, LINK, SUI, TON, HYPE, … |
| 🥇 **Commodities** (22) | Gold · Silver · WTI & Brent Crude · Copper · Platinum · Palladium · Natural Gas · Corn · Wheat · Soybeans · Coffee · Sugar · Cocoa · Cotton · Cattle · Hogs · Gasoline · Heating Oil |
| 💼 **ETFs** (64) | SPY · QQQ · IWM · DIA · VOO · VTI · sector SPDRs · country ETFs (EEM, EFA, EWJ, FXI, INDA, EWZ, EWG, …) · bonds (TLT, HYG, LQD) · gold/silver/oil · miners · biotech · defense · clean energy · crypto ETFs (IBIT, FBTC) |

> **Total: ~3,100+ unique tradeable symbols worldwide.** Symbol lists auto-refresh every 24h; hit **🔄 Refresh symbol lists now** in the Scanner tab to force a refresh. For even more, paste any Yahoo Finance tickers into the custom tickers box.

---

## 🧪 Strategy Backtest & Historical Review

Want to know if the agent actually works before paying for any data/broker? The **🧪 Backtest** tab replays the
**exact Auto-Pilot logic** on historical daily candles from Yahoo Finance — free, no account needed:

- Uses the **same score formula** (`compute_score_series` is verified against the live analyst's `detect_patterns`),
  the **same Risk Manager** SL/TP rules (2× ATR stop, 3× ATR target, R:R ≥ 1.2), same risk-based sizing and caps
- **No lookahead**: signal at bar close → entry at **next bar open**; exits checked against each bar's High/Low
- **Conservative**: if stop-loss and take-profit are both touched in the same bar, SL is assumed first
- Configurable: universe/class + up to 30 symbols, period 6mo/1y/2y/5y, min score, long/short, risk %, max positions,
  max % per position, slippage (bps/side), optional max holding days
- Results: final equity vs buy & hold, win rate, profit factor, **Long vs Short breakdown**, max drawdown,
  equity + drawdown chart, every simulated trade (signal date, entry/exit, reason, P&L, bars held) + CSV download,
  breakdown by symbol

**Live history** lives in the **📈 Performance** and **📋 History** tabs (`closed_trades.csv`, `equity_history.csv`).
Because Streamlit Cloud wipes files when the app sleeps/redeploys, the **History** tab has **💾 Backup & Export**:
download closed trades CSV, equity history CSV, or a **full JSON backup** (positions + history + settings) and
**restore** it later on any machine.

> Backtest assumptions: daily candles, next-open fills with slippage, no leverage, no dividends/funding/borrow costs.
> Past simulated performance does not guarantee future paper results.

---

## 📊 App Dashboard — 6 Main Tabs

| Tab | Description |
|---|---|
| 🤖 **Auto-Pilot** | Live real-time monitor (auto-refresh + SL/TP), autonomous cycles, settings & last cycle report |
| 🔍 **Scanner** | Scan all assets or select specific symbols across every market |
| 📊 **Analysis & Trade** | Interactive candlestick chart + indicators → Risk Manager evaluation → Execute paper trade |
| 🧪 **Backtest** | Replay the exact strategy on historical data: long/short results, equity curve, win rate, drawdown |
| 📈 **Performance** | Equity curve, monthly returns, win rate, performance by asset class, manual close |
| 📋 **History** | Complete closed-trade log + open positions with P&L + backup/export/restore |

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
