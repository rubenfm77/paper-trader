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
- **Automatic exits**: every cycle and live tick checks stop-loss & take-profit; the Auto-Pilot cycle also closes on 20-bar time exit and signal flip, logging every reason
- **Long-only by default**: short selling is optional (shorts were unprofitable in backtests); up to 1 crypto position
- **Full audit trail**: `closed_trades.csv` (entry, exit, reason, P&L) + `equity_history.csv` snapshots
- **Performance tracking**: equity curve, daily P&L, monthly returns, win rate, profit factor, best/worst trade, performance by asset class

---


## 🧠 Strategy v3 — Multi-Signal Engine (now the default)

The old pattern-voting score (RSI/MACD/MA crosses) had **no real edge** in a 6-year backtest
(558 trades, +3.7% total, profit factor 1.02, −28.5% max drawdown). Strategy v3 replaces it with five
independent modules computed from free Yahoo Finance daily OHLCV data, combined by a strict router:

| Module | What it uses | Honest limitation |
|---|---|---|
| **Momentum / trend** | MA20/50/200 structure, 20/60-day returns, 20/55-day breakouts | Standard trend factor |
| **Order-flow proxy** | Chaikin Money Flow, up/down volume, OBV slope | **Daily-bar proxy only — not real order-book flow** |
| **Volume flow proxy** | MFI, VWAP deviation/trend, accumulation/distribution slope | Daily bars |
| **Volatility** | Bollinger squeeze direction + ATR% entry filter (0.8%–12%) | No options/vol-surface data |
| **Market regime** | Benchmark (SPY for stocks/ETFs/commodities, BTC-USD for crypto) vs its 200-day MA | Free market filter |

**Dec 2026 audit and rebalance (`strategy_v2.py`, strategy version 3):** a module rank-IC audit showed the
edge was concentrated in the order-flow proxy (+0.025 10-day cross-sectional IC) and volume flow (+0.008),
momentum was weak (+0.005), and reversal/regime were ~zero. The previous weights put 45% on momentum and
only 13% on order-flow, and the live scanner was stride-sampling microcaps and obscure tokens from the
~3,100-symbol list. Changes:

- **Weights:** momentum 0.35 · order-flow proxy 0.25 · volume flow 0.25 · regime 0.15 · reversal 0.00
- **Min score 0.50** (was 0.55), **liquidity filter $20M 20-day average dollar volume**, and Auto-Pilot
  now scans a curated **liquid core** (42 US large caps, 8 major ETFs, 10 crypto majors, 6 commodity
  futures) before falling back to the wider universe for larger scan limits
- Risk Manager now respects the same ATR-clamped stops as the backtest (previously it could reject valid
  ATR% 6–12% signals), and live Analyst/Scanner downloads 2 years of daily bars for a stable MA200

**Router rules (live and backtest share the same code in `strategy_v2.py`):**
- Composite score ≥ **0.50** (long); **long-only by default** (shorts lost money in testing, still optional)
- Momentum ≥ 0.15 and order-flow proxy ≥ −0.20 must agree with the LONG side
- Market regime must not be strongly bearish; MA200 must exist; ATR% must be in range; dollar volume ≥ $20M
- Max 1 crypto position, max 5 positions, 1% risk per trade, max 20% equity per position
- **ATR stops**: 2×ATR stop, 4×ATR take-profit (2R), optional trailing stop
- **Exits**: stop-loss / take-profit, **20-bar time exit** (~4 weeks), exit on signal flip
- Backtest charges **5 bps slippage + 5 bps fees per side (10 bps crypto)**, next-open fills

**Backtest** (59 liquid stocks/ETFs/crypto majors, 6 years 2020-12 → 2026-12, fictional $10k):

| Metric | Strategy v3 | SPY buy & hold |
|---|---|---|
| Total return | **+190.5%** | +115.6% |
| CAGR | 19.5% | 13.7% |
| Max drawdown | **−14.1%** | −24.5% |
| Sharpe | **1.14** | 0.85 |
| Profit factor | 1.55 (478 trades, 50.0% win rate) | — |
| 2021–2024 (design period) | +82.2% | +68.3% |
| 2025–2026 (held-out check) | +61.4% | +28.0% |

> ⚠️ **No money printer.** The weights/threshold were revised using the same price history, and the period
> was mostly a bull market. The 2025–2026 slice improved out-of-sample, but future returns can be worse and
> are not guaranteed. It does **not** do real order-flow, on-chain whale tracking or cross-exchange
> arbitrage — those need paid real-time data and simultaneous execution.

**Automatic upgrade:** on the first worker cycle after deploying v3, any positions opened by an older
engine are closed at live prices with reason `STRATEGY UPGRADE` (so they appear in `closed_trades.csv`),
and the Auto-Pilot switches to the v3 defaults. The Backtest tab defaults to v3 and still has a
"v1 Classic Patterns (legacy)" option for comparison; it also shows CAGR, Sharpe, SPY/BTC buy & hold
and yearly returns.

## ☁️ Cloud Persistence & 24/7 Worker (PC can be off — history never lost)

Streamlit Community Cloud sleeps idle apps **and wipes their filesystem** on sleep/redeploy, and your PC
can't run a local worker while it's switched off. To keep history and let the desk keep trading anyway,
state is stored in a **GitHub `data` branch** and a **GitHub Actions cloud worker** runs the engine there:

```
GitHub Actions — self-renewing ~5.5 h shifts (free for public repos)
   └─ python worker.py --cloud-loop
        every 5 min:
        1. pull state from `data` branch (positions, closed trades, equity, settings)
        2. execute STOP LOSS / TAKE PROFIT on open positions
        3. run a full Auto-Pilot cycle if due (interval_min)
        4. push updated state to `data` branch in ONE commit
        (each shift queues the next one via workflow_dispatch, so it stays on 24/7)
Streamlit Cloud app
   └─ pulls the same `data` branch on load + every ~45 s while open (no download needed)
```

**What works with zero setup:**
- The workflow `.github/workflows/worker.yml` is already in the repo — it runs in ~5.5-hour shifts with a
  5-minute tick, and starts automatically on push / manual dispatch / its own self-renewal. GitHub's `schedule`
  trigger (kept as fallback) is heavily delayed/dropped on public repos (often only ~2 runs/day in late 2026),
  which is why the worker queues the next shift itself instead of relying on cron. It uses the built-in
  `GITHUB_TOKEN` (`contents: write` + `actions: write`), so no secrets are needed
- It creates/populates the `data` branch automatically; to stop the 24/7 worker, disable the workflow in the
  repository's **Actions** tab and cancel the active run
- The Streamlit app **reads** the `data` branch automatically (the repo is public), so **Performance** and
  **History** tabs always show the cloud worker's latest trades, even after the app slept or your PC was off
- The app shows the cloud worker status and last cycle time; it does not run its own Auto-Pilot cycles while
  the cloud worker is recent, so there are no double trades

**One-time setup to also save trades/settings made from the web page (2 minutes, optional but recommended):**
Without write access the page is *read-only* for manual trades, manual closes and settings changes. To enable writes:
1. GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**
   - Repository access: **Only select repositories** → `rubenfm77/paper-trader`
   - Permissions → Repository permissions → **Contents: Read and write**
2. Streamlit Cloud → your app → **⋮ → Settings → Secrets**, paste:
   ```toml
   GITHUB_TOKEN = "github_pat_xxxxxxxxxxxxxxxxxxxx"
   # optional (these are the defaults):
   # GITHUB_REPO = "rubenfm77/paper-trader"
   # GITHUB_DATA_BRANCH = "data"
   ```
3. Save — the app restarts, shows **☁️ Cloud sync ON**, and every manual trade, close, restore or
   settings/cycle change is pushed to the same `data` branch the cloud worker uses. CSV history files are
   union-merged on conflicts, so nothing is overwritten or lost.

> **Notes**
> - The `data` branch holds only fictional trades/settings (no secrets, no code). Keep the repo public for
>   token-free reading; for a private repo also give the app a read/write token (same secret works for reading).
> - Cloud ticks run every ~5 minutes inside each self-renewing shift (plus a little network latency per tick).
>   Yahoo Finance stock quotes themselves may also be delayed ~15 min.
> - Heartbeat-only commits are throttled to ~15 minutes, while real changes (exits, new trades, settings,
>   equity snapshots) are pushed immediately. State pushes stay on the `data` branch and never touch `main`, so
>   they don't trigger Streamlit redeploys.
> - If a shift ever fails to queue the next one, the `schedule` fallback (or a manual **Run workflow** click in
>   the Actions tab) restarts the chain. GitHub may delay that fallback by hours.
> - Manual **Backup & Export** (CSV / full JSON) and **Restore** remain in the History tab as an extra safety net.
> - Want to run fully locally (no cloud at all)? Set `SYNC_DISABLED=1` in the environment before
>   `streamlit run app.py` / `python worker.py` — state then lives only in your local `data/` folder.

### 1. In-app live monitor (while the page is open)
- **⚡ Live price refresh** selector in the Auto-Pilot tab: `every 10s / 15s / 30s / 60s` (or Off)
- Uses `st.fragment(run_every=…)` — the page **auto-refreshes prices itself**, no manual refresh needed
- With a token: every tick fetches 1-minute intraday prices → marks positions to market → **executes STOP LOSS / TAKE PROFIT** and syncs
- In read-only cloud mode: live prices are display-only; the cloud worker executes exits and the page picks up its changes every ~45 s
- Live table shows Entry, Live Price, P&L $/%, Stop Loss, Take Profit, **distance to SL / TP**, and a `⚠️ NEAR SL` flag
- When a position is auto-closed, the whole app reruns so sidebar, Performance & History update at once

### 2. Local worker — `worker.py` (second-by-second execution while your PC is on)
```bash
python worker.py                # loop forever: live SL/TP check every 20s + due Auto-Pilot cycles
python worker.py --tick 15      # price check every 15 seconds
python worker.py --once         # one monitor tick, then exit
python worker.py --cycle        # one full agent cycle now, then exit
python worker.py --cloud-once   # one cloud tick: pull → SL/TP → due cycle → push
python worker.py --cloud-loop   # what GitHub Actions runs: a ~5.5 h shift of 5-min cloud ticks
python worker.py --no-scan      # only manage exits, never open new trades
```
- Runs independently of Streamlit in a terminal / always-on PC; the app shows **🤖 worker ONLINE** with its heartbeat
- Cross-process file lock (`data/engine.lock`) guarantees the app and worker never double-close a trade
- Logs every action to `data/worker.log`; auto-runs full scan cycles when `interval_min` is due
- If `GITHUB_TOKEN` is set in its environment, local changes are pushed to the `data` branch too
- Local mode without cloud: `SYNC_DISABLED=1` (see above) and run both on the same machine:
  ```bash
  streamlit run app.py     # terminal 1 — dashboard (http://localhost:8501)
  python worker.py         # terminal 2 — always-on execution
  ```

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
- **Persistence**: state lives on the GitHub `data` branch (shared by the cloud worker + app, survives Cloud sleep/redeploys) + local `data/` CSV/JSON + optional backup/restore export in the History tab

---

## 🚀 Quick Start

### Local Development
```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard
python worker.py         # optional: local real-time execution (separate terminal)
```
- By default the local app/worker connect to the shared cloud state on the `data` branch (read-only without a token;
  set `GITHUB_TOKEN` in your environment to push local changes too).
- To run **completely offline from the cloud** (state only in your local `data/` folder):
  ```powershell
  $env:SYNC_DISABLED="1"   # PowerShell  (bash: export SYNC_DISABLED=1)
  streamlit run app.py
  python worker.py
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

**Live history** lives in the **📈 Performance** and **📋 History** tabs (`closed_trades.csv`, `equity_history.csv`,
`worker_heartbeat.json`) and is kept in sync automatically through the GitHub `data` branch — see
**☁️ Cloud Persistence** above. No CSV downloading is needed: the cloud worker keeps running (and committing
results) even while your PC is off, and the app loads the latest state whenever it opens. The **History** tab
still offers **💾 Backup & Export** (closed trades CSV, equity history CSV, full JSON) and **Restore** as an
extra safety net / for moving data between machines.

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

State files are written locally to `data/` (CSV/JSON) and synced to the **`data` branch** of this repo
(`cloud_sync.py`):

| File | Contents |
|---|---|
| `positions.csv` | Open positions (symbol, side, SL, TP, entry date, reason, last price) |
| `closed_trades.csv` | Every closed LONG/SHORT trade (entry/exit, reason: STOP LOSS / TAKE PROFIT / MANUAL CLOSE / TIME EXIT, P&L $ and %) |
| `equity_history.csv` | Equity curve snapshots (UTC timestamps, cash, realized/unrealized P&L, open positions) |
| `auto_state.json` | Auto-Pilot settings, `last_run` (UTC) and last cycle report |
| `worker_heartbeat.json` | Cloud/local worker heartbeat (`source: cloud` for GitHub Actions) + open positions/equity |
| `trades.csv`, `portfolio.csv` | Manual-trade log and daily portfolio snapshots |
| `worker.log` | Worker activity log (local / shown in the Actions run log; not synced) |
| `universe_cache.json` | 24h cache of the ~3,100-symbol tradeable universe (not synced) |

Files excluded from sync: `worker.log`, `universe_cache.json`, `engine.lock`, `analysis_log.json`, `.sync_dirty.json`.
The `data` branch is an orphan branch containing **only** the synced state files — `main` stays clean and
never redeploys Streamlit when the worker commits state.

---

## ⚠️ Disclaimer

> This is a **fictional paper trading tool**. No real money is involved.  
> All trades use simulated $10,000 starting capital. Use for **learning & strategy testing only**.

---

<p align="center">
  Built with ❤️ using <strong>Streamlit</strong> · <strong>yfinance</strong> · <strong>Plotly</strong>
</p>
