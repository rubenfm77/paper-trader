## 📦 Deploy Steps (do these in your terminal)

### 1. Initialize Git & Push to GitHub

```powershell
cd "D:\Users\levod\Downloads\TEMP\paper-trader"
git init
git add -A
git commit -m "Initial Paper Trader — Multi-Agent Trading Desk"
git branch -M main
gh repo create paper-trader --public  # or --private
git push -u origin main
```

**OR manually**: Go to https://github.com/new → create repo `paper-trader` → follow the push instructions.

### 2. Run Locally (test before deploying)

```powershell
pip install -r requirements.txt
streamlit run app.py
```

### 3. Deploy to Streamlit Cloud (FREE — goes live on the internet)

1. Go to https://share.streamlit.io
2. Click **"New App"** → Connect your GitHub account
3. Select your `paper-trader` repo
4. Settings:
   - **Main file path**: `app.py`
   - **Branch**: `main`
5. Click **Deploy** 🎉

Your app will be live at something like: `https://paper-trader.streamlit.app`

### 4. Cloud worker & persistent history (automatic, PC can be off)

- `.github/workflows/worker.yml` runs `python worker.py --cloud-loop` in ~5.5-hour shifts in GitHub Actions,
  ticking every 5 minutes. Each tick pulls state from the **`data`** branch, executes stop-loss / take-profit,
  runs a due Auto-Pilot cycle, and pushes the updated state back to the `data` branch. Each shift queues the
  next shift itself via `workflow_dispatch` (using the built-in `GITHUB_TOKEN` with `contents: write` +
  `actions: write`, no secrets needed) because GitHub's public-repo cron scheduler is heavily delayed/dropped
  (often only ~2 runs/day). The `schedule` entry remains as a fallback, plus a manual **Run workflow** button.
  To stop the 24/7 worker, disable the workflow in the **Actions** tab and cancel the active run.
- The Streamlit app reads the `data` branch automatically (public repo → no credentials needed to read),
  so Performance / History always show the worker's latest results even after Streamlit sleeps or your PC is off.
- To also **write from the web page** (manual trades, manual close, settings, Run Cycle button), add a
  fine-grained GitHub PAT (Contents: Read and write on this repo) as a Streamlit Cloud secret:
  ```toml
  GITHUB_TOKEN = "github_pat_xxxxxxxxxxxxxxxxxxxx"
  # optional: GITHUB_REPO = "rubenfm77/paper-trader"  ·  GITHUB_DATA_BRANCH = "data"
  ```
- Check runs: GitHub repo → **Actions** tab → *☁️ Cloud Worker — Auto-Pilot & Stop-Loss* → latest run logs.
- Verify state: GitHub repo → branch dropdown → **`data`** branch (`positions.csv`, `closed_trades.csv`,
  `equity_history.csv`, `auto_state.json`, `worker_heartbeat.json`).
- For local-only mode without cloud sync: set `SYNC_DISABLED=1` before starting Streamlit / worker.

## Strategy v3 (automatic on deploy)

The Auto-Pilot, Scanner and Backtest now use the **Strategy v3 multi-signal engine** (`strategy_v2.py`):
momentum/trend + daily order-flow proxy + volume-flow proxy + volatility filter + SPY/BTC market regime,
combined by a router (long-only default, min score 0.50, ATR 2x stop / 4x target, 20-bar time exit,
$20M minimum liquidity). Auto-Pilot scans a curated liquid core (US large caps, major ETFs, top crypto,
liquid commodity futures) instead of stride-sampling microcaps/obscure tokens.
It is honest about its limits (free daily data only, no real order book / on-chain whales / arbitrage) and
the backtest includes fees + slippage and compares against SPY/BTC buy & hold.

On the first cloud worker cycle after this deploy, positions opened by the previous strategy version are
closed at live prices with reason `STRATEGY UPGRADE`, then v3 starts with its default settings. The worker
may take up to ~5 minutes to tick after the push; the Streamlit app will show the migrated history
automatically.

---

## 🏗️ What You Built — Full Agent Architecture

```
                          ┌─────────────────┐
                          │  Market Scanner  │
                          │  (Agent #1)      │
                          │                  │
                          │ Scans:           │
                          │ • Stocks          │
                          │ • Crypto          │
                          │ • Commodities     │
                          │ • ETFs            │
                          └────┬─────────────┘
                               │ feeds data
                   ┌───────────▼──────────────┐
                   │   Technical Analyst       │◄── Agent #2
                   │                           │
                   │ Detects:                  │
                   │ • RSI overbought/oversold │
                   │ • MACD crossovers         │
                   │ • Golden/Death Crosses    │
                   │ • Bollinger Band squeeze  │
                   │ • Engulfing & Doji candles│
                   │ • Volume spikes           │
                   └────┬───────────┐          │
                        │           │          │
              ┌─────────▼──┐  ┌────▼─────┐    │
              │Fundamental │  │ Sentiment│    │◄── Agent #3
              │ Analyst    │  │ Check    │    │
              └────────┬───┘  └──────────┘    │
                       │ all analysis results  │
            ┌──────────▼──────────────┐        │
            │   Risk Manager          │◄── Agent #4
            │                         │
            │ Validates:              │
            │ • SL/TP via ATR         │
            │ • Min 1.5R reward       │
            │ • Confidence scoring    │
            │ • Position sizing       │
            └────┬─────────────────┘  │
                 │ approved trades     │
      ┌──────────▼──────┐   ┌─────────▼──────────┐
      │  Trader Agent   │──▶│ Portfolio Manager  │◄── Agent #5
      │ (Paper Trade)   │   │                    │
      │                  │   │ Monitors:          │
      │ Executes:        │   │ • Daily P&L        │
      │ • LONG/SHORT     │   │ • Monthly returns  │
      │ • With SL/TP     │   │ • Equity curve     │
      │ • Fictional $10K │   │ • Win rate         │
      └──────────────────┘   │ • Profit factor    │
                               │ • Max drawdown     │
                               └────────────────────┘
```

### 6 Tabs in the App:

| Tab | Function |
|---|---|
| **🔍 Scanner** | Scan all assets or select specific ones |
| **📊 Analysis & Trade** | Interactive chart + Risk Manager evaluation + Trade execution |
| **📈 Performance** | Equity curve, monthly returns, win rate, live position tracker |
| **📋 History** | Complete trade log with P&L |
| *(Sidebar)* | Portfolio summary + capital settings |

### Key Numbers to Track:
- **Score**: -1.0 (strong sell) → +1.0 (strong buy), computed from pattern signals
- **Win Rate**: % of winning trades vs total
- **Profit Factor**: gross wins / gross losses
- **Max Drawdown**: Largest peak-to-trough decline
- **Risk/Reward**: Every trade validated for ≥1.5R minimum
